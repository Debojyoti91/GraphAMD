"""Ordered condition definitions and molecular property evaluators."""

from __future__ import annotations

import math
from dataclasses import asdict
from typing import Callable, Mapping

import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors, QED, rdMolDescriptors

from amortized_molgen.chemistry.preprocessing import (
    MOTIF_NAMES,
    motif_labels_from_summary,
    motif_summary_from_mol,
)
from amortized_molgen.workflow.config import Motif, Property, parse_settings

BUILTINS = {
    "mw": Descriptors.MolWt,
    "logp": Descriptors.MolLogP,
    "qed": QED.qed,
    "hbd": rdMolDescriptors.CalcNumHBD,
    "hba": rdMolDescriptors.CalcNumHBA,
    "tpsa": rdMolDescriptors.CalcTPSA,
    "heavy_atoms": Chem.Mol.GetNumHeavyAtoms,
}
RDKIT_DESCRIPTORS = dict(Descriptors.descList)
UNCONDITIONAL = "__unconditional__"


class ConditionRegistry:
    """Compile data-only definitions using explicitly supplied trusted callables."""

    def __init__(
        self,
        motifs=(),
        properties=(),
        *,
        functions: Mapping[str, Callable] | None = None,
    ):
        self.motifs = tuple(motifs)
        self.properties = tuple(properties)
        self.names = tuple(motif.name for motif in self.motifs) or (UNCONDITIONAL,)
        self.property_names = tuple(
            dict.fromkeys((*BUILTINS, *(p.name for p in self.properties)))
        )
        if len(set(self.names)) != len(self.names):
            raise ValueError("Condition names must be unique")
        if len({p.name for p in self.properties}) != len(self.properties):
            raise ValueError("Property names must be unique")
        functions = functions or {}

        def custom(name):
            function = functions.get(name)
            if not callable(function):
                raise ValueError(f"Register trusted callable {name!r} explicitly")
            return function

        self._queries = {}
        self._predicates = {}
        self._has_historical = any(m.kind == "historical" for m in self.motifs)
        for motif in self.motifs:
            if motif.kind == "historical" and motif.value not in MOTIF_NAMES:
                raise ValueError(f"Unknown historical motif: {motif.value!r}")
            if motif.kind == "smarts":
                query = Chem.MolFromSmarts(motif.value)
                if query is None or query.GetNumAtoms() == 0:
                    raise ValueError(
                        f"Invalid SMARTS for {motif.name}: {motif.value!r}"
                    )
                if any(
                    atom.GetChiralTag() != Chem.ChiralType.CHI_UNSPECIFIED
                    for atom in query.GetAtoms()
                ) or any(
                    bond.GetBondDir() != Chem.BondDir.NONE for bond in query.GetBonds()
                ):
                    raise ValueError(
                        f"{motif.name}: stereochemical SMARTS are unsupported by the graph"
                    )
                self._queries[motif.name] = query
            if motif.kind == "python":
                self._predicates[motif.name] = custom(motif.value)

        self._evaluators = dict(BUILTINS)
        for prop in self.properties:
            if prop.name in BUILTINS:
                raise ValueError(
                    f"Property name {prop.name!r} is reserved for the built-in descriptor"
                )
            if prop.descriptor is not None:
                evaluator = BUILTINS.get(prop.descriptor) or RDKIT_DESCRIPTORS.get(
                    prop.descriptor
                )
                if evaluator is None:
                    raise ValueError(f"Unknown RDKit descriptor: {prop.descriptor!r}")
                self._evaluators[prop.name] = evaluator
            if prop.function is not None:
                self._evaluators[prop.name] = custom(prop.function)

    @classmethod
    def from_config(cls, config, *, functions=None):
        motifs = config.conditions
        if config.condition_profile == "historical":
            motifs = tuple(Motif(name, "historical", name) for name in MOTIF_NAMES)
        registry = cls(motifs, config.properties, functions=functions)
        names = set(registry.property_names)
        for entry in (
            *config.dataset.filters,
            *config.qualification.limits,
            *config.objectives,
        ):
            if entry.name not in names:
                raise ValueError(f"Unknown property {entry.name!r}")
        for request in config.generation.requests:
            registry.index(request)
        if len({entry.name for entry in config.objectives}) != len(config.objectives):
            raise ValueError("Use one objective per property")
        return registry

    @classmethod
    def from_metadata(cls, data, *, functions=None):
        return cls(
            [parse_settings(Motif, row, "condition") for row in data["motifs"]],
            [parse_settings(Property, row, "property") for row in data["properties"]],
            functions=functions,
        )

    def metadata(self):
        return {
            "motifs": [asdict(row) for row in self.motifs],
            "properties": [asdict(row) for row in self.properties],
        }

    def index(self, name):
        try:
            return self.names.index(name)
        except ValueError as exc:
            raise ValueError(
                f"Unknown condition {name!r}; available: {', '.join(self.names)}"
            ) from exc

    def annotate(self, molecule):
        """Return the multi-label structural vector in registry order."""
        if not self.motifs:
            return np.ones(1, dtype=np.uint8)
        historical = (
            motif_labels_from_summary(motif_summary_from_mol(molecule))
            if self._has_historical
            else {}
        )
        result = []
        for motif in self.motifs:
            if motif.kind == "historical":
                present = historical[motif.value]
            elif motif.kind == "smarts":
                present = molecule.HasSubstructMatch(self._queries[motif.name])
            else:
                present = self._predicates[motif.name](Chem.Mol(molecule))
                if not isinstance(present, (bool, np.bool_)):
                    raise ValueError(f"Predicate {motif.value!r} must return a boolean")
            result.append(present)
        return np.asarray(result, dtype=np.uint8)

    def measure(self, molecule, *, columns=None):
        """Use finite CSV measurements where supplied, and compute available descriptors."""
        computed = {
            name: _finite(
                function(Chem.Mol(molecule) if name not in BUILTINS else molecule)
            )
            for name, function in self._evaluators.items()
        }
        if columns is not None:
            for prop in self.properties:
                if prop.column is not None:
                    measured = _finite(columns.get(prop.column))
                    if measured is not None or prop.name not in computed:
                        computed[prop.name] = measured
        return {name: computed.get(name) for name in self.property_names}

    def can_measure(self, name):
        return name in self._evaluators


def _finite(value):
    try:
        number = float(value)
    except (ValueError, TypeError, OverflowError):
        return None
    return number if math.isfinite(number) else None
