"""Molecular qualification and attempt-preserving evaluation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from amortized_molgen.data.dataset_split import scaffold_record
from amortized_molgen.workflow.dataset import identity
from amortized_molgen.workflow.registry import ConditionRegistry
from amortized_molgen.workflow.storage import (
    digest,
    read_jsonl,
    write_json,
    write_jsonl,
)


def scaffold_identity(smiles, mode):
    result = scaffold_record(smiles)
    scaffold = result[f"{mode}_scaffold_smiles"] or None
    available = scaffold is not None or result["is_acyclic"]
    return scaffold, available


@dataclass(frozen=True)
class Reference:
    smiles: frozenset[str]
    scaffolds: frozenset[str]
    sha256: str
    rows: int
    invalid: int
    scaffold_complete: bool
    scaffold_mode: str
    identity_policy: tuple[str, str]
    excluded_identities: int

    def report(self):
        return {
            "sha256": self.sha256,
            "rows": self.rows,
            "invalid_rows": self.invalid,
            "unique_identities": len(self.smiles),
            "unique_scaffolds": len(self.scaffolds),
            "scaffold_complete": self.scaffold_complete,
            "scaffold_mode": self.scaffold_mode,
            "standardization": self.identity_policy[0],
            "stereo": self.identity_policy[1],
            "excluded_identities": self.excluded_identities,
        }


def load_reference(
    path, graph, *, smiles_column="smiles", exclude=(), scaffold_mode="typed"
):
    """Read an explicit novelty reference using the same canonical identity policy."""
    if scaffold_mode not in ("typed", "generic"):
        raise ValueError("Reference scaffold mode must be typed or generic")
    source_hash = digest(path)
    frame = pd.read_csv(path, usecols=[smiles_column], dtype=str, keep_default_na=False)
    excluded, omitted, smiles, scaffolds = set(exclude), set(), set(), set()
    invalid = 0
    scaffold_complete = True
    for value in frame[smiles_column]:
        _, canonical, _ = identity(value, graph)
        if canonical is None:
            invalid += 1
        elif canonical in excluded:
            omitted.add(canonical)
        elif canonical not in smiles:
            smiles.add(canonical)
            scaffold, available = scaffold_identity(canonical, scaffold_mode)
            scaffold_complete &= available
            if scaffold:
                scaffolds.add(scaffold)
    if digest(path) != source_hash:
        raise ValueError("Novelty reference changed while it was being read")
    if not smiles:
        raise ValueError(
            "Novelty reference contains no usable canonical molecular identities"
        )
    return Reference(
        frozenset(smiles),
        frozenset(scaffolds),
        source_hash,
        len(frame),
        invalid,
        scaffold_complete,
        scaffold_mode,
        (graph.standardization, graph.stereo),
        len(omitted),
    )


def _threshold_status(limits, properties):
    outcomes = [
        None if properties[rule.name] is None else rule.contains(properties[rule.name])
        for rule in limits
    ]
    if False in outcomes:
        return False
    return None if None in outcomes else True


def qualify(smiles, reason, request, graph, registry, qualification, reference=None):
    """Score one product with an explicit reference or mark novelty unknown."""
    index = registry.index(request)
    if smiles:
        molecule, canonical, status = identity(smiles, graph)
        reason = reason if molecule is not None else status
    else:
        molecule, canonical = None, None
    if molecule is None:
        return {
            "smiles": None,
            "valid": False,
            "decode_reason": reason,
            "conditions": [],
            "structural_compliance": False,
            "properties": {name: None for name in registry.property_names},
            "quality": False,
            "novel": None,
            "scaffold": None,
            "scaffold_assessed": False,
            "scaffold_novel": None,
            "qualified": False,
        }
    labels = registry.annotate(molecule)
    compliant = bool(labels[index])
    properties = registry.measure(molecule)
    quality = _threshold_status(qualification.limits, properties)
    novel = canonical not in reference.smiles if reference is not None else None
    scaffold, assessed = scaffold_identity(canonical, qualification.scaffold_mode)
    scaffold_novel = (
        scaffold not in reference.scaffolds
        if scaffold and reference is not None and reference.scaffold_complete
        else None
    )
    qualified = bool(
        (compliant or not qualification.require_structural_compliance)
        and quality is True
        and (novel is True or not qualification.require_novel)
        and (scaffold_novel is True or not qualification.require_novel_scaffold)
    )
    return {
        "smiles": canonical,
        "valid": True,
        "decode_reason": reason,
        "conditions": [name for name, label in zip(registry.names, labels) if label],
        "structural_compliance": compliant,
        "properties": properties,
        "quality": quality,
        "novel": novel,
        "scaffold": scaffold,
        "scaffold_assessed": assessed,
        "scaffold_novel": scaffold_novel,
        "qualified": qualified,
    }


def evaluate(config, attempts=None, *, functions=None, reference=None, output_dir=None):
    """Evaluate all attempts, including invalid and duplicate generations."""
    workdir = Path(config.workdir)
    if attempts is None:
        attempts = read_jsonl(workdir / "attempts.jsonl")
    registry = ConditionRegistry.from_config(config, functions=functions)
    spec = config.qualification
    if reference is None and spec.reference_csv:
        reference = load_reference(
            spec.reference_csv,
            config.graph,
            smiles_column=spec.reference_smiles_column,
            scaffold_mode=spec.scaffold_mode,
        )
    if reference is not None and (
        reference.scaffold_mode != spec.scaffold_mode
        or reference.identity_policy
        != (config.graph.standardization, config.graph.stereo)
    ):
        raise ValueError(
            "Reference identity or scaffold mode does not match the qualification configuration"
        )
    grouped = {}
    records = []
    for i, attempt in enumerate(attempts):
        request = attempt.get("request", registry.names[0])
        method = attempt.get("method", "external")
        original = attempt.get("raw_smiles", attempt.get("smiles"))
        result = qualify(
            original,
            attempt.get("decode_reason", "input"),
            request,
            config.graph,
            registry,
            spec,
            reference,
        )
        group = grouped.setdefault(
            (method, request),
            {
                "attempts": 0,
                "valid": 0,
                "structural_compliance": 0,
                "novel": 0,
                "novel_assessed": 0,
                "qualified": 0,
                "duplicates": 0,
                "unique_qualified": set(),
                "identities": set(),
                "scaffolds": set(),
                "qualified_scaffolds": set(),
                "scaffolds_assessed": 0,
                "quality_assessed": 0,
            },
        )
        group["attempts"] += 1
        for key in ("valid", "structural_compliance", "novel", "qualified"):
            group[key] += result[key] is True
        group["novel_assessed"] += result["novel"] is not None
        group["scaffolds_assessed"] += result["scaffold_assessed"]
        group["quality_assessed"] += result["valid"] and result["quality"] is not None
        canonical, scaffold = result["smiles"], result["scaffold"]
        duplicate = bool(canonical and canonical in group["identities"])
        group["duplicates"] += duplicate
        if canonical:
            group["identities"].add(canonical)
        if scaffold:
            group["scaffolds"].add(scaffold)
        if result["qualified"]:
            group["unique_qualified"].add(canonical)
            if scaffold:
                group["qualified_scaffolds"].add(scaffold)
        records.append(
            {
                **attempt,
                **result,
                "attempt_index": i,
                "request": request,
                "method": method,
                "raw_smiles": original,
                "duplicate": duplicate,
            }
        )
    summary = {
        "attempt_count": len(records),
        "scaffold_mode": spec.scaffold_mode,
        "novelty_reference": reference.report() if reference is not None else None,
        "groups": [
            {
                "method": method,
                "request": request,
                **{
                    key: len(value) if isinstance(value, set) else value
                    for key, value in counts.items()
                },
                "distinct_qualified_yield": len(counts["unique_qualified"])
                / counts["attempts"],
                "novel": counts["novel"] if reference is not None else None,
            }
            for (method, request), counts in grouped.items()
        ],
    }
    output_dir = Path(output_dir) if output_dir is not None else workdir
    write_jsonl(output_dir / "evaluated.jsonl", records)
    write_json(output_dir / "evaluation.json", summary)
    return records, summary
