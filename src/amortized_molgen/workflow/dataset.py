"""User CSV ingestion, canonical graph materialization and grouped splitting."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, rdBase

from amortized_molgen.chemistry.preprocessing import (
    canonical_smiles,
    parse_smiles,
    standardize_mol,
)
from amortized_molgen.data.dataset_split import scaffold_record, stable_seed_rank
from amortized_molgen.workflow.registry import ConditionRegistry
from amortized_molgen.workflow.storage import digest, json_text, write_jsonl, write_npz

SPLITS = ("train", "validation", "test")


def identity(value, graph):
    """Return a canonical non-isomeric molecule under the configured policy."""
    molecule, reason, _ = parse_smiles(value)
    if molecule is None:
        return None, None, reason
    molecule, reason, _ = standardize_mol(molecule, graph.standardization)
    if molecule is None or not molecule.GetNumAtoms():
        return None, None, reason if molecule is None else "empty_molecule"
    if graph.stereo == "reject" and any(
        info.specified == Chem.StereoSpecified.Specified
        for info in Chem.FindPotentialStereo(molecule)
    ):
        return None, None, "stereochemistry"
    for atom in molecule.GetAtoms():
        atom.SetAtomMapNum(0)
    if any(atom.GetIsotope() for atom in molecule.GetAtoms()):
        return None, None, "isotope"
    smiles = canonical_smiles(molecule, isomeric=False)
    canonical = Chem.MolFromSmiles(smiles) if smiles else None
    if canonical is None:
        return None, None, "canonicalization_failed"
    return canonical, smiles, "ok"


def graph_issue(molecule, graph):
    atom_count = molecule.GetNumAtoms()
    if atom_count < graph.min_atoms:
        return "too_few_atoms"
    if atom_count > graph.max_atoms:
        return "too_many_atoms"
    if len(Chem.GetMolFrags(molecule)) != 1:
        return "disconnected"
    if any(atom.GetFormalCharge() for atom in molecule.GetAtoms()):
        return "formal_charge"
    if any(atom.GetNumRadicalElectrons() for atom in molecule.GetAtoms()):
        return "radical"
    if any(
        atom.GetSymbol() not in graph.atom_types or atom.GetAtomicNum() < 2
        for atom in molecule.GetAtoms()
    ):
        return "unsupported_atom"
    if any(
        str(bond.GetBondType()) not in graph.bond_channels
        for bond in molecule.GetBonds()
    ):
        return "unsupported_bond"
    return None


def encode_graph(molecule, graph):
    reason = graph_issue(molecule, graph)
    if reason:
        raise ValueError(
            f"Molecule is outside the configured graph representation ({reason})"
        )
    adjacency_codes = np.zeros((graph.max_atoms, graph.max_atoms), dtype=np.int64)
    feature_codes = np.zeros(graph.max_atoms, dtype=np.int64)
    atom_index = {name: i for i, name in enumerate(graph.atom_types)}
    bond_index = {name: i for i, name in enumerate(graph.bond_channels)}
    for atom in molecule.GetAtoms():
        feature_codes[atom.GetIdx()] = atom_index[atom.GetSymbol()]
    for bond in molecule.GetBonds():
        first, second = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        adjacency_codes[first, second] = adjacency_codes[second, first] = bond_index[
            str(bond.GetBondType())
        ]
    return adjacency_codes.astype(np.uint8), feature_codes.astype(np.uint8)


def _assign_splits(groups, labels, fractions, seed):
    group_rows = defaultdict(list)
    for i, value in enumerate(groups):
        group_rows[value].append(i)
    if len(group_rows) < 3:
        raise ValueError(
            "At least three distinct molecule or scaffold groups are required for three partitions"
        )
    features = np.column_stack([np.ones(len(labels)), labels])
    target = np.asarray(fractions)[:, None] * features.sum(axis=0)
    # Normalize by each feature's count so rare conditions can affect the allocation.
    divisor = np.maximum(features.sum(axis=0), 1)
    observed = np.zeros_like(target)
    group_count = np.zeros(len(SPLITS), dtype=int)
    allocation = np.empty(len(labels), dtype=np.uint8)
    vectors = {key: features[rows].sum(axis=0) for key, rows in group_rows.items()}
    keys = sorted(
        group_rows,
        key=lambda key: (
            -len(group_rows[key]),
            -float((vectors[key][1:] / divisor[1:]).sum()),
            stable_seed_rank(key, seed),
        ),
    )
    for position, key in enumerate(keys):
        delta = vectors[key]
        cost = (
            ((observed + delta - target) / divisor) ** 2
            - ((observed - target) / divisor) ** 2
        ).sum(axis=1)
        empty = group_count == 0
        if empty.sum() >= len(keys) - position:
            cost[~empty] = np.inf
        selected = int(cost.argmin())
        allocation[group_rows[key]] = selected
        observed[selected] += delta
        group_count[selected] += 1
    return allocation


@dataclass
class PreparedDataset:
    metadata: dict
    smiles: np.ndarray
    groups: np.ndarray
    splits: np.ndarray
    adjacency: np.ndarray
    features: np.ndarray
    labels: np.ndarray
    properties: np.ndarray
    sha256: str

    def rows(self, split):
        return np.flatnonzero(self.splits == SPLITS.index(split))

    @property
    def contract(self):
        return self.metadata["contract"]


def make_contract(config, registry):
    return {
        "graph": asdict(config.graph),
        "registry": registry.metadata(),
        "condition_names": list(registry.names),
        "latent_dim": config.cvae.latent_dim,
    }


def preprocess(config, *, functions=None):
    """Read a user CSV, write an auditable split and return its graph dataset."""
    registry = ConditionRegistry.from_config(config, functions=functions)
    source = config.dataset
    if not source.csv:
        raise ValueError("preprocess requires dataset.csv")
    source_hash = digest(source.csv)
    frame = pd.read_csv(
        source.csv, dtype=str, keep_default_na=False, nrows=source.max_rows
    )
    columns = {
        source.smiles_column,
        *(p.column for p in registry.properties if p.column is not None),
    }
    if missing := columns - set(frame):
        raise ValueError(
            f"Dataset is missing CSV columns: {', '.join(sorted(missing))}"
        )
    accepted, audit = {}, []
    for source_index, row in enumerate(frame.to_dict(orient="records")):
        molecule, smiles, reason = identity(row[source.smiles_column], config.graph)
        report = {
            "source_row": source_index,
            "input_smiles": row[source.smiles_column],
            "smiles": smiles,
        }
        audit.append(report)
        if molecule is None:
            report["status"] = reason
            continue
        if issue := graph_issue(molecule, config.graph):
            report["status"] = issue
            continue
        labels = registry.annotate(molecule)
        measured = registry.measure(molecule, columns=row)
        report["conditions"] = [
            name for name, present in zip(registry.names, labels) if present
        ]
        report["properties"] = measured
        if (source.require_motif and not labels.any()) or any(
            measured[rule.name] is None or not rule.contains(measured[rule.name])
            for rule in source.filters
        ):
            report["status"] = "filtered"
            continue
        if smiles in accepted:
            report["status"] = "duplicate"
            report["representative_source_row"] = accepted[smiles][0]
            continue
        accepted[smiles] = (
            source_index,
            *encode_graph(molecule, config.graph),
            labels,
            [measured[name] for name in registry.property_names],
        )
        report["status"] = "accepted"

    if digest(source.csv) != source_hash:
        raise ValueError("Source CSV changed during preprocessing")
    workdir = Path(config.workdir)
    if not accepted:
        write_jsonl(workdir / "preprocessing.jsonl", audit)
        raise ValueError("No molecules passed preprocessing; see preprocessing.jsonl")
    smiles = sorted(accepted)
    source_rows, adjacency, features, labels, properties = zip(
        *(accepted[key] for key in smiles)
    )
    groups = smiles
    if source.split == "scaffold":
        scaffolds = [scaffold_record(value) for value in smiles]
        if any(
            row["scaffold_method"] not in {"generic_murcko", "acyclic_unique_molecule"}
            for row in scaffolds
        ):
            write_jsonl(workdir / "preprocessing.jsonl", audit)
            raise ValueError(
                "Generic Murcko extraction failed. Use a compatible RDKit build or dataset.split='molecule'."
            )
        groups = [row["split_group_key"] for row in scaffolds]
    try:
        splits = _assign_splits(groups, np.stack(labels), source.fractions, config.seed)
    except ValueError:
        write_jsonl(workdir / "preprocessing.jsonl", audit)
        raise
    for i, row in enumerate(source_rows):
        audit[row].update(split=SPLITS[splits[i]], split_group=groups[i])
    metadata = {
        "format": 1,
        "contract": make_contract(config, registry),
        "preprocessing": {
            key: value for key, value in asdict(source).items() if key != "csv"
        },
        "source_sha256": source_hash,
        "rdkit": rdBase.rdkitVersion,
        "seed": config.seed,
        "property_names": list(registry.property_names),
        "audit_counts": dict(Counter(row["status"] for row in audit)),
        "partition_sizes": {
            split: int((splits == i).sum()) for i, split in enumerate(SPLITS)
        },
        "condition_support": {
            split: dict(
                zip(registry.names, np.stack(labels)[splits == i].sum(axis=0).tolist())
            )
            for i, split in enumerate(SPLITS)
        },
    }
    path = workdir / "dataset.npz"
    write_npz(
        path,
        metadata=np.asarray(json_text(metadata)),
        smiles=np.asarray(smiles),
        groups=np.asarray(groups),
        splits=splits,
        adjacency=np.stack(adjacency),
        features=np.stack(features),
        labels=np.stack(labels),
        properties=np.asarray(properties, dtype=np.float64),
    )
    write_jsonl(workdir / "preprocessing.jsonl", audit)
    return load_dataset(path)


def load_dataset(path) -> PreparedDataset:
    """Load an archive written by preprocess without NumPy pickle support."""
    with np.load(path, allow_pickle=False) as archive:
        metadata = json.loads(archive["metadata"].item())
        arrays = {
            name: archive[name]
            for name in (
                "smiles",
                "groups",
                "splits",
                "adjacency",
                "features",
                "labels",
                "properties",
            )
        }
    if metadata.get("format") != 1:
        raise ValueError(f"Unsupported dataset format: {path}")
    n = len(arrays["smiles"])
    contract = metadata["contract"]
    graph = contract["graph"]
    shapes = {
        "smiles": (n,),
        "groups": (n,),
        "splits": (n,),
        "adjacency": (n, graph["max_atoms"], graph["max_atoms"]),
        "features": (n, graph["max_atoms"]),
        "labels": (n, len(contract["condition_names"])),
        "properties": (n, len(metadata["property_names"])),
    }
    if any(arrays[key].shape != shape for key, shape in shapes.items()):
        raise ValueError(f"Incompatible dataset array dimensions: {path}")
    for key, count in (
        ("adjacency", len(graph["bond_channels"])),
        ("features", len(graph["atom_types"])),
        ("labels", 2),
        ("splits", len(SPLITS)),
    ):
        array = arrays[key]
        if array.dtype.kind not in "iu" or array.min() < 0 or array.max() >= count:
            raise ValueError(f"Invalid dataset {key} indices: {path}")
    if (
        len(set(arrays["smiles"])) != n
        or set(arrays["splits"]) != set(range(len(SPLITS)))
        or any(
            len(
                set(arrays["groups"][arrays["splits"] == i])
                & set(arrays["groups"][arrays["splits"] == j])
            )
            for i in range(len(SPLITS))
            for j in range(i)
        )
    ):
        raise ValueError(
            f"Dataset identities and groups must be unique across partitions: {path}"
        )
    return PreparedDataset(metadata=metadata, sha256=digest(path), **arrays)


def check_dataset(config, registry, dataset):
    expected = make_contract(config, registry)
    if json_text(expected) != json_text(dataset.contract):
        raise ValueError(
            "Prepared dataset is incompatible with the configured graph, registry or latent dimension"
        )
    options = {
        key: value for key, value in asdict(config.dataset).items() if key != "csv"
    }
    if (
        json_text(options) != json_text(dataset.metadata["preprocessing"])
        or config.seed != dataset.metadata["seed"]
    ):
        raise ValueError(
            "Dataset preprocessing or split settings changed; rerun preprocess"
        )
