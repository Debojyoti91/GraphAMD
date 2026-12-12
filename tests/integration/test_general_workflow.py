"""Exercise archive-independent training and the persisted model contracts."""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from amortized_molgen.chemistry.preprocessing import MOTIF_NAMES
from amortized_molgen.cli import main
from amortized_molgen.workflow import (
    ConditionRegistry,
    PipelineConfig,
    evaluate,
    generate,
    load_checkpoint,
    load_config,
    load_dataset,
    load_pairs,
    preprocess,
    student_endpoints,
    train_cvae,
)
from amortized_molgen.workflow.config import GraphConfig
from amortized_molgen.workflow.dataset import SPLITS, encode_graph, identity
from amortized_molgen.workflow.decoding import reconstruct
from amortized_molgen.workflow.storage import read_jsonl

EXAMPLE = (
    Path(__file__).resolve().parents[2] / "examples" / "general-purpose" / "config.json"
)


@pytest.fixture
def config(tmp_path):
    return replace(load_config(EXAMPLE), workdir=str(tmp_path))


def test_cli_run_and_offline_inference_from_user_checkpoints(config, tmp_path):
    from dataclasses import asdict

    path = tmp_path / "config.json"
    path.write_text(json.dumps(asdict(config)), encoding="utf-8")
    main(["run", "--config", str(path)])
    dataset = load_dataset(tmp_path / "dataset.npz")
    assert dataset.metadata["audit_counts"] == {
        "accepted": 30,
        "duplicate": 1,
        "parse_failed": 1,
    }
    assert dataset.labels.shape == (30, 2)
    assert (dataset.labels.sum(axis=1) > 1).any()
    attempts = read_jsonl(tmp_path / "evaluated.jsonl")
    assert len(attempts) == 15
    assert set(row["method"] for row in attempts) == {"base", "teacher", "student"}
    for index in range(5):
        assert (
            len(
                {
                    row["anchor_smiles"]
                    for row in attempts
                    if row["start_index"] == index
                }
            )
            == 1
        )
    assert any(row["valid"] for row in attempts)
    assert any(row["duplicate"] for row in attempts)
    assert all(
        row["correction_rms"] <= 0.1001
        for row in attempts
        if row["method"] == "teacher"
    )

    pairs = load_pairs(tmp_path / "teacher-pairs.npz")
    for split, values in pairs.splits.items():
        assert np.isin(values["anchor_row"], dataset.rows(split)).all()
        assert values["z_optimized"].shape[1] == 8
        assert np.all(
            values["ranker_utility_optimized"] >= values["ranker_utility_base"] - 1e-5
        )
    student = load_checkpoint(tmp_path / "student.npz", kind="student")
    assert student.normalization["means"].shape == (2, 8)
    assert (
        student.metadata["provenance"]["objectives"][1]["name"] == "example_measurement"
    )
    starts = np.zeros((3, 8), dtype=np.float32)
    np.testing.assert_array_equal(
        student_endpoints(student, starts, 0, alpha=0), starts
    )

    offline = replace(
        config,
        workdir=str(tmp_path / "offline"),
        dataset=replace(config.dataset, csv=None),
        generation=replace(
            config.generation, methods=("student",), correction_strength=0.0
        ),
    )
    paths = {"cvae": tmp_path / "cvae.npz", "student": tmp_path / "student.npz"}
    records = generate(offline, starts=starts, **paths)
    assert len(records) == 3
    assert all(row["latent_displacement_rms"] == 0 for row in records)
    anchors = generate(offline, anchors=["CCO", "CCCO"], **paths)
    assert [row["anchor_smiles"] for row in anchors] == ["CCO", "CCCO"]
    reversed_registry = replace(offline, conditions=tuple(reversed(offline.conditions)))
    with pytest.raises(ValueError, match="incompatible graph, condition order"):
        generate(reversed_registry, starts=starts, **paths)
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        load_checkpoint(paths["cvae"], sha256="0" * 64)


def test_cvae_resume_matches_uninterrupted_training(config, tmp_path):
    prepared = preprocess(config)
    short = replace(config, cvae=replace(config.cvae, epochs=1, patience=5))
    train_cvae(short, dataset=prepared)
    (tmp_path / "cvae.npz").unlink()
    continued = replace(config, cvae=replace(config.cvae, epochs=3, patience=5))
    resumed = train_cvae(continued, dataset=prepared, resume=True)
    other = replace(continued, workdir=str(tmp_path / "separate"))
    fresh = train_cvae(other, dataset=prepared)
    assert (
        resumed.metadata["provenance"]["epoch"] == fresh.metadata["provenance"]["epoch"]
    )
    for key, tensor in resumed.model.state_dict().items():
        torch.testing.assert_close(
            tensor, fresh.model.state_dict()[key], rtol=0, atol=0
        )


def test_scaffold_groups_are_disjoint_and_repeatable(config):
    config = replace(config, dataset=replace(config.dataset, split="scaffold"))
    first = preprocess(config)
    second = preprocess(config)
    np.testing.assert_array_equal(first.splits, second.splits)
    grouped = {split: set(first.groups[first.rows(split)]) for split in SPLITS}
    assert all(grouped[split] for split in SPLITS)
    assert sum(map(len, grouped.values())) == len(set(first.groups))
    aromatic_group = first.groups[np.where(first.smiles == "Oc1ccccc1")[0].item()]
    other = first.groups[np.where(first.smiles == "c1ccncc1")[0].item()]
    assert aromatic_group == other


def test_evaluation_keeps_failed_and_repeated_attempts(config):
    pairs = [
        {"smiles": smiles, "request": "nitrogen_or_oxygen"}
        for smiles in ("CCO", "OCC", "unparseable", None, "CCCOC(C)C")
    ]
    records, summary = evaluate(config, pairs)
    assert len(records) == 5
    assert records[0]["novel"] is False
    assert records[1]["duplicate"] is True
    assert records[2]["valid"] is records[3]["valid"] is False
    assert records[4]["novel"] is True
    assert summary["groups"][0]["novel_assessed"] == 3
    unknown = replace(
        config,
        qualification=replace(
            config.qualification, reference_csv=None, require_novel=False
        ),
    )
    records, summary = evaluate(unknown, pairs)
    assert all(row["novel"] is None for row in records)
    assert summary["novelty_reference"] is None
    assert summary["groups"][0]["novel"] is None


def test_config_validation_and_explicit_predicate_registration():
    with pytest.raises(ValueError, match="unknown keys"):
        PipelineConfig.from_mapping({"cvae": {"latent_dims": 3}})
    with pytest.raises(ValueError, match="Invalid SMARTS"):
        ConditionRegistry.from_config(
            PipelineConfig.from_mapping(
                {
                    "conditions": [{"name": "broken", "kind": "smarts", "value": "["}],
                }
            )
        )
    historical = ConditionRegistry.from_config(
        PipelineConfig(condition_profile="historical")
    )
    assert historical.names == MOTIF_NAMES

    custom = PipelineConfig.from_mapping(
        {
            "conditions": [
                {"name": "three_heavy_atoms", "kind": "python", "value": "atoms_v1"}
            ],
            "properties": [{"name": "my_size", "function": "size_v1"}],
        }
    )
    with pytest.raises(ValueError, match="Register trusted callable"):
        ConditionRegistry.from_config(custom)
    registry = ConditionRegistry.from_config(
        custom,
        functions={
            "atoms_v1": lambda mol: mol.GetNumHeavyAtoms() == 3,
            "size_v1": lambda mol: mol.GetNumHeavyAtoms() * 1.5,
        },
    )
    molecule, _, _ = identity("CCO", custom.graph)
    assert registry.annotate(molecule).tolist() == [1]
    assert registry.measure(molecule)["my_size"] == 4.5


def test_ring_first_accepts_configurable_vocabulary_and_small_molecules(config):
    graph = GraphConfig(
        atom_types=("PAD", "O", "C", "N"),
        bond_channels=("NO_BOND", "AROMATIC", "SINGLE"),
        min_atoms=2,
        max_atoms=6,
    )
    from rdkit import Chem

    for original in ("CO", "c1ccncc1"):
        molecule, smiles, _ = identity(original, graph)
        bonds, atoms = encode_graph(molecule, graph)
        decoded, reason, _ = reconstruct(
            np.eye(len(graph.bond_channels))[bonds],
            np.eye(len(graph.atom_types))[atoms],
            graph,
            config.generation,
        )
        assert reason == "ok"
        assert Chem.MolToSmiles(decoded) == smiles


def test_generic_checkpoint_rejects_pickle_with_global(tmp_path):
    checkpoint = tmp_path / "unsupported.pt"
    torch.save({"metadata_json": Path}, checkpoint)
    with pytest.raises(ValueError, match="Cannot load generic checkpoint"):
        load_checkpoint(checkpoint)
    object_array = tmp_path / "object.npz"
    np.savez(object_array, metadata=np.asarray({"callable": Path}, dtype=object))
    with pytest.raises(ValueError, match="Object arrays cannot be loaded"):
        load_checkpoint(object_array)
