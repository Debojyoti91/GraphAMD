import numpy as np
import pandas as pd
import pytest
from rdkit import Chem

from amortized_molgen.benchmarks.graphdit import GraphDiTProtocol, integer_timestep_hook
from amortized_molgen.benchmarks.protocols import OnlineTimings, ReinventProtocol
from amortized_molgen.chemistry.identity import (
    audited_identity,
    get_molecule,
    historical_decoded_identity,
)
from amortized_molgen.chemistry.preprocessing import (
    canonical_smiles,
    parse_smiles,
    standardize_mol,
)
from amortized_molgen.evaluation.qualification import (
    mark_unique_tiers,
    scaffold_smiles,
    score_decoded_molecule,
)
from amortized_molgen.evaluation.statistics import (
    exact_sign_flip_pvalue,
    matched_depth_yields,
    paired_bootstrap_interval,
)


@pytest.mark.parametrize("smiles", ["C(", "C(C)(C)(C)(C)C", "", "not a molecule"])
def test_invalid_chemical_inputs(smiles):
    assert parse_smiles(smiles)[0] is None
    assert audited_identity(smiles) is None
    with pytest.raises(ValueError):
        get_molecule(smiles)


def test_unsanitized_valence_failure_is_reported():
    unsanitized = Chem.MolFromSmiles("C(C)(C)(C)(C)C", sanitize=False)
    molecule, reason, steps = standardize_mol(unsanitized, "preserve")
    assert molecule is None and reason.startswith("final_sanitize_failed")
    assert not steps


def test_salt_and_stereochemical_representations():
    left = get_molecule("C[C@H](O)C(=O)[O-].[Na+]")
    right = get_molecule("C[C@@H](O)C(=O)O")
    assert canonical_smiles(left, isomeric=True) != canonical_smiles(
        right, isomeric=True
    )
    key = audited_identity("C[C@H](O)C(=O)[O-].[Na+]")
    assert key == audited_identity("C[C@@H](O)C(=O)O") == audited_identity(key)
    assert historical_decoded_identity("C[C@H](O)C(=O)O") == key


def test_quality_novelty_scaffold_and_request_are_separate():
    pyridine = get_molecule("n1ccccc1")
    reference = {"source_smiles": {"c1ccncc1"}, "source_scaffolds": set()}
    known = score_decoded_molecule(pyridine, "ok", "pyridine", reference)
    assert known["tier1"] == known["quality"] == known["valid"] == 1
    assert known["novel"] == known["tier3"] == 0
    assert known["scaffold_novel"] == 1
    wrong_request = score_decoded_molecule(pyridine, "ok", "triazine", reference)
    assert wrong_request["tier1"] == 0
    long_chain = get_molecule("CCCCCCCCCCCCCCCCCCCCc1ccncc1")
    assert (
        score_decoded_molecule(long_chain, "ok", "pyridine", reference)["quality"] == 0
    )
    assert scaffold_smiles(get_molecule("NCCN")) is None
    assert not score_decoded_molecule(None, "empty", "pyridine", reference)["valid"]


def test_historical_deduplication_scope():
    base = {
        "valid": 1.0,
        "tier1": 1.0,
        "tier3": 1.0,
        "novel": 1.0,
        "smiles": "c1ccncc1",
    }
    rows = [
        dict(base, method="a", target=target)
        for target in ("aromatic_n", "pyridine", "pyridine")
    ]
    assert mark_unique_tiers(pd.DataFrame(rows))["unique_tier3"].tolist() == [1, 1, 0]


def test_exact_sign_flip_and_bootstrap_units():
    assert exact_sign_flip_pvalue(np.array([2.0, 2.0, 2.0])) == 0.25
    assert exact_sign_flip_pvalue(np.array([-1.0, 1.0])) == 1.0
    assert paired_bootstrap_interval(np.array([3.0, 3.0]), replicates=200, seed=1) == (
        3.0,
        3.0,
    )


def test_matched_depth_keeps_failed_and_duplicate_attempts():
    first = ["a", "a", "", "b"]
    second = ["", "c", "", "c"]
    assert matched_depth_yields(first, second, replicates=7, seed=12) == (50.0, 25.0)
    with pytest.raises(ValueError):
        matched_depth_yields(first, [], replicates=7, seed=12)


def test_graphdit_hook_and_protocols():
    protocol = GraphDiTProtocol()
    data = {"t": np.array([0, 0.5, 0.998]), "other": 2}
    corrected, second = integer_timestep_hook(protocol.diffusion_steps)(
        None, (data, "untouched")
    )
    assert np.allclose(corrected["t"], [0, 250, 499])
    assert data["t"][1] == 0.5 and second == "untouched"
    assert protocol.epoch == 60 and protocol.guidance == 2.0
    budget = ReinventProtocol.equal_total(2500)
    assert (budget.adaptation_calls, budget.evaluation_calls, budget.total_calls) == (
        2000,
        500,
        2500,
    )
    result = OnlineTimings(2500, 100, 60, 15)
    assert result.generation_productivity == 100 and result.online_productivity == 80


def test_external_protocol_graph_gate_and_adaptation_reward():
    from amortized_molgen.benchmarks.reinvent import evaluate_smiles

    reference = {"c1ccncc1"}
    source_match = evaluate_smiles(
        "n1ccccc1",
        source_smiles=reference,
        target="pyridine",
        method="fixture",
        attempt_index=0,
    )
    assert source_match["valid"] and source_match["target_motif_hit"]
    assert not source_match["tier3_final_passing_exact_novel"]
    assert source_match["shaped_reward"] == pytest.approx(
        0.75 + 0.15 * source_match["qed"]
    )
    unsupported = evaluate_smiles(
        "CCCC[Ge](C)(C)C",
        source_smiles=reference,
        target="pyridine",
        method="fixture",
        attempt_index=1,
    )
    assert not unsupported["valid"]
    assert unsupported["failure_reason"].startswith("graph_ineligible:unsupported_atom")
