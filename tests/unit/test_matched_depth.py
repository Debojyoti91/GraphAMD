import pytest

from amortized_molgen.evaluation.archive import CROSSED, matched_depth
from amortized_molgen.evaluation.matched_depth import (
    ARMS,
    module26_attempts,
    stratified_matched_depth,
)


def test_deduplication_counts_failures_and_respects_each_request():
    attempts = []
    for request, other in (("a", "b"), ("b", "a")):
        attempts.extend((request, request, True, "same") for _ in range(2))
        attempts.extend((request, other, False, "") for _ in range(2))
    result = stratified_matched_depth(
        attempts, motifs=("a", "b"), depth=2, repetitions=3
    )
    expected = {
        "pool_attempts": 4,
        "mean_pct": 50.0,
        "lower_95_pct": 50.0,
        "upper_95_pct": 50.0,
    }
    assert result["summary"][ARMS[0]] == result["summary"][ARMS[2]] == expected
    assert result["summary"][ARMS[1]]["mean_pct"] == 0
    assert result["summary"][ARMS[3]]["mean_pct"] == 0
    assert result["per_motif"][ARMS[0]]["b"] == dict(expected, pool_attempts=2)


def test_invalid_strata_fail_before_emitting_a_partial_report():
    with pytest.raises(ValueError, match="positive"):
        stratified_matched_depth([], depth=0)
    with pytest.raises(ValueError, match="distinct motifs"):
        stratified_matched_depth([], motifs=["a", "a"])
    with pytest.raises(ValueError, match="Unknown Module 26 motif"):
        stratified_matched_depth([("a", "foreign", True, "id")], motifs=["a"])
    with pytest.raises(
        ValueError, match="M26_source_negative/b has 0 attempts, requires 1"
    ):
        stratified_matched_depth(
            [("a", "a", True, "id"), ("a", "b", False, ""), ("b", "b", True, "id")],
            motifs=["a", "b"],
            depth=1,
        )


def test_recorded_flags_and_identities_are_used_without_chemical_reassessment():
    row = {
        "method": "B_fixed_MLP",
        "request": "pyridine",
        "source_motif": "fused_aza",
        "smiles": "raw-archive-id",
        "qualified": "True",
        "anchor_has_requested_motif": "True",
    }
    rows = [dict(method="A_fixed_CVAE"), row, dict(row, qualified="False")]
    assert list(module26_attempts(rows)) == [
        ("pyridine", "fused_aza", True, "raw-archive-id"),
        ("pyridine", "fused_aza", True, ""),
    ]
    with pytest.raises(ValueError, match="no canonical identity"):
        list(module26_attempts([dict(row, smiles="")]))
    with pytest.raises(ValueError, match="Unknown recorded Boolean"):
        list(module26_attempts([dict(row, anchor_has_requested_motif="unknown")]))


def test_mismatched_input_hash_is_rejected(tmp_path):
    path = tmp_path / CROSSED
    path.parent.mkdir(parents=True)
    path.write_bytes(b"unverified archives must not enter the replay")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        matched_depth(tmp_path)
