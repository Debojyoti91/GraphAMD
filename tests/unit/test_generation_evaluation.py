import pandas as pd
from amortized_molgen.evaluation.generation_evaluation import (
    diagnose_target,
    make_decision_table,
    safe_percent,
    summarize_candidates,
)


def test_safe_percent():
    assert safe_percent(1, 4) == 25.0
    assert safe_percent(1, 0) == 0.0


def test_summarize_candidates():
    frame = pd.DataFrame(
        [
            {
                "target": "a",
                "tier1_target_motif_hit": True,
                "tier2_target_motif_hit_exact_novel": True,
                "tier3_final_passing_exact_novel": True,
                "qed": 0.7,
                "scaffold_novel_exact": True,
            },
            {
                "target": "a",
                "tier1_target_motif_hit": False,
                "tier2_target_motif_hit_exact_novel": False,
                "tier3_final_passing_exact_novel": False,
                "qed": 0.2,
                "scaffold_novel_exact": False,
            },
        ]
    )
    result = summarize_candidates(
        frame, motif_names=("a", "b"), mode="prior", seed=42, attempts_per_target=10
    )
    first = result[result.target == "a"].iloc[0]
    assert first.tier0_decoded_unique_n == 2
    assert first.tier1_target_motif_hit_n == 1
    assert first.tier1_percent_of_attempts == 10.0
    assert result[result.target == "b"].iloc[0].tier0_decoded_unique_n == 0


def test_decision_table_and_diagnosis():
    prior = pd.DataFrame(
        [
            {
                "target": "a",
                "tier0_percent_of_attempts": 50.0,
                "tier1_percent_of_attempts": 2.0,
                "tier1_percent_of_tier0": 4.0,
                "tier3_percent_of_attempts": 1.0,
            }
        ]
    )
    oracle = pd.DataFrame(
        [
            {
                "target": "a",
                "tier0_percent_of_attempts": 60.0,
                "tier1_percent_of_attempts": 20.0,
                "tier1_percent_of_tier0": 33.0,
                "tier3_percent_of_attempts": 8.0,
            }
        ]
    )
    bank = oracle.copy()
    recon = pd.DataFrame([{"target": "a", "target_survived_pct_of_decoded": 40.0}])
    table = make_decision_table(
        motif_names=("a",),
        prior_summary=prior,
        oracle_summary=oracle,
        posterior_bank_summary=bank,
        reconstruction_summary=recon,
        seed=42,
    )
    assert table.iloc[0].diagnosis == "DECODER_HAS_SIGNAL_PRIOR_SAMPLING_WEAK"
    assert (
        diagnose_target({"reconstruction_target_survived_pct_of_decoded": 10.0})
        == "PATCHED_READOUT_HELPED_BUT_RECONSTRUCTION_STILL_WEAK"
    )
