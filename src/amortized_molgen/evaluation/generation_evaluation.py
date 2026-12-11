from __future__ import annotations

from typing import Any, Dict, Mapping, Sequence

import pandas as pd


def safe_percent(numerator: float, denominator: float) -> float:
    return 100.0 * float(numerator) / float(denominator) if denominator else 0.0


def diagnose_target(row: Mapping[str, Any]) -> str:
    prior = float(row.get("prior_tier1_pct_attempts", 0.0))
    oracle = float(row.get("oracle_tier1_pct_attempts", 0.0))
    bank = float(row.get("posterior_bank_tier1_pct_attempts", 0.0))
    reconstruction = float(
        row.get("reconstruction_target_survived_pct_of_decoded", 0.0)
    )
    if reconstruction < 25.0:
        return "PATCHED_READOUT_HELPED_BUT_RECONSTRUCTION_STILL_WEAK"
    if oracle > prior + 5.0 or bank > prior + 5.0:
        return "DECODER_HAS_SIGNAL_PRIOR_SAMPLING_WEAK"
    if prior >= 20.0:
        return "USABLE_PATCHED_CVAE_PRIOR_SIGNAL"
    return "MODERATE_SIGNAL_NEEDS_CONDITION_OR_PRIOR_IMPROVEMENT"


def summarize_candidates(
    candidates: pd.DataFrame,
    *,
    motif_names: Sequence[str],
    mode: str,
    seed: int,
    attempts_per_target: int,
) -> pd.DataFrame:
    rows = []
    for target in motif_names:
        subset = (
            candidates[candidates["target"] == target].copy()
            if not candidates.empty
            else pd.DataFrame()
        )
        tier0_n = int(len(subset))
        tier1_n = int(subset["tier1_target_motif_hit"].sum()) if not subset.empty else 0
        tier2_n = (
            int(subset["tier2_target_motif_hit_exact_novel"].sum())
            if not subset.empty
            else 0
        )
        tier3_n = (
            int(subset["tier3_final_passing_exact_novel"].sum())
            if not subset.empty
            else 0
        )
        rows.append(
            {
                "mode": str(mode),
                "target": str(target),
                "seed": int(seed),
                "n_attempts": int(attempts_per_target),
                "tier0_decoded_unique_n": tier0_n,
                "tier0_percent_of_attempts": safe_percent(tier0_n, attempts_per_target),
                "tier1_target_motif_hit_n": tier1_n,
                "tier1_percent_of_attempts": safe_percent(tier1_n, attempts_per_target),
                "tier1_percent_of_tier0": safe_percent(tier1_n, tier0_n),
                "tier2_target_motif_hit_exact_novel_n": tier2_n,
                "tier2_percent_of_attempts": safe_percent(tier2_n, attempts_per_target),
                "tier3_final_passing_exact_novel_n": tier3_n,
                "tier3_percent_of_attempts": safe_percent(tier3_n, attempts_per_target),
                "mean_qed_tier1": float(
                    subset.loc[subset["tier1_target_motif_hit"], "qed"].mean()
                )
                if tier1_n
                else 0.0,
                "mean_qed_tier3": float(
                    subset.loc[subset["tier3_final_passing_exact_novel"], "qed"].mean()
                )
                if tier3_n
                else 0.0,
                "scaffold_novel_tier1_pct": safe_percent(
                    int(
                        subset.loc[
                            subset["tier1_target_motif_hit"], "scaffold_novel_exact"
                        ].sum()
                    )
                    if tier1_n
                    else 0,
                    tier1_n,
                ),
            }
        )
    return pd.DataFrame(rows)


def make_decision_table(
    *,
    motif_names: Sequence[str],
    prior_summary: pd.DataFrame,
    oracle_summary: pd.DataFrame,
    posterior_bank_summary: pd.DataFrame,
    reconstruction_summary: pd.DataFrame,
    seed: int,
) -> pd.DataFrame:
    def pick(summary: pd.DataFrame, target: str, prefix: str) -> Dict[str, float]:
        subset = (
            summary[summary["target"] == target]
            if not summary.empty
            else pd.DataFrame()
        )
        if subset.empty:
            return {
                f"{prefix}_tier0_pct_attempts": 0.0,
                f"{prefix}_tier1_pct_attempts": 0.0,
                f"{prefix}_tier1_pct_tier0": 0.0,
                f"{prefix}_tier3_pct_attempts": 0.0,
            }
        row = subset.iloc[0]
        return {
            f"{prefix}_tier0_pct_attempts": float(
                row.get("tier0_percent_of_attempts", 0.0)
            ),
            f"{prefix}_tier1_pct_attempts": float(
                row.get("tier1_percent_of_attempts", 0.0)
            ),
            f"{prefix}_tier1_pct_tier0": float(row.get("tier1_percent_of_tier0", 0.0)),
            f"{prefix}_tier3_pct_attempts": float(
                row.get("tier3_percent_of_attempts", 0.0)
            ),
        }

    rows = []
    for target in motif_names:
        row: Dict[str, Any] = {"seed": int(seed), "target": str(target)}
        row.update(pick(prior_summary, target, "prior"))
        row.update(pick(oracle_summary, target, "oracle"))
        row.update(pick(posterior_bank_summary, target, "posterior_bank"))
        recon = reconstruction_summary[reconstruction_summary["target"] == target]
        row["reconstruction_target_survived_pct_of_decoded"] = (
            float(recon.iloc[0].get("target_survived_pct_of_decoded", 0.0))
            if not recon.empty
            else 0.0
        )
        row["oracle_minus_prior_tier1_pct_attempts"] = (
            row["oracle_tier1_pct_attempts"] - row["prior_tier1_pct_attempts"]
        )
        row["posterior_bank_minus_prior_tier1_pct_attempts"] = (
            row["posterior_bank_tier1_pct_attempts"] - row["prior_tier1_pct_attempts"]
        )
        row["diagnosis"] = diagnose_target(row)
        rows.append(row)
    return pd.DataFrame(rows)
