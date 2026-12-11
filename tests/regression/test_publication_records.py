import os
from collections import Counter, defaultdict
from pathlib import Path

import pytest

from amortized_molgen.chemistry.identity import get_molecule
from amortized_molgen.chemistry.quality import secondary_screen
from amortized_molgen.evaluation.archive import (
    COMMON_ORIGIN,
    FIGURES,
    MODULE30,
    STEP3,
    common_origin,
    csv_rows,
    flag,
    graphdit,
    reinvent_scaling,
)
from amortized_molgen.visualization.tables import (
    STEP4A_ZINC,
    main_table_rows,
    step4a_zinc_support_rows,
)

pytestmark = pytest.mark.archive


@pytest.fixture(scope="module")
def research_archive():
    setting = os.environ.get("AMG_ARCHIVE_ROOT")
    if not setting:
        pytest.skip("AMG_ARCHIVE_ROOT is unset")
    return Path(setting)


def test_table1_core_columns_against_separate_step3_summary(research_archive):
    archived = {
        row["method"]: row
        for row in csv_rows(research_archive / STEP3 / "SIX_METHODS_OVERALL.csv")
    }
    _, *computed = main_table_rows(research_archive)
    assert len(computed) == len(archived) == 6
    for method, attempts, validity, compliance, qualified, yield_pct, _ in computed:
        expected = archived[method]
        assert attempts == int(expected["attempts"]) == 50000
        assert qualified == int(expected["unique_tier3_n"])
        assert (validity, compliance, yield_pct) == pytest.approx(
            tuple(
                map(
                    float,
                    (
                        expected["validity_pct"],
                        expected["requested_hit_pct"],
                        expected["unique_tier3_pct"],
                    ),
                )
            )
        )


def test_step4a_zinc_support_table_from_eligible_registry(research_archive):
    summary = research_archive / STEP4A_ZINC / "STEP4A_TARGET_SUPPORT.csv"
    expected = {row["target"]: row for row in csv_rows(summary)}
    header, *rows = step4a_zinc_support_rows(research_archive)
    assert {row[0] for row in rows} == expected.keys()
    assert len(rows) == 10
    for row in rows:
        target = row[0]
        assert set(header) == expected[target].keys()
        for name, value in zip(header[1:], row[1:], strict=True):
            reference = expected[target][name]
            if name in {"lipinski_pass_pct", "median_qed"}:
                assert value == pytest.approx(float(reference), abs=5e-8, rel=0)
            elif name == "passed_gate":
                assert value == flag(reference)
            else:
                assert value == int(reference), (target, name)


def test_figure4_common_budget_uses_distinct_timing_boundaries(research_archive):
    graphdit_results = graphdit(research_archive)
    reinvent_results = reinvent_scaling(research_archive)["2500"]
    path = research_archive / FIGURES / "Figure4_common_budget_source.csv"
    rows = list(csv_rows(path))
    assert len(rows) == 4
    for row in rows:
        method = row["method"]
        budget = int(row["budget"])
        assert budget == 2500
        if row["protocol"] == "Graph DiT":
            result = graphdit_results[method]
            seconds = result["generation_seconds"]
        else:
            assert row["protocol"] == "REINVENT4"
            name = (
                "FINAL_CVAE_DIRECT_RESIDUAL_MLP_EQUAL_TOTAL_BUDGET"
                if method == "CVAE_MLP"
                else "REINVENT4_EQUAL_TOTAL_ORACLE_BUDGET"
            )
            result = reinvent_results[name]
            seconds = result["online_seconds"]
        assert result["attempts"] == 10 * budget
        assert float(row["seconds"]) == pytest.approx(seconds / 10)
        assert float(row["qualified_per_min"]) == pytest.approx(
            60 * result["qualified"] / seconds
        )
        assert float(row["yield_pct"]) == pytest.approx(
            100 * result["qualified"] / result["attempts"]
        )


def test_figure5_both_denominators_and_secondary_screen_candidate(research_archive):
    counts = defaultdict(Counter)
    for row in csv_rows(research_archive / COMMON_ORIGIN):
        counts[row["method"]].update(
            {
                "attempts": 1,
                "absent": flag(row["source_absent"]),
                "hits": flag(row["hit"]),
                "absent_hits": flag(row["source_absent"]) and flag(row["hit"]),
                "novel_hits": flag(row["donor_bank_novel"]) and flag(row["hit"]),
            }
        )
    totals = list(
        csv_rows(research_archive / FIGURES / "Figure5_quantitative_source.csv")
    )
    assert len(counts) == len(totals) == 4
    for row in totals:
        group = counts[row["method"]]
        assert group["attempts"] == 5000
        assert float(row["absent_hit_pct"]) == pytest.approx(
            100 * group["absent_hits"] / group["absent"]
        )
        assert float(row["hit_pct"]) == pytest.approx(
            100 * group["hits"] / group["attempts"]
        )
        assert float(row["donor_novel_hit_pct"]) == pytest.approx(
            100 * group["novel_hits"] / group["attempts"]
        )

    products = common_origin(research_archive, include_products=True)["products"]
    detail = (
        research_archive / MODULE30 / "30B_CHEMICAL_QUALITY/FIGURE5_CHEMISTRY_AUDIT.csv"
    )
    archived = {row["motif"]: row for row in csv_rows(detail)}
    assert len(archived) == len(products) == 10
    passed = 0
    for motif, smiles in products.items():
        reference = archived[motif]
        assert smiles == reference["archived_smiles"]
        screen = secondary_screen(get_molecule(smiles))
        assert screen.sa == pytest.approx(float(reference["SA_score"]), abs=1e-10)
        assert (len(screen.pains), len(screen.brenk)) == tuple(
            map(
                int,
                (
                    reference["PAINS_alert_count"],
                    reference["Brenk_alert_count"],
                ),
            )
        )
        assert screen.passes == flag(reference["secondary_chemistry_pass"])
        passed += screen.passes
    assert passed == 7
