import csv
import os
from collections import Counter
from itertools import product
from pathlib import Path

import numpy as np
import pytest

from amortized_molgen.evaluation.archive import CROSSED_SHA256, matched_depth
from amortized_molgen.evaluation.matched_depth import ARMS
from amortized_molgen.optimization.vocabulary import MOTIF_NAMES

pytestmark = pytest.mark.archive
REFERENCE = (
    Path(__file__).resolve().parents[3]
    / "audit_inputs"
    / "matched_depth"
    / "SOURCE_POSITIVITY_PER_MOTIF.csv"
)


def test_matched_depth_against_reported_module26_aggregates():
    setting = os.environ.get("AMG_ARCHIVE_ROOT")
    if not setting:
        pytest.skip("AMG_ARCHIVE_ROOT is unset")
    result = matched_depth(Path(setting))
    assert result["archive_sha256"] == CROSSED_SHA256
    assert result["method"] == "B_fixed_MLP"
    assert (result["seed"], result["depth_per_request"], result["repetitions"]) == (
        20261231,
        200,
        1000,
    )
    reported = (
        (27562, 26.89260, 25.34875, 28.60000),
        (22438, 1.69680, 1.25000, 2.10125),
        (5000, 27.36120, 26.05000, 28.70000),
        (45000, 17.93635, 16.65000, 19.20000),
    )
    assert tuple(result["summary"]) == ARMS
    for arm, (pool, mean, lower, upper) in zip(ARMS, reported, strict=True):
        assert result["summary"][arm] == pytest.approx(
            dict(
                pool_attempts=pool,
                mean_pct=mean,
                lower_95_pct=lower,
                upper_95_pct=upper,
            ),
            abs=1e-9,
            rel=0,
        )
        details = result["per_motif"][arm]
        assert tuple(details) == MOTIF_NAMES
        assert sum(x["pool_attempts"] for x in details.values()) == pool
        assert sum(x["mean_pct"] for x in details.values()) / len(
            details
        ) == pytest.approx(mean)


def test_matched_depth_against_historical_per_motif_records():
    reference_setting = os.environ.get("AMG_MATCHED_DEPTH_REFERENCE")
    path = Path(reference_setting) if reference_setting else REFERENCE
    if not path.is_file() and not reference_setting:
        pytest.skip("Historical SOURCE_POSITIVITY_PER_MOTIF.csv is unavailable")
    setting = os.environ.get("AMG_ARCHIVE_ROOT")
    if not setting:
        pytest.skip("AMG_ARCHIVE_ROOT is unset")

    replay = matched_depth(Path(setting))["per_motif"]
    actual = {
        (arm, request): metrics
        for arm, requests in replay.items()
        for request, metrics in requests.items()
    }
    integer_fields = {"pool_attempts"}
    float_fields = {"mean_pct", "lower_95_pct", "upper_95_pct"}
    numeric_fields = integer_fields | float_fields

    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames or []
        assert len(fields) == len(set(fields)), "Duplicate reference columns"
        assert set(fields) == {"arm", "request"} | numeric_fields
        rows = list(reader)
    assert len(rows) == 60
    assert sorted(Counter(row["arm"] for row in rows).values()) == [10] * 6
    selected = [row for row in rows if row["arm"] in ARMS]
    expected = {(row["arm"], row["request"]): row for row in selected}
    assert len(expected) == len(selected) == 40
    assert actual.keys() == expected.keys() == set(product(ARMS, MOTIF_NAMES))

    for key, metrics in actual.items():
        assert metrics.keys() == numeric_fields
        row = expected[key]
        for field in sorted(integer_fields):
            assert type(metrics[field]) is int
            assert metrics[field] == int(row[field]), (key, field)
        for field in sorted(float_fields):
            value = float(row[field])
            assert np.isfinite(value) and np.isfinite(metrics[field]), (key, field)
            np.testing.assert_allclose(
                metrics[field], value, rtol=1e-12, atol=1e-12, err_msg=f"{key} {field}"
            )
