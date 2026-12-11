import os
from collections import defaultdict
from pathlib import Path

import pytest

from amortized_molgen.evaluation.archive import MODULE30, csv_rows, failure_modes

pytestmark = pytest.mark.archive


def test_raw_failure_modes_match_independent_report():
    setting = os.environ.get("AMG_ARCHIVE_ROOT")
    if not setting:
        pytest.skip("AMG_ARCHIVE_ROOT is unset")
    root = Path(setting)
    published = defaultdict(list)
    report = root / MODULE30 / "30C_FAILURE_MODES/FAILURE_REASON_COUNTS.csv"
    for row in csv_rows(report):
        method = row.pop("method")
        row["count"] = int(row["count"])
        published[method].append(row)
    result = failure_modes(root)
    assert result == published
    assert {
        method: sum(row["count"] for row in rows) for method, rows in result.items()
    } == {
        "CVAE_MLP": 25000,
        "Graph_DiT": 25000,
    }
