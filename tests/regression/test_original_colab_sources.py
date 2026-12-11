import ast
import hashlib
import json
from pathlib import Path

import pytest


def test_recovered_colab_cells_match_the_extracted_source_digests():
    root = Path(__file__).resolve().parents[2]
    directory = root / "reproducibility/original_colab"
    if not (root / ".git").exists() and not directory.is_dir():
        pytest.skip("Recovered Colab source checks require the audit checkout")
    manifest = json.loads((directory / "MANIFEST.json").read_text(encoding="utf-8"))
    assert manifest.keys() == {path.name for path in directory.glob("*.py.txt")}
    for filename, record in manifest.items():
        source = (directory / filename).read_bytes()
        assert hashlib.sha256(source).hexdigest() == record["cell_source_sha256"]
        ast.parse(source, filename=filename)
