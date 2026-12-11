from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from amortized_molgen.chemistry.preprocessing import (
    ATOM_TO_IDX,
    MOTIF_TO_IDX,
    PreprocessingConfig,
    run_preprocessing,
    validate_graph_arrays,
)


def test_preprocessing_preserves_row_audit_and_builds_valid_graph_arrays(tmp_path):
    source = tmp_path / "source.csv"
    source.write_text(
        "smiles\n[Cl-].c1cc[nH+]cc1\nn1ccccc1\nNCCN\nC(C)(C)(C)(C)C\n[GeH3]CC\n"
    )
    cfg = PreprocessingConfig(
        data_csv=str(source), out_dir=str(tmp_path / "graph"), progress_every=1
    )
    result = run_preprocessing(cfg)
    frame = result["graph_rows"]
    assert frame["graph_key_smiles"].tolist() == ["NCCN", "c1ccncc1"]
    manifest = result["manifest"]
    counts = manifest["stage_counts"]
    assert counts["duplicates_removed_for_graph_identity"] == 1
    assert counts["parse_rejected"] == 1
    assert counts["broad_only_n_rich_rows"] == 1
    assert counts["graph_dataset_rows"] == 2
    assert len(pd.read_csv(manifest["outputs"]["all_input_rows"])) == 5
    with np.load(manifest["outputs"]["graph_arrays"], allow_pickle=False) as loaded:
        assert loaded["motif_matrix"][0, MOTIF_TO_IDX["n_rich"]] == 1
        assert loaded["motif_matrix"][0, MOTIF_TO_IDX["strict_n_rich"]] == 0
        assert loaded["motif_matrix"][1, MOTIF_TO_IDX["pyridine"]] == 1
        assert loaded["features"][1, :, ATOM_TO_IDX["N"]].sum() == 1
        assert loaded["adjacency"][1, :, :, 4].sum() == 12
        arrays = dict(loaded)
    arrays["adjacency"][0, 0, 0] = 0
    arrays["adjacency"][0, 0, 1] = 0
    arrays["features"][0, 0] = 0
    with pytest.raises(AssertionError, match="adjacency_symmetric.*features_one_hot"):
        validate_graph_arrays(frame, arrays, cfg)

    table_only = run_preprocessing(
        replace(cfg, out_dir=str(tmp_path / "table"), save_graph_arrays=False)
    )
    assert table_only["manifest"]["outputs"]["graph_arrays"] is None
    assert (
        table_only["manifest"]["dataset_content_sha256"]
        == manifest["dataset_content_sha256"]
    )


def test_empty_graph_partition_and_bad_input_schema(tmp_path):
    source = tmp_path / "source.csv"
    cfg = PreprocessingConfig(data_csv=str(source), out_dir=str(tmp_path / "graph"))
    with pytest.raises(FileNotFoundError, match="Input CSV"):
        run_preprocessing(cfg)
    source.write_text("wrong\nCCO\n")
    with pytest.raises(ValueError, match="Missing SMILES column"):
        run_preprocessing(cfg)
    source.write_text("smiles\nCC\n")
    with pytest.raises(ValueError, match="max_rows"):
        run_preprocessing(replace(cfg, max_rows=0))
    result = run_preprocessing(cfg)
    assert result["manifest"]["stage_counts"]["graph_dataset_rows"] == 0
    assert result["manifest"]["validation"]["status"] == "PASS"
    with np.load(
        result["manifest"]["outputs"]["graph_arrays"], allow_pickle=False
    ) as arrays:
        assert arrays["adjacency"].shape == (0, 37, 37, 5)
