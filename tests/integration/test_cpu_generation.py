"""CPU pipeline using deliberately calibrated software-test weights."""

import numpy as np
import pandas as pd
import torch

from amortized_molgen.chemistry.identity import get_molecule
from amortized_molgen.chemistry.preprocessing import PreprocessingConfig, mol_to_graph
from amortized_molgen.chemistry.quality import (
    maximum_source_similarity,
    morgan_fingerprint,
)
from amortized_molgen.evaluation.qualification import mark_unique_tiers
from amortized_molgen.evaluation.statistics import paired_percentage_points
from amortized_molgen.generation.pipeline import encode_anchor, generate
from amortized_molgen.models.cvae_model import CVAEConfig, OriginalCVAEOnlyBundle
from amortized_molgen.optimization.residual import (
    DirectConditionalResidualMLP,
    ResidualConfig,
)


def test_standardization_to_qualified_product_and_statistics():
    torch.manual_seed(17)
    model = OriginalCVAEOnlyBundle(CVAEConfig(encoder_hidden=16, decoder_hidden=16))
    student = DirectConditionalResidualMLP(
        ResidualConfig(hidden_dim=16, residual_blocks=1)
    )
    product = get_molecule("c1ccncc1")
    adjacency, features = mol_to_graph(product, PreprocessingConfig())
    with torch.no_grad():
        model.decoder.adjacency_output.weight.zero_()
        model.decoder.adjacency_output.bias.copy_(
            torch.as_tensor(adjacency.flatten() * 10)
        )
        model.decoder.feature_output.weight.zero_()
        model.decoder.feature_output.bias.copy_(
            torch.as_tensor(features.flatten() * 10)
        )
    start = encode_anchor(model, "[Cl-].c1cc[nH+]cc1", "pyridine")
    assert start.shape == (1, 128)
    assert np.isfinite(start).all()
    means = np.zeros((10, 128), np.float32)
    scales = np.ones_like(means)
    source = get_molecule("c1ccccc1")
    rows = generate(
        model,
        student,
        np.repeat(start, 2, axis=0),
        "pyridine",
        means,
        scales,
        {"c1ccccc1"},
    )
    assert [row["smiles"] for row in rows] == ["c1ccncc1"] * 2
    assert all(row["tier3"] == 1.0 and row["scaffold_novel"] == 1.0 for row in rows)
    frame = pd.DataFrame(rows).assign(method="fixture", target="pyridine")
    assert mark_unique_tiers(frame)["unique_tier3"].sum() == 1
    assert paired_percentage_points([0], [1], [2]).tolist() == [50.0]
    assert 0 < maximum_source_similarity(product, [morgan_fingerprint(source)]) < 1
