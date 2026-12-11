import numpy as np
import pandas as pd
import pytest
import torch
from rdkit import Chem

from amortized_molgen.benchmarks.graphdit import generate_graphdit
from amortized_molgen.benchmarks.protocols import OnlineTimings, ReinventProtocol
from amortized_molgen.benchmarks.reinvent import (
    evaluate_smiles,
    exact_two_sided_sign_test_pvalue,
    hierarchical_bootstrap_mean_ci,
)
from amortized_molgen.chemistry.identity import audited_identity, get_molecule
from amortized_molgen.chemistry.preprocessing import canonical_smiles, standardize_mol
from amortized_molgen.chemistry.quality import (
    SecondaryScreen,
    maximum_source_similarity,
    morgan_fingerprint,
)
from amortized_molgen.evaluation import qualification
from amortized_molgen.evaluation.failure_modes import raw_output_diagnostic
from amortized_molgen.evaluation.statistics import (
    exact_sign_flip_pvalue,
    paired_bootstrap_interval,
    paired_percentage_points,
)
from amortized_molgen.optimization.residual import latent_recovery_metrics
from amortized_molgen.optimization.teacher import (
    CLASSIFICATION_HEADS,
    make_ranker_dataset,
    ranker_loss,
)
from amortized_molgen.optimization.transport import (
    m27_graph_distillation_loss,
    retrieve_prototypes,
)
from amortized_molgen.optimization.vocabulary import MOTIF_NAMES


@pytest.mark.parametrize(
    ("smiles", "classification"),
    [
        ("", "empty_or_none_return"),
        ("C(", "parse_failure"),
        ("C(C)(C)(C)(C)C", "sanitization_failure:SANITIZE_PROPERTIES"),
        ("CCO.[Na+]", "sanitizable_disconnected"),
        ("n1ccccc1", "sanitizable_connected"),
    ],
)
def test_raw_smiles_failure_categories(smiles, classification):
    assert raw_output_diagnostic(smiles) == classification


@pytest.mark.parametrize(
    ("policy", "steps", "fragments", "charge"),
    [
        ("preserve", [], 2, 0),
        ("cleanup", ["cleanup"], 2, 0),
        ("cleanup_parent", ["cleanup", "fragment_parent"], 1, 1),
        ("cleanup_parent_uncharge", ["cleanup", "fragment_parent", "uncharge"], 1, 0),
    ],
)
def test_standardization_policies_preserve_input_and_report_steps(
    policy, steps, fragments, charge
):
    source = Chem.MolFromSmiles("[Cl-].c1cc[nH+]cc1")
    original = canonical_smiles(source, isomeric=True)
    result, reason, applied = standardize_mol(source, policy)
    assert reason == "ok" and applied == steps
    assert len(Chem.GetMolFrags(result)) == fragments
    assert Chem.GetFormalCharge(result) == charge
    assert canonical_smiles(source, isomeric=True) == original
    assert audited_identity("c1cc[nH+]cc1.[Cl-]") == "c1ccncc1"


def test_exact_achiral_fingerprint_and_secondary_gate_boundaries():
    query = get_molecule("C[C@H](O)C(=O)O")
    enantiomer = get_molecule("C[C@@H](O)C(=O)O")
    reference = [
        morgan_fingerprint(get_molecule("c1ccccc1")),
        morgan_fingerprint(enantiomer),
    ]
    assert maximum_source_similarity(query, reference) == 1.0
    assert reference[1].GetNumBits() == 2048
    with pytest.raises(ValueError, match="nonempty"):
        maximum_source_similarity(query, [])
    assert SecondaryScreen(6.0, (), ()).passes
    assert not SecondaryScreen(6.01, (), ()).passes
    assert not SecondaryScreen(1.0, ("PAINS",), ()).passes
    assert not SecondaryScreen(1.0, (), ("Brenk",)).passes


@pytest.mark.parametrize(
    ("field", "value"),
    [("MW", 500.01), ("LogP", 5.01), ("HBD", 6), ("HBA", 11), ("qed", 0.249)],
)
def test_each_qualification_threshold(monkeypatch, field, value):
    molecule = get_molecule("c1ccncc1")
    reference = {"source_smiles": set(), "source_scaffolds": {"c1ccncc1"}}
    props = {"MW": 500.0, "LogP": 5.0, "HBD": 5.0, "HBA": 10.0, "qed": 0.25}
    monkeypatch.setattr(qualification, "descriptor_dict", lambda _: props)
    accepted = qualification.score_decoded_molecule(
        molecule, "ok", "pyridine", reference
    )
    assert accepted["tier3"] == 1 and accepted["scaffold_novel"] == 0
    props[field] = value
    rejected = qualification.score_decoded_molecule(
        molecule, "ok", "pyridine", reference
    )
    assert rejected["tier3"] == rejected["quality"] == 0
    assert rejected["tier1"] == rejected["valid"] == rejected["novel"] == 1


def test_paired_analysis_checks_denominators_and_filters_invalid_signs():
    assert paired_percentage_points([0, 2], [1, 1], [10, 4]).tolist() == [10, -25]
    with pytest.raises(ValueError, match="positive attempt"):
        paired_percentage_points([0, 2], [1, 1], [10, 0])
    assert exact_sign_flip_pvalue([np.nan, np.inf]) == 1.0
    assert exact_sign_flip_pvalue([2, 3, np.nan]) == 0.5
    with pytest.raises(ValueError, match="finite paired differences"):
        paired_bootstrap_interval([np.nan], replicates=10, seed=1)
    with pytest.raises(ValueError, match="Invalid bootstrap settings"):
        paired_bootstrap_interval([1.0], replicates=0, seed=1)


@pytest.mark.parametrize(
    ("raw", "failure"),
    [(None, "empty_smiles"), (float("nan"), "empty_smiles"), ("C(", "parse_failed")],
)
def test_reinvent_failed_attempts_are_counted_without_adaptation_reward(raw, failure):
    result = evaluate_smiles(
        raw, source_smiles=set(), target="pyridine", method="RL", attempt_index=8
    )
    assert result["attempt_index"] == 8 and result["failure_reason"] == failure
    assert not result["valid"] and not result["tier3_final_passing_exact_novel"]
    assert result["shaped_reward"] == 0.0


def test_benchmark_timing_and_seed_task_inference():
    with pytest.raises(ValueError, match="qualified-product"):
        OnlineTimings(10, 11, 1, 0)
    with pytest.raises(ValueError, match="timing boundary"):
        OnlineTimings(10, 1, 1, -1)
    with pytest.raises(ValueError, match="multiple of five"):
        ReinventProtocol.equal_total(1001)
    assert exact_two_sided_sign_test_pvalue([2, 3, 1, 0]) == 0.25
    assert exact_two_sided_sign_test_pvalue([0, 1e-14]) == 1.0
    frame = pd.DataFrame({"seed": [13, 13, 42, 42], "delta": [1.0, 1.0, 3.0, 3.0]})
    assert hierarchical_bootstrap_mean_ci(
        frame, value_column="delta", n_bootstrap=200
    ) == (1.0, 3.0)
    invalid = frame.assign(delta=[1.0, 3.0, np.nan, np.nan])
    assert np.isnan(hierarchical_bootstrap_mean_ci(invalid, value_column="delta")).all()


def test_residual_recovery_is_in_standardized_units():
    n = len(MOTIF_NAMES)
    base = np.zeros((n, 2), dtype=np.float32)
    scales = np.tile([2, 4], (n, 1)).astype(np.float32)
    teacher = scales.copy()
    teacher[0] = 0
    result = latent_recovery_metrics(
        {"z_base": base, "z_optimized": teacher, "target_idx": np.arange(n)},
        teacher / 2,
        scales,
    )
    assert result["per_target"][MOTIF_NAMES[0]] == {
        "n": 1,
        "mean_endpoint_rmse": 0,
        "mean_correction_cosine": 0,
        "mean_teacher_projection_recovery": 0,
    }
    assert result["mean_endpoint_rmse"] == pytest.approx(0.45)
    assert result["mean_correction_cosine"] == pytest.approx(0.9)
    assert result["mean_teacher_projection_recovery"] == pytest.approx(0.45)


def test_surrogate_qed_loss_only_uses_valid_graphs():
    targets = np.array([0, 1])
    z = np.array([[3.0, 7.0], [4.0, 11.0]], dtype=np.float32)
    means = np.array([[1.0, 3.0], [2.0, 3.0]], dtype=np.float32)
    scales = np.array([[2.0, 4.0], [1.0, 2.0]], dtype=np.float32)
    labels = pd.DataFrame({name: [1.0, 0.0] for name in CLASSIFICATION_HEADS})
    labels["qed"] = [0.2, 0.0]
    labels["valid"] = [1, 0]
    normalized, _, expected, qed, valid = make_ranker_dataset(
        {"z": z, "target_idx": targets}, labels, means, scales
    ).tensors
    torch.testing.assert_close(normalized, torch.tensor([[1.0, 1.0], [2.0, 4.0]]))
    predicted_qed = torch.tensor([0.8, 0.9], requires_grad=True)
    outputs = {
        "classification_logits": torch.zeros_like(expected),
        "qed": predicted_qed,
    }
    no_valid = ranker_loss(
        outputs, expected, qed, torch.zeros_like(valid), torch.ones(expected.shape[-1])
    )
    loss = ranker_loss(outputs, expected, qed, valid, torch.ones(expected.shape[-1]))
    assert loss.item() - no_valid.item() == pytest.approx(0.09)
    loss.backward()
    torch.testing.assert_close(predicted_qed.grad, torch.tensor([0.3, 0.0]))


def test_donor_retrieval_respects_requested_bank_and_normalized_distance():
    mean = torch.tensor([2.0, 3.0])
    scale = torch.tensor([10.0, 1.0])
    banks = [torch.tensor([[2.0, 5.0], [12.0, 3.0]]), torch.tensor([[2.0, 4.0]])]
    normalized = [(bank - mean) / scale for bank in banks]
    starts = mean.repeat(3, 1)
    donors, indices = retrieve_prototypes(
        starts, torch.tensor([0, 1, 0]), banks, normalized, mean, scale, chunk_size=1
    )
    assert indices.tolist() == [1, 0, 1]
    torch.testing.assert_close(
        donors, torch.stack([banks[0][1], banks[1][0], banks[0][1]])
    )
    with pytest.raises(AssertionError):
        retrieve_prototypes(
            starts, torch.tensor([0, 1, 10]), banks, normalized, mean, scale
        )


def test_graph_distillation_ignores_self_bonds():
    teacher_a = torch.tensor([[[-2.0, 2.0], [-2.0, 2.0]]])
    teacher_b = torch.zeros(1, 2, 2, 2)
    student_b = teacher_b.clone()
    student_b[0, 0, 0] = torch.tensor([10.0, -10.0])
    atom, bond = m27_graph_distillation_loss(student_b, teacher_a, teacher_b, teacher_a)
    assert atom.item() == pytest.approx(0, abs=1e-6)
    assert bond.item() == pytest.approx(0, abs=1e-6)
    student_b[0, 0, 1] = torch.tensor([10.0, -10.0])
    assert (
        m27_graph_distillation_loss(student_b, teacher_a, teacher_b, teacher_a)[
            1
        ].item()
        > 0
    )


def test_graphdit_releases_timestep_hook_after_model_failure():
    class Model:
        device, max_node, timesteps = "cpu", 37, 500

        def __init__(self):
            self.model = torch.nn.Identity()
            self.dataset_info = {"num_nodes_dist": self}

        def sample_n(self, attempts, device):
            return torch.tensor([4, 6], device=device)

        def generate(self, *, labels, num_nodes, batch_size):
            assert labels.shape == (2, len(MOTIF_NAMES)) and labels[:, 1].tolist() == [
                1,
                1,
            ]
            assert num_nodes.tolist() == [4, 6] and batch_size == 2
            assert self.model({"t": 0.5})["t"] == 250
            raise RuntimeError("model failed")

    model = Model()
    with pytest.raises(RuntimeError, match="model failed"):
        generate_graphdit(model, 1, 2)
    assert model.model({"t": 0.5})["t"] == 0.5
    with pytest.raises(ValueError, match="node-count inventory"):
        generate_graphdit(model, 1, 1)
    with pytest.raises(ValueError, match="request or attempt"):
        generate_graphdit(model, len(MOTIF_NAMES), 2)


def test_constant_velocity_flow_matches_standardized_mlp_endpoint():
    from amortized_molgen.optimization.residual import (
        DirectConditionalResidualMLP,
        ResidualConditionalFlow,
        ResidualConfig,
        SinusoidalTimeEmbedding,
        endpoint_from_residual,
        integrate_residual,
        predict_residual_standardized,
    )

    with pytest.raises(ValueError, match="even integer"):
        SinusoidalTimeEmbedding(5)
    model = ResidualConditionalFlow(
        dict(hidden_dim=8, depth=1, dropout=0, time_embedding_dim=4)
    )
    direct = DirectConditionalResidualMLP(
        ResidualConfig(hidden_dim=8, residual_blocks=1)
    )
    with torch.no_grad():
        for network, output in ((model, model.network[-1]), (direct, direct.output)):
            for parameter in network.parameters():
                parameter.zero_()
            output.bias.fill_(0.5)
    base = np.full((3, 128), 8, dtype=np.float32)
    pairs = {"z_base": base, "z_optimized": base, "target_idx": np.array([0, 1, 0])}
    means = np.full((10, 128), 4, dtype=np.float32)
    scales = np.repeat(np.arange(2, 12, dtype=np.float32)[:, None], 128, axis=1)
    cpu = torch.device("cpu")
    residual = predict_residual_standardized(
        direct, pairs, means, scales, cpu, batch_size=2
    )
    np.testing.assert_allclose(residual, 0.5)
    expected = endpoint_from_residual(pairs, residual, scales, alpha=0.25)
    for steps in (1, 4):
        actual = integrate_residual(
            model, pairs, means, scales, steps, 0.25, cpu, batch_size=2
        )
        np.testing.assert_allclose(actual, expected)
    np.testing.assert_allclose(expected[:, 0], [8.25, 8.375, 8.25])
    with pytest.raises(ValueError, match="ode_steps must be positive"):
        integrate_residual(model, pairs, means, scales, 0, 0.25, cpu)


def test_teacher_pairs_repeat_from_locked_split_seed_and_preserve_anchor_identity(
    monkeypatch,
):
    from dataclasses import replace

    from amortized_molgen.optimization import teacher

    monkeypatch.setattr(teacher, "CFG", replace(teacher.CFG, gradient_refine=False))
    banks = {
        request: {
            "z_mean": np.full((1, 128), index, dtype=np.float32),
            "graph_indices": np.array([index + 20]),
            "anchor_molecule_id": np.array([str(index + 30)]),
            "anchor_smiles": np.array(["c1ccncc1"]),
        }
        for index, request in enumerate(MOTIF_NAMES)
    }
    means, scales = teacher.normalization_arrays(banks)
    assert means[:, 0].tolist() == list(range(len(MOTIF_NAMES)))
    np.testing.assert_allclose(scales, teacher.CFG.minimum_bank_std)
    ranker = teacher.ConditionalLatentRanker().eval()
    with torch.no_grad():
        for parameter in ranker.parameters():
            parameter.zero_()
    settings = dict(
        split="test",
        banks=banks,
        n_per_target=2,
        models=[ranker],
        means=means,
        stds=scales,
        device=torch.device("cpu"),
    )
    result = teacher.generate_teacher_pairs(**settings)
    np.testing.assert_array_equal(
        result["z_base"], teacher.generate_teacher_pairs(**settings)["z_base"]
    )
    np.testing.assert_array_equal(result["z_optimized"], result["z_base"])
    np.testing.assert_array_equal(
        result["anchor_graph_index"], np.repeat(np.arange(20, 30), 2)
    )
    np.testing.assert_array_equal(result["target_idx"], np.repeat(np.arange(10), 2))
    assert np.count_nonzero(result["correction_rms"]) == 0


@pytest.mark.parametrize(
    ("canonical", "failure"),
    [
        (None, "canonicalization_failed"),
        ("C(", "canonical_parse_failed"),
    ],
)
def test_qualification_keeps_failed_canonicalization_attempts(canonical, failure):
    from types import SimpleNamespace

    decoder = SimpleNamespace(canonical_decoded_smiles=lambda _: canonical)
    result = qualification.score_decoded_molecule(
        get_molecule("c1ccncc1"),
        "ok",
        "pyridine",
        {},
        decoder_module=decoder,
    )
    assert result["decode_reason"] == failure
    assert result["valid"] == result["tier3"] == 0 and result["smiles"] == ""
    assert np.isnan(result["MW"])
