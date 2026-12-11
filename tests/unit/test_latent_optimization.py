import numpy as np
import torch

from amortized_molgen.models.cvae_model import CVAEConfig, OriginalCVAEOnlyBundle
from amortized_molgen.optimization.residual import (
    compute_target_normalization,
    endpoint_from_residual,
    integrate_residual,
    shuffled_training_residuals,
    standardized_arrays,
)
from amortized_molgen.optimization.teacher import (
    ConditionalLatentRanker,
    optimize_latents,
    utility,
)
from amortized_molgen.optimization.transport import (
    M27AdaptedDecoder,
    M27TransportNetwork,
    M28RewardTransport,
    diagonal_transport,
    retrieve_prototypes,
)


def test_teacher_utility_penalizes_uncertainty_and_displacement():
    prediction = {
        "prob_mean": torch.full((3, 6), 0.5),
        "prob_std": torch.tensor([[0.0] * 6, [0.2] * 6, [0.0] * 6]),
        "qed_mean": torch.full((3,), 0.4),
        "qed_std": torch.zeros(3),
    }
    scores = utility(prediction, torch.tensor([0.0, 0.0, 0.1]))
    torch.testing.assert_close(scores[0] - scores[1], torch.tensor(0.15 * 0.2))
    torch.testing.assert_close(scores[0] - scores[2], torch.tensor(0.25 * 0.1))


def test_teacher_proposals_are_bounded_monotone_and_seeded():
    torch.manual_seed(53)
    models = [ConditionalLatentRanker().eval()]
    baseline = np.zeros((3, 128), dtype=np.float32)
    means = np.zeros((10, 128), np.float32)
    scales = np.ones_like(means)
    args = baseline, 0, scales[0], models, means, scales, 42, torch.device("cpu")
    first, record = optimize_latents(*args)
    second, _ = optimize_latents(*args)
    np.testing.assert_array_equal(first, second)
    np.testing.assert_allclose(record["correction_rms"], np.sqrt((first**2).mean(1)))
    assert np.all(record["correction_rms"] <= 0.100001)
    assert np.all(
        record["ranker_utility_optimized"] >= record["ranker_utility_base"] - 1e-7
    )


def test_target_residual_supervision_and_control_distributions():
    targets = np.repeat(np.arange(10), 3)
    starts = np.broadcast_to(np.arange(30, dtype=np.float32)[:, None], (30, 128)).copy()
    ends = starts + np.arange(30, dtype=np.float32)[:, None] / 10
    pairs = {"z_base": starts, "z_optimized": ends, "target_idx": targets}
    means, scales, mean_residual = compute_target_normalization(pairs, 1e-4)
    normalized, residuals, _ = standardized_arrays(pairs, means, scales)
    np.testing.assert_allclose(normalized * scales[targets] + means[targets], starts)
    np.testing.assert_allclose(
        endpoint_from_residual(pairs, residuals, scales, 1.0), ends
    )
    for target in range(10):
        np.testing.assert_allclose(
            mean_residual[target], residuals[targets == target].mean(0)
        )
    shuffle = shuffled_training_residuals(residuals, targets, np.random.default_rng(52))
    assert not np.array_equal(shuffle, residuals)
    for target in range(10):
        np.testing.assert_array_equal(
            np.sort(shuffle[targets == target], axis=0),
            np.sort(residuals[targets == target], axis=0),
        )


def test_flow_integrates_at_step_midpoints():
    class TrackingField(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.times = []

        def forward(self, x, t, z, target):
            self.times.append(t[0].item())
            return torch.ones_like(x) * t[:, None]

    model = TrackingField()
    starts = np.zeros((3, 128), np.float32)
    pairs = {"z_base": starts, "target_idx": np.array([0, 1, 9])}
    means = np.zeros((10, 128), np.float32)
    scales = np.full_like(means, 4.0)
    endpoints = integrate_residual(
        model, pairs, means, scales, 4, 0.5, torch.device("cpu")
    )
    assert model.times == [0.125, 0.375, 0.625, 0.875]
    np.testing.assert_allclose(endpoints, np.ones_like(starts))


def test_diagonal_transport_keeps_same_condition_and_standardized_location():
    starts = torch.tensor([[1.0, 2.0], [2.0, 3.0]])
    means = torch.tensor([[0.0, 0.0], [1.0, 1.0]])
    scales = torch.tensor([[1.0, 1.0], [3.0, 4.0]])
    out = diagonal_transport(
        starts, torch.tensor([0, 1]), torch.tensor([1, 1]), means, scales
    )
    torch.testing.assert_close(out, torch.tensor([[4.0, 9.0], [2.0, 3.0]]))


def test_film_and_prototype_initialization():
    mean, scale = torch.zeros(128), torch.ones(128)
    z = torch.zeros(2, 128)
    target = torch.tensor([2, 9])
    donor_bank = torch.stack((torch.ones(128), torch.zeros(128)))
    donors, indices = retrieve_prototypes(
        z, target, [donor_bank] * 10, [donor_bank] * 10, mean, scale
    )
    assert indices.tolist() == [1, 1]
    transport = M27TransportNetwork(mean, scale, prototype_assisted=True).eval()
    torch.testing.assert_close(transport(z, target, donor_z=donors), z)
    reward = M28RewardTransport(mean, scale)
    mu, sigma, correction = reward(z, z, target)
    torch.testing.assert_close(mu, z)
    torch.testing.assert_close(correction, z)
    assert torch.all(sigma > 0)
    model = OriginalCVAEOnlyBundle(CVAEConfig(decoder_hidden=16)).eval()
    decoder = M27AdaptedDecoder(model.decoder).eval()
    c = torch.nn.functional.one_hot(target, 10).float()
    with torch.inference_mode():
        for original, adapted in zip(model.decoder(z, c), decoder(z, c)):
            torch.testing.assert_close(original, adapted, rtol=0, atol=0)
