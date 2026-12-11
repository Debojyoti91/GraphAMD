import torch

from amortized_molgen.models.cvae_model import (
    CVAEConfig,
    OriginalCVAEOnlyBundle,
    architecture_sha256,
    compute_cvae_losses,
    kl_weight_for_epoch,
    parameter_count,
)

# The text digest includes torch module repr formatting. The archive records
# both the historical digest and the strict compatibility rerun under torch 2.14.
EXPECTED_ARCH = {
    "8931d4cf7bd4fb8ed2727e22e9760e52c5353056caa179f9004f3a8c89bffd2d",
    "b412092ee9cc42b7f7c36a39608895afa6765f0564a1b69dc6b637ddb8acb3e8",
}
EXPECTED_PARAMS = 8_865_769


def synthetic_batch(batch_size=4):
    cfg = CVAEConfig()
    atom_ids = torch.randint(0, cfg.atom_dim, (batch_size, cfg.max_atoms))
    features = torch.nn.functional.one_hot(atom_ids, cfg.atom_dim).float()
    bond_ids = torch.randint(
        0, cfg.bond_dim, (batch_size, cfg.max_atoms, cfg.max_atoms)
    )
    bond_ids = torch.triu(bond_ids, diagonal=1)
    bond_ids = bond_ids + bond_ids.transpose(1, 2)
    adjacency = torch.nn.functional.one_hot(bond_ids, cfg.bond_dim).float()
    condition_ids = torch.arange(batch_size) % cfg.condition_dim
    condition = torch.nn.functional.one_hot(condition_ids, cfg.condition_dim).float()
    motif = torch.randint(0, 2, (batch_size, cfg.condition_dim)).float()
    qed = torch.linspace(0.2, 0.8, batch_size)
    return adjacency, features, condition, motif, qed


def test_architecture_identity():
    cfg = CVAEConfig()
    model = OriginalCVAEOnlyBundle(cfg)
    assert architecture_sha256(model, cfg) in EXPECTED_ARCH
    assert parameter_count(model) == EXPECTED_PARAMS


def test_forward_shapes_and_symmetry():
    cfg = CVAEConfig()
    model = OriginalCVAEOnlyBundle(cfg).eval()
    adjacency, features, condition, _, _ = synthetic_batch()
    with torch.no_grad():
        out = model(adjacency, features, condition, sample=False)
    assert out["mean"].shape == (4, cfg.latent_dim)
    assert out["adjacency_logits"].shape == (
        4,
        cfg.max_atoms,
        cfg.max_atoms,
        cfg.bond_dim,
    )
    assert out["feature_logits"].shape == (4, cfg.max_atoms, cfg.atom_dim)
    assert torch.equal(out["adjacency_logits"], out["adjacency_logits"].transpose(1, 2))


def test_reconstruction_only_row_weighting():
    torch.manual_seed(7)
    cfg = CVAEConfig()
    model = OriginalCVAEOnlyBundle(cfg).eval()
    adjacency, features, condition, motif, qed = synthetic_batch()
    unit = torch.ones(4)
    varied = torch.tensor([0.25, 0.75, 1.5, 3.0])
    with torch.no_grad():
        a = compute_cvae_losses(
            model,
            adjacency,
            features,
            condition,
            motif,
            qed,
            unit,
            kl_weight=0.015,
            sample=False,
        )
        b = compute_cvae_losses(
            model,
            adjacency,
            features,
            condition,
            motif,
            qed,
            varied,
            kl_weight=0.015,
            sample=False,
        )
    assert not torch.equal(a["reconstruction_loss"], b["reconstruction_loss"])
    assert torch.equal(a["kl_loss"], b["kl_loss"])
    assert torch.equal(a["motif_loss"], b["motif_loss"])
    assert torch.equal(a["qed_loss"], b["qed_loss"])


def test_kl_schedule():
    cfg = CVAEConfig()
    assert kl_weight_for_epoch(cfg, 0) == 0.0005
    assert kl_weight_for_epoch(cfg, 29) == 0.015
    assert kl_weight_for_epoch(cfg, 99) == 0.015
