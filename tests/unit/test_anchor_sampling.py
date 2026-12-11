from __future__ import annotations

import json
import numpy as np

from amortized_molgen.generation.anchor_sampling import (
    AnchorSetting,
    anchor_mode_label,
    iter_anchor_settings,
    load_selected_anchor_config,
    resolve_selected_setting,
    sample_anchor_latents,
    sample_selected_anchor,
)


def make_bank():
    return {
        "z_mean": np.arange(60, dtype=np.float32).reshape(10, 6) / 10.0,
        "z_logvar": np.zeros((10, 6), dtype=np.float32),
    }


def test_original_step6_grid_is_25_settings():
    settings = iter_anchor_settings()
    assert len(settings) == 25
    assert len({setting.label for setting in settings}) == 25
    assert settings[0].label == "exact_bank"


def test_labels():
    assert anchor_mode_label("bank_std_jitter", scale=0.15) == "bank_std_jitter_s0p15"
    assert (
        anchor_mode_label("local_interpolate", interpolation_lambda=0.75)
        == "local_interpolate_lam0p75"
    )


def test_exact_bank_samples_existing_rows():
    bank = make_bank()
    values = sample_anchor_latents(
        setting=AnchorSetting("exact_bank", "exact_bank"),
        bank=bank,
        count=30,
        rng=np.random.RandomState(1),
    )
    rows = {tuple(row) for row in bank["z_mean"]}
    assert all(tuple(row) in rows for row in values)


def test_isotropic_formula():
    bank = make_bank()
    setting = AnchorSetting(
        "isotropic_jitter_s0p1", "isotropic_jitter", jitter_scale=0.1
    )
    rng1 = np.random.RandomState(8)
    actual = sample_anchor_latents(setting=setting, bank=bank, count=4, rng=rng1)
    rng2 = np.random.RandomState(8)
    indices = rng2.choice(10, size=4, replace=False)
    epsilon = rng2.normal(size=(4, 6)).astype(np.float32)
    expected = bank["z_mean"][indices] + 0.1 * epsilon
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-7)


def test_bank_std_formula():
    bank = make_bank()
    setting = AnchorSetting(
        "bank_std_jitter_s0p15", "bank_std_jitter", jitter_scale=0.15
    )
    rng1 = np.random.RandomState(11)
    actual = sample_anchor_latents(setting=setting, bank=bank, count=5, rng=rng1)
    rng2 = np.random.RandomState(11)
    indices = rng2.choice(10, size=5, replace=False)
    epsilon = rng2.normal(size=(5, 6)).astype(np.float32)
    std = np.maximum(bank["z_mean"].std(axis=0), 1e-4)
    expected = bank["z_mean"][indices] + 0.15 * epsilon * std[None, :]
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-7)


def test_posterior_std_formula():
    bank = make_bank()
    setting = AnchorSetting(
        "posterior_std_jitter_s0p05", "posterior_std_jitter", jitter_scale=0.05
    )
    rng1 = np.random.RandomState(5)
    actual = sample_anchor_latents(setting=setting, bank=bank, count=5, rng=rng1)
    rng2 = np.random.RandomState(5)
    indices = rng2.choice(10, size=5, replace=False)
    epsilon = rng2.normal(size=(5, 6)).astype(np.float32)
    expected = bank["z_mean"][indices] + 0.05 * epsilon
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-7)


def test_interpolation_stays_between_selected_rows():
    bank = make_bank()
    setting = AnchorSetting(
        "local_interpolate_lam0p25", "local_interpolate", interpolation_lambda=0.25
    )
    values = sample_anchor_latents(
        setting=setting, bank=bank, count=7, rng=np.random.RandomState(2)
    )
    assert values.shape == (7, 6)
    assert values.min() >= bank["z_mean"].min()
    assert values.max() <= bank["z_mean"].max()


def test_selected_config_roundtrip(tmp_path):
    payload = {
        "status": "PASS",
        "selected_global_setting": {
            "label": "bank_std_jitter_s0p15",
            "mode": "bank_std_jitter",
            "jitter_scale": 0.15,
            "interpolation_lambda": None,
        },
        "selected_by_target": {
            "aromatic_n": {
                "label": "isotropic_jitter_s0p025",
                "mode": "isotropic_jitter",
                "jitter_scale": 0.025,
                "interpolation_lambda": None,
            }
        },
    }
    path = tmp_path / "selected.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    loaded = load_selected_anchor_config(path)
    assert resolve_selected_setting(loaded).label == "bank_std_jitter_s0p15"
    assert (
        resolve_selected_setting(
            loaded, target="aromatic_n", use_target_specific=True
        ).label
        == "isotropic_jitter_s0p025"
    )
    values = sample_selected_anchor(
        config=loaded, bank=make_bank(), count=3, rng=np.random.RandomState(1)
    )
    assert values.shape == (3, 6)
