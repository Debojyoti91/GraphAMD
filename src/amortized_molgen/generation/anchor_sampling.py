from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

import json
import numpy as np


DEFAULT_JITTER_SCALES = (0.005, 0.01, 0.025, 0.05, 0.075, 0.10, 0.15)
DEFAULT_INTERPOLATION_LAMBDAS = (0.25, 0.50, 0.75)


@dataclass(frozen=True)
class AnchorSetting:
    label: str
    mode: str
    jitter_scale: Optional[float] = None
    interpolation_lambda: Optional[float] = None

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> "AnchorSetting":
        return cls(
            label=str(value["label"]),
            mode=str(value["mode"]),
            jitter_scale=None
            if value.get("jitter_scale") is None
            else float(value["jitter_scale"]),
            interpolation_lambda=(
                None
                if value.get("interpolation_lambda") is None
                else float(value["interpolation_lambda"])
            ),
        )


def anchor_mode_label(
    mode: str,
    *,
    scale: Optional[float] = None,
    interpolation_lambda: Optional[float] = None,
) -> str:
    if mode == "exact_bank":
        return "exact_bank"
    if mode in {"posterior_std_jitter", "isotropic_jitter", "bank_std_jitter"}:
        if scale is None:
            raise ValueError(f"Missing scale for {mode}.")
        return f"{mode}_s{float(scale):g}".replace(".", "p")
    if mode == "local_interpolate":
        if interpolation_lambda is None:
            raise ValueError("Missing interpolation lambda.")
        return f"local_interpolate_lam{float(interpolation_lambda):g}".replace(".", "p")
    raise ValueError(f"Unknown anchor mode: {mode}")


def iter_anchor_settings(
    *,
    jitter_scales: Sequence[float] = DEFAULT_JITTER_SCALES,
    interpolation_lambdas: Sequence[float] = DEFAULT_INTERPOLATION_LAMBDAS,
) -> List[AnchorSetting]:
    settings: List[AnchorSetting] = [
        AnchorSetting(label="exact_bank", mode="exact_bank")
    ]
    for mode in ("posterior_std_jitter", "isotropic_jitter", "bank_std_jitter"):
        for scale in jitter_scales:
            settings.append(
                AnchorSetting(
                    label=anchor_mode_label(mode, scale=float(scale)),
                    mode=mode,
                    jitter_scale=float(scale),
                )
            )
    for interpolation_lambda in interpolation_lambdas:
        settings.append(
            AnchorSetting(
                label=anchor_mode_label(
                    "local_interpolate",
                    interpolation_lambda=float(interpolation_lambda),
                ),
                mode="local_interpolate",
                interpolation_lambda=float(interpolation_lambda),
            )
        )
    labels = [setting.label for setting in settings]
    if len(labels) != len(set(labels)):
        raise RuntimeError("Duplicate anchor-setting labels.")
    return settings


def _validate_bank(
    bank: Mapping[str, np.ndarray], *, require_logvar: bool
) -> Dict[str, np.ndarray]:
    if "z_mean" not in bank:
        raise KeyError("Anchor bank is missing z_mean.")
    z_mean = np.asarray(bank["z_mean"], dtype=np.float32)
    if z_mean.ndim != 2 or z_mean.shape[0] == 0 or z_mean.shape[1] == 0:
        raise ValueError(f"z_mean must be non-empty rank-2; got {z_mean.shape}.")
    if not np.isfinite(z_mean).all():
        raise ValueError("z_mean contains non-finite values.")
    result = {"z_mean": z_mean}
    if require_logvar:
        if "z_logvar" not in bank:
            raise KeyError("This anchor mode requires z_logvar.")
        z_logvar = np.asarray(bank["z_logvar"], dtype=np.float32)
        if z_logvar.shape != z_mean.shape or not np.isfinite(z_logvar).all():
            raise ValueError("z_logvar is incompatible with z_mean.")
        result["z_logvar"] = z_logvar
    return result


def sample_anchor_latents(
    *,
    setting: AnchorSetting | Mapping[str, Any],
    bank: Mapping[str, np.ndarray],
    count: int,
    rng: np.random.RandomState,
    bank_std_floor: float = 1.0e-4,
) -> np.ndarray:
    if not isinstance(setting, AnchorSetting):
        setting = AnchorSetting.from_mapping(setting)
    if int(count) < 0:
        raise ValueError("count must be non-negative.")
    require_logvar = setting.mode == "posterior_std_jitter"
    validated = _validate_bank(bank, require_logvar=require_logvar)
    z_mean = validated["z_mean"]

    if setting.mode == "exact_bank":
        indices = rng.choice(
            len(z_mean), size=int(count), replace=len(z_mean) < int(count)
        )
        return z_mean[indices].astype(np.float32)

    if setting.mode == "posterior_std_jitter":
        if setting.jitter_scale is None or setting.jitter_scale < 0.0:
            raise ValueError(
                "posterior_std_jitter requires a non-negative jitter_scale."
            )
        indices = rng.choice(
            len(z_mean), size=int(count), replace=len(z_mean) < int(count)
        )
        epsilon = rng.normal(size=(int(count), z_mean.shape[1])).astype(np.float32)
        posterior_std = np.exp(
            0.5 * np.clip(validated["z_logvar"][indices], -10.0, 4.0)
        ).astype(np.float32)
        return (
            z_mean[indices] + setting.jitter_scale * epsilon * posterior_std
        ).astype(np.float32)

    if setting.mode == "isotropic_jitter":
        if setting.jitter_scale is None or setting.jitter_scale < 0.0:
            raise ValueError("isotropic_jitter requires a non-negative jitter_scale.")
        indices = rng.choice(
            len(z_mean), size=int(count), replace=len(z_mean) < int(count)
        )
        epsilon = rng.normal(size=(int(count), z_mean.shape[1])).astype(np.float32)
        return (z_mean[indices] + setting.jitter_scale * epsilon).astype(np.float32)

    if setting.mode == "bank_std_jitter":
        if setting.jitter_scale is None or setting.jitter_scale < 0.0:
            raise ValueError("bank_std_jitter requires a non-negative jitter_scale.")
        indices = rng.choice(
            len(z_mean), size=int(count), replace=len(z_mean) < int(count)
        )
        bank_std = np.maximum(
            z_mean.std(axis=0).astype(np.float32), float(bank_std_floor)
        )
        epsilon = rng.normal(size=(int(count), z_mean.shape[1])).astype(np.float32)
        return (
            z_mean[indices] + setting.jitter_scale * epsilon * bank_std[None, :]
        ).astype(np.float32)

    if setting.mode == "local_interpolate":
        if setting.interpolation_lambda is None:
            raise ValueError("local_interpolate requires interpolation_lambda.")
        lam = float(setting.interpolation_lambda)
        if not 0.0 <= lam <= 1.0:
            raise ValueError("interpolation_lambda must be within [0, 1].")
        indices_a = rng.choice(
            len(z_mean), size=int(count), replace=len(z_mean) < int(count)
        )
        indices_b = rng.choice(
            len(z_mean), size=int(count), replace=len(z_mean) < int(count)
        )
        return (lam * z_mean[indices_a] + (1.0 - lam) * z_mean[indices_b]).astype(
            np.float32
        )

    raise ValueError(f"Unknown anchor mode: {setting.mode}")


def load_selected_anchor_config(path: str | Path) -> Dict[str, Any]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if payload.get("status") != "PASS":
        raise ValueError("Selected anchor configuration is not PASS.")
    if "selected_global_setting" not in payload or "selected_by_target" not in payload:
        raise ValueError("Selected anchor configuration is incomplete.")
    AnchorSetting.from_mapping(payload["selected_global_setting"])
    for value in payload["selected_by_target"].values():
        AnchorSetting.from_mapping(value)
    return payload


def resolve_selected_setting(
    config: Mapping[str, Any],
    *,
    target: Optional[str] = None,
    use_target_specific: bool = False,
) -> AnchorSetting:
    if use_target_specific:
        if not target:
            raise ValueError("target is required for target-specific anchor selection.")
        target_map = config.get("selected_by_target", {})
        if target not in target_map:
            raise KeyError(f"No selected anchor setting for target {target}.")
        return AnchorSetting.from_mapping(target_map[target])
    return AnchorSetting.from_mapping(config["selected_global_setting"])


def sample_selected_anchor(
    *,
    config: Mapping[str, Any],
    bank: Mapping[str, np.ndarray],
    count: int,
    rng: np.random.RandomState,
    target: Optional[str] = None,
    use_target_specific: bool = False,
) -> np.ndarray:
    setting = resolve_selected_setting(
        config, target=target, use_target_specific=use_target_specific
    )
    return sample_anchor_latents(setting=setting, bank=bank, count=count, rng=rng)


def setting_to_dict(setting: AnchorSetting) -> Dict[str, Any]:
    return asdict(setting)
