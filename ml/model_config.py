from __future__ import annotations

from dataclasses import dataclass


CURRENT_FEATURES = (
    "enc_qp",
    "L",
    "E",
    "avgU",
    "energyU",
    "avgV",
    "energyV",
    "entropy",
    "entropyU",
    "entropyV",
    "edgeDensity",
)

REF0_FEATURES = (
    "ref0_L",
    "ref0_E",
    "ref0_avgU",
    "ref0_energyU",
    "ref0_avgV",
    "ref0_energyV",
    "ref0_entropy",
    "ref0_entropyU",
    "ref0_entropyV",
    "ref0_edgeDensity",
    "delta_L_ref0",
    "delta_E_ref0",
    "delta_entropy_ref0",
    "delta_edgeDensity_ref0",
    "h_ref0",
)

REF1_FEATURES = (
    "ref1_L",
    "ref1_E",
    "ref1_avgU",
    "ref1_energyU",
    "ref1_avgV",
    "ref1_energyV",
    "ref1_entropy",
    "ref1_entropyU",
    "ref1_entropyV",
    "ref1_edgeDensity",
    "delta_L_ref1",
    "delta_E_ref1",
    "delta_entropy_ref1",
    "delta_edgeDensity_ref1",
    "h_ref1",
    "h_ref01",
)

B_SHARED_FEATURES = CURRENT_FEATURES + REF0_FEATURES + REF1_FEATURES + (
    "dist_ref0",
    "dist_ref1",
    "mini_gop_offset",
)

P_FEATURES = CURRENT_FEATURES + REF0_FEATURES


@dataclass(frozen=True)
class ModelSpec:
    name: str
    frame_type: str
    temporal_layer: int | None
    feature_columns: tuple[str, ...]

    def select_rows(self, dataframe):
        mask = dataframe["frame_type"].astype(str).str.upper() == self.frame_type
        if self.temporal_layer is not None:
            mask &= dataframe["temporal_layer"] == self.temporal_layer
        return dataframe.loc[mask].copy()


MODEL_SPECS = (
    ModelSpec("I", "I", None, CURRENT_FEATURES),
    ModelSpec("P", "P", None, P_FEATURES),
    ModelSpec("B_TL1", "B", 1, B_SHARED_FEATURES),
    ModelSpec("B_TL2", "B", 2, B_SHARED_FEATURES),
    ModelSpec("B_TL3", "B", 3, B_SHARED_FEATURES),
    ModelSpec("B_TL4", "B", 4, B_SHARED_FEATURES),
)


def get_model_specs(names: list[str] | None = None) -> tuple[ModelSpec, ...]:
    if not names:
        return MODEL_SPECS

    normalized = {name.strip().upper() for name in names if name.strip()}
    matched = tuple(spec for spec in MODEL_SPECS if spec.name.upper() in normalized)
    missing = sorted(normalized - {spec.name.upper() for spec in matched})
    if missing:
        raise ValueError(f"未知模型名: {', '.join(missing)}")
    return matched
