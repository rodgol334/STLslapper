"""Load a trained Model 1 and make predictions, with the refusal rules.

Blueprint section 8, "Uncertainty and when to refuse". A prediction is
withheld, with the reason, when:

  * the process is not FDM, or the material family was not in training;
  * any feature lies outside the training range by more than 10% of that range;
  * the input is far from the training data (Mahalanobis distance) or the 5
    networks disagree more than the threshold set on validation data;
  * loads or supports are missing (no F_fea to correct);
  * the load is cyclic, impact or vibration (we only tested static loads);
  * the operating temperature is outside 15 to 30 C (our test conditions);
  * the part's failure could hurt someone: "consult an engineer", always.

A model trained on synthetic data (``data_kind == "synthetic"``) only tests
the code path. Its numbers are withheld unless the server is started with
MODEL1_ALLOW_SYNTHETIC=1, and then they are labeled as a demo.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .features import FEATURES, FeatureError, Normalizer, RawFeatures, raw_vector

Z90 = 1.6448536269514722          # two-sided 90% interval
TEMP_RANGE_C = (15.0, 30.0)
UNSUPPORTED_NATURES = {"cyclic", "impact", "vibration"}

APP_DIR = Path(__file__).resolve().parents[2]          # server/app
CANDIDATE_ROOTS = [
    Path(os.environ["MODEL1_DIR"]) if os.environ.get("MODEL1_DIR") else None,
    APP_DIR.parent.parent / "models" / "fdm_knockdown",  # repo checkout
    APP_DIR.parent / "models" / "fdm_knockdown",         # Docker: /server/models
]


FRIENDLY = {
    "layer_height_mm": "layer height", "walls": "wall count", "infill_pct": "infill percentage",
    "nozzle_temp_c": "nozzle temperature", "print_speed_mm_s": "print speed",
    "sin_angle": "load angle to the layers", "cos_angle": "load angle to the layers",
    "infill_grid": "infill pattern", "infill_gyroid": "infill pattern", "infill_rectilinear": "infill pattern",
    "log_min_section_mm2": "cross-section size", "log_wall_mm": "wall thickness",
    "log_stress_conc": "stress concentration", "dried": "filament drying", "days_since_print": "print age",
}


def friendly(names: list[str]) -> list[str]:
    out = []
    for n in names:
        f = FRIENDLY.get(n, n)
        if f not in out:
            out.append(f)
    return out


FROZEN_NOTES = {
    "log_min_section_mm2": "Our tests used one cross-section size. FEA accounts for the part's size; "
                           "the correction is the one measured on our test pieces.",
    "log_wall_mm": "Our tests used one wall thickness at the weak spot; the correction assumes "
                   "thickness does not change it.",
    "log_stress_conc": "This part's stress concentration differs from our test pieces. FEA accounts "
                       "for it; the correction assumes printing affects it the same way.",
    "nozzle_temp_c": "Nozzle temperature was not varied (or not recorded) in our tests, so it is ignored.",
    "nozzle_temp_missing": "Nozzle temperature was not varied (or not recorded) in our tests, so it is ignored.",
    "print_speed_mm_s": "Print speed was not varied (or not recorded) in our tests, so it is ignored.",
    "days_since_print": "Time since printing was not varied in our tests, so it is ignored.",
    "dried": "Filament drying was not varied in our tests, so it is ignored.",
}


class ModelNotFound(RuntimeError):
    pass


@dataclass
class Context:
    """What the user told us about how the part is used."""

    process_id: str | None = "fdm"
    load_nature: str = "static"
    max_temperature_c: float | None = None     # None: room temperature assumed
    has_loads: bool = True
    has_supports: bool = True
    people_at_risk: bool = False


@dataclass
class Prediction:
    status: str                                 # "ok", "demo" (synthetic model) or "refused"
    reasons: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    f_fea_n: float | None = None                # datasheet-only FEA failure load
    f_pred_n: float | None = None               # corrected failure load
    low_n: float | None = None                  # 90% interval
    high_n: float | None = None
    y_mean: float | None = None                 # ln(F / F_fea)
    sd_epistemic: float | None = None
    sd_aleatoric: float | None = None
    sd_total: float | None = None               # after the calibration scale
    knockdown: float | None = None              # exp(y_mean)
    mahalanobis: float | None = None
    model_version: str | None = None
    data_kind: str | None = None
    n_train: int | None = None
    features: dict | None = None

    def to_json(self) -> dict:
        return {k: v for k, v in self.__dict__.items()}


def find_model_dir(version: str | None = None) -> Path:
    """The newest model folder (or ``version``) under the first root that has one.
    Versions sort by their number: v0-synthetic < v1 < v2 ..."""
    for root in CANDIDATE_ROOTS:
        if root is None or not root.is_dir():
            continue
        if version:
            p = root / version
            if (p / "stats.json").exists():
                return p
            continue
        dirs = [d for d in root.iterdir() if (d / "stats.json").exists()]
        if dirs:
            def key(d: Path):
                num = "".join(ch for ch in d.name.split("-")[0] if ch.isdigit())
                return (int(num) if num else -1, "synthetic" not in d.name, d.name)
            return max(dirs, key=key)
    raise ModelNotFound("No trained Model 1 found (models/fdm_knockdown/v*/stats.json).")


class Model1:
    """A trained ensemble plus everything saved with it."""

    def __init__(self, model_dir: str | Path):
        import torch

        from .network import KnockdownNet

        self.dir = Path(model_dir)
        with open(self.dir / "stats.json") as f:
            self.stats = json.load(f)
        self.norm = Normalizer.from_json(self.stats["normalizer"])
        state = torch.load(self.dir / "model.pt", map_location="cpu", weights_only=True)
        self.nets = []
        for sd in state["members"]:
            net = KnockdownNet()
            net.load_state_dict(sd)
            net.eval()
            self.nets.append(net)
        self.version = self.stats["model_version"]
        self.data_kind = self.stats["data_kind"]
        self.calibration_scale = float(self.stats.get("calibration_scale", 1.0))
        self.spread_threshold = float(self.stats["refusal"]["max_epistemic_sd"])
        self.maha_threshold = float(self.stats["refusal"]["max_mahalanobis"])
        self.material_families = set(self.stats.get("material_families", []))
        prec = self.stats["refusal"].get("precision")
        self.precision = np.array(prec) if prec is not None else None
        self.center = np.array(self.stats["refusal"]["center"])

    # ------------------------------------------------------------------
    def mahalanobis(self, z: np.ndarray) -> float:
        if self.precision is None:
            return 0.0
        d = z - self.center
        return float(math.sqrt(max(d @ self.precision @ d, 0.0)))

    def predict(self, raw: RawFeatures, f_fea_n: float | None, ctx: Context | None = None,
                allow_synthetic: bool | None = None) -> Prediction:
        import torch

        from .network import ensemble_predict

        ctx = ctx or Context()
        if allow_synthetic is None:
            allow_synthetic = os.environ.get("MODEL1_ALLOW_SYNTHETIC") == "1"
        p = Prediction(status="ok", f_fea_n=f_fea_n, model_version=self.version,
                       data_kind=self.data_kind, n_train=self.stats.get("n_train"),
                       features=raw.to_dict())
        reasons = p.reasons

        # ---- rules that need no numbers
        if (ctx.process_id or "fdm") != "fdm":
            reasons.append("Model 1 is trained only on FDM prints; other processes use datasheet values.")
        fam = (raw.material_family or "").lower()
        if fam not in self.material_families:
            reasons.append(f"No tests of {(raw.material_family or 'this material').upper()} in the training data "
                           f"(trained on {', '.join(sorted(self.material_families)).upper()}).")
        if not ctx.has_loads or not ctx.has_supports or not f_fea_n:
            reasons.append("Loads and supports are needed: Model 1 corrects the FEA failure load.")
        if ctx.load_nature in UNSUPPORTED_NATURES:
            reasons.append(f"The load is {ctx.load_nature}. We only tested steady (static) loads, "
                           "so there is not enough data to predict this.")
        elif ctx.load_nature == "unknown":
            p.notes.append("Load type unknown: treated as a steady load.")
        t = ctx.max_temperature_c
        if t is None:
            p.notes.append("Operating temperature not given: room temperature (23 C) assumed.")
        elif not (TEMP_RANGE_C[0] <= t <= TEMP_RANGE_C[1]):
            reasons.append(f"Operating temperature {t:g} C is outside our test conditions "
                           f"({TEMP_RANGE_C[0]:g} to {TEMP_RANGE_C[1]:g} C).")

        try:
            xr = raw_vector(raw, self.norm.fill)
        except FeatureError as exc:
            reasons.append(str(exc))
            xr = None
        if xr is not None:
            out = self.norm.out_of_range(xr)
            if out:
                reasons.append("Outside the range of our tests: " + ", ".join(friendly(out)) + ".")
            frozen_refuse, frozen_note = self.norm.frozen_differences(xr)
            frozen_refuse = [n for n in frozen_refuse if not n.startswith("material_")]  # covered above
            if frozen_refuse:
                reasons.append("Our tests only used one value of " + ", ".join(friendly(frozen_refuse))
                               + ", and this part differs.")
            for name in frozen_note:
                p.notes.append(FROZEN_NOTES.get(name, f"{name} was not varied in our tests; "
                                                      "the correction assumes it does not matter."))
            z = self.norm.transform(xr)
            mean, epi, ale = ensemble_predict(self.nets, torch.tensor(z[None], dtype=torch.float32))
            y, se, sa = float(mean[0]), float(epi[0]), float(ale[0])
            st = math.sqrt(se ** 2 + sa ** 2) * self.calibration_scale
            p.y_mean, p.sd_epistemic, p.sd_aleatoric, p.sd_total = y, se, sa, st
            p.knockdown = math.exp(y)
            p.mahalanobis = self.mahalanobis(z)
            if se > self.spread_threshold:
                reasons.append(f"The 5 networks disagree too much (spread {se:.2f}, "
                               f"limit {self.spread_threshold:.2f}): not enough similar tests.")
            if p.mahalanobis > self.maha_threshold:
                reasons.append(f"This part is unlike anything we tested (distance {p.mahalanobis:.1f}, "
                               f"limit {self.maha_threshold:.1f}).")
            if f_fea_n:
                p.f_pred_n = f_fea_n * math.exp(y)
                p.low_n = f_fea_n * math.exp(y - Z90 * st)
                p.high_n = f_fea_n * math.exp(y + Z90 * st)

        if ctx.people_at_risk:
            reasons.append("If this part breaking could hurt someone, consult an engineer. "
                           "No estimate from this tool should be relied on for that.")

        if reasons:
            p.status = "refused"
        elif self.data_kind == "synthetic":
            if allow_synthetic:
                p.status = "demo"
                p.notes.append("DEMO: this model was trained on synthetic data to test the code. "
                               "Its numbers are not evidence about real parts.")
            else:
                p.status = "refused"
                reasons.append("Model 1 has not been trained on our measurements yet "
                               "(only on synthetic data to test the code).")
        if p.status == "refused":   # never leak a number we refused to show
            p.f_pred_n = p.low_n = p.high_n = p.y_mean = p.knockdown = None
        return p


_cache: dict[str, Model1] = {}


def load_model(version: str | None = None) -> Model1:
    d = find_model_dir(version)
    key = str(d)
    if key not in _cache:
        _cache[key] = Model1(d)
    return _cache[key]


def file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()
