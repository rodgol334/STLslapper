"""Model 1 inputs: the 18 numbers per example (blueprint section 8).

One function, ``raw_vector``, turns a ``RawFeatures`` record into the 18
numbers before standardization, and ``Normalizer`` standardizes them with
statistics from the training split only. Training (training/) and the server
both use this file, so a prediction always sees features computed exactly the
way the training data was.

    #   name                    encoding
    0   layer_height_mm         standardized
    1   walls                   standardized
    2   infill_pct              standardized
    3   nozzle_temp_c           standardized (missing -> training median, flag in 17)
    4   print_speed_mm_s        standardized (missing -> training median)
    5   sin_angle               sin of the angle between the hotspot's principal
    6   cos_angle               stress direction and the layer plane
    7   infill_grid             one-hot
    8   infill_gyroid           one-hot
    9   infill_rectilinear      one-hot
    10  material_pla            one-hot
    11  material_petg           one-hot
    12  log_min_section_mm2     log, then standardized
    13  log_wall_mm             log, then standardized
    14  log_stress_conc         log, then standardized (FEA peak / nominal)
    15  dried                   0/1
    16  days_since_print        standardized (missing -> training median)
    17  nozzle_temp_missing     0/1
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np

FEATURES = [
    "layer_height_mm", "walls", "infill_pct", "nozzle_temp_c", "print_speed_mm_s",
    "sin_angle", "cos_angle",
    "infill_grid", "infill_gyroid", "infill_rectilinear",
    "material_pla", "material_petg",
    "log_min_section_mm2", "log_wall_mm", "log_stress_conc",
    "dried", "days_since_print", "nozzle_temp_missing",
]
N_FEATURES = len(FEATURES)
STANDARDIZED = [0, 1, 2, 3, 4, 12, 13, 14, 16]
INFILL_PATTERNS = ["grid", "gyroid", "rectilinear"]
MATERIAL_FAMILIES = ["pla", "petg"]
# Slicer names that are the same pattern for our purpose.
INFILL_ALIASES = {"lines": "rectilinear", "zig-zag": "rectilinear", "zigzag": "rectilinear",
                  "aligned rectilinear": "rectilinear", "cross hatch": "grid", "cubic": "grid"}

# Used only when a value is missing AND the training data had no value either.
FALLBACK = {"nozzle_temp_c": 220.0, "print_speed_mm_s": 200.0, "days_since_print": 3.0}


class FeatureError(ValueError):
    """The inputs cannot be encoded (for example an unknown infill pattern)."""


@dataclass
class RawFeatures:
    """Everything Model 1 needs about one printed part, in plain units."""

    layer_height_mm: float
    walls: float
    infill_pct: float
    infill_pattern: str
    material_family: str
    angle_to_layers_deg: float        # 0 = stress runs along the layers, 90 = pulls them apart
    min_section_mm2: float            # cross-section through the hotspot
    wall_mm: float                    # wall thickness at the hotspot
    stress_concentration: float       # FEA peak / nominal, >= 1
    nozzle_temp_c: float | None = None
    print_speed_mm_s: float | None = None
    dried: bool = False
    days_since_print: float | None = None

    def to_dict(self) -> dict:
        return asdict(self)


def normalize_pattern(p: str) -> str:
    p = (p or "").strip().lower()
    return INFILL_ALIASES.get(p, p)


def raw_vector(f: RawFeatures, fill: dict[str, float]) -> np.ndarray:
    """The 18 numbers before standardization. ``fill`` gives the value used for
    a missing nozzle temperature, print speed or print age (training medians)."""
    pattern = normalize_pattern(f.infill_pattern)
    if pattern not in INFILL_PATTERNS:
        raise FeatureError(f"infill pattern '{f.infill_pattern}' is not one Model 1 knows "
                           f"({', '.join(INFILL_PATTERNS)})")
    fam = (f.material_family or "").strip().lower()
    if fam not in MATERIAL_FAMILIES:
        raise FeatureError(f"material family '{f.material_family}' is not one Model 1 knows")
    for name in ("min_section_mm2", "wall_mm", "stress_concentration", "layer_height_mm"):
        if not getattr(f, name) or getattr(f, name) <= 0:
            raise FeatureError(f"{name} must be positive")
    a = math.radians(float(f.angle_to_layers_deg))
    temp_missing = f.nozzle_temp_c is None
    v = np.zeros(N_FEATURES)
    v[0] = f.layer_height_mm
    v[1] = f.walls
    v[2] = f.infill_pct
    v[3] = fill["nozzle_temp_c"] if temp_missing else f.nozzle_temp_c
    v[4] = fill["print_speed_mm_s"] if f.print_speed_mm_s is None else f.print_speed_mm_s
    v[5], v[6] = math.sin(a), math.cos(a)
    v[7 + INFILL_PATTERNS.index(pattern)] = 1.0
    v[10 + MATERIAL_FAMILIES.index(fam)] = 1.0
    v[12] = math.log(f.min_section_mm2)
    v[13] = math.log(f.wall_mm)
    v[14] = math.log(max(f.stress_concentration, 1e-6))
    v[15] = 1.0 if f.dried else 0.0
    v[16] = fill["days_since_print"] if f.days_since_print is None else f.days_since_print
    v[17] = 1.0 if temp_missing else 0.0
    return v


def fill_values(records: list[RawFeatures]) -> dict[str, float]:
    """Training medians for the values that may be missing."""
    out = {}
    for name in FALLBACK:
        vals = [getattr(r, name) for r in records if getattr(r, name) is not None]
        out[name] = float(np.median(vals)) if vals else FALLBACK[name]
    return out


# Features that may differ from the training value with only a note when they
# never varied in training ("frozen"): FEA already accounts for geometry, and
# these were simply not varied in our tests. Any other frozen feature that
# differs (a process setting, pattern or material) means a refusal.
NOTE_ONLY_WHEN_FROZEN = {3, 4, 12, 13, 14, 15, 16, 17}
FROZEN_CV = 0.05   # relative spread below this = only measurement scatter, not a varied factor


@dataclass
class Normalizer:
    """Standardization statistics from the training split, saved with the model.

    A feature that did not vary in training ("frozen") is fed to the networks
    as the training mean (0 after standardizing) in training and prediction
    alike, so the networks cannot respond to a value they never saw vary.
    """

    mean: np.ndarray
    std: np.ndarray
    lo: np.ndarray          # training range of the raw vector, for the refusal rule
    hi: np.ndarray
    fill: dict[str, float]
    frozen: np.ndarray      # bool per feature

    @classmethod
    def fit(cls, raw: np.ndarray, fill: dict[str, float]) -> "Normalizer":
        mean = np.zeros(N_FEATURES)
        std = np.ones(N_FEATURES)
        mu, s = raw.mean(0), raw.std(0)
        frozen = (s < 1e-9) | ((np.abs(mu) > 1e-9) & (s / np.maximum(np.abs(mu), 1e-12) < FROZEN_CV))
        frozen[[5, 6, 7, 8, 9, 10, 11, 15, 17]] = s[[5, 6, 7, 8, 9, 10, 11, 15, 17]] < 1e-9  # 0/1 and angles
        mean[STANDARDIZED] = mu[STANDARDIZED]
        std[STANDARDIZED] = np.where(s[STANDARDIZED] > 1e-9, s[STANDARDIZED], 1.0)
        return cls(mean=mean, std=std, lo=raw.min(0), hi=raw.max(0), fill=dict(fill), frozen=frozen)

    @property
    def train_mean_raw(self) -> np.ndarray:
        return (self.lo + self.hi) / 2

    def transform(self, raw: np.ndarray) -> np.ndarray:
        z = (raw - self.mean) / self.std
        # frozen: the value every training example had (binary features keep their 0/1)
        ref = (self.train_mean_raw - self.mean) / self.std
        z = np.array(z, dtype=float)
        z[..., self.frozen] = ref[self.frozen]
        return z

    def out_of_range(self, raw_row: np.ndarray, margin: float = 0.10) -> list[str]:
        """Varied features outside the training range by more than ``margin`` of that range."""
        span = self.hi - self.lo
        tol = margin * span + 1e-9
        bad = ((raw_row < self.lo - tol) | (raw_row > self.hi + tol)) & ~self.frozen
        return [FEATURES[i] for i in np.flatnonzero(bad)]

    def frozen_differences(self, raw_row: np.ndarray, rel: float = 0.10) -> tuple[list[str], list[str]]:
        """Frozen features whose value differs from training: (refuse, note) name lists."""
        ref = self.train_mean_raw
        refuse, note = [], []
        for i in np.flatnonzero(self.frozen):
            if abs(raw_row[i] - ref[i]) > rel * abs(ref[i]) + 1e-6:
                (note if i in NOTE_ONLY_WHEN_FROZEN else refuse).append(FEATURES[i])
        return refuse, note

    def to_json(self) -> dict:
        return {"features": FEATURES, "mean": self.mean.tolist(), "std": self.std.tolist(),
                "train_min": self.lo.tolist(), "train_max": self.hi.tolist(), "fill": self.fill,
                "frozen": [FEATURES[i] for i in np.flatnonzero(self.frozen)]}

    @classmethod
    def from_json(cls, d: dict) -> "Normalizer":
        if d["features"] != FEATURES:
            raise ValueError("saved feature list does not match this code's FEATURES")
        frozen = np.array([f in set(d.get("frozen", [])) for f in FEATURES])
        return cls(mean=np.array(d["mean"]), std=np.array(d["std"]), lo=np.array(d["train_min"]),
                   hi=np.array(d["train_max"]), fill=dict(d["fill"]), frozen=frozen)
