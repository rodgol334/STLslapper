"""Model 1: FDM strength knockdown (blueprint section 8).

Predicts y = ln(F_measured / F_fea), the correction from a datasheet-FEA
failure load to what our prints actually carry, with a 5-network ensemble
and refusal rules. Training lives in training/ at the repo root.
"""

from .features import FEATURES, FeatureError, Normalizer, RawFeatures, raw_vector  # noqa: F401
from .predictor import Context, Model1, ModelNotFound, Prediction, find_model_dir, load_model  # noqa: F401
