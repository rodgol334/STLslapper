"""Train Model 1 (FDM strength knockdown) and its baselines, and write metrics.json.

    python training/train_model1.py                                   # real data
    python training/train_model1.py --dataset data/model1/synthetic_dataset.csv \
        --version v0-synthetic                                        # code-path test

Blueprint section 8, "Training procedure (Model 1)":

1. Examples: one broken bar each, from training/build_dataset.py.
2. Held-out test set: one whole configuration (--holdout, default
   edge/0.12/4), opened once at the end. Never used for any choice.
3. Grouped cross-validation on the rest: a group is a print batch (plate),
   so bars printed together never sit on both sides of a split.
   Normalization is refitted on each training fold only.
4. Each fold trains a 5-network ensemble (Gaussian NLL, AdamW lr 1e-3,
   weight decay 1e-4, full batch, up to 2000 epochs, early stopping with
   patience 100 on an inner held-out batch) and the baselines it must beat:
   (a) no correction, (b) one constant per orientation, (c) linear
   regression, (d) gradient boosting, (e) Gaussian process.
5. Calibration: out-of-fold 90% intervals are widened (or narrowed) by a
   conformal scale factor so they contain 90% of the held-out bars.
6. Refusal thresholds (ensemble spread, Mahalanobis distance) set on the
   out-of-fold results.
7. The final ensemble is trained on every non-test bar and saved, with the
   normalization statistics, feature list, data hash, git commit and
   metrics, in models/fdm_knockdown/<version>/ (state_dict only; load with
   torch.load(..., weights_only=True)).

Runs on CPU in about a minute; no GPU needed.
"""

from __future__ import annotations

import argparse
import hashlib
import math
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, RBF, WhiteKernel
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold

warnings.filterwarnings("ignore", module="sklearn.gaussian_process")

from common import MODELS, ROOT, dump_json, git_commit, raw_from_row, read_csv, write_csv
from engines.model1.features import FEATURES, Normalizer, fill_values, raw_vector
from engines.model1.network import KnockdownNet, ensemble_predict, gaussian_nll, n_weights

Z90 = 1.6448536269514722
ORIENT_BUCKETS = [(0, 30, "along layers"), (30, 60, "oblique"), (60, 91, "across layers")]


# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------

class Data:
    def __init__(self, rows: list[dict]):
        self.rows = rows
        self.raw = [raw_from_row(r) for r in rows]
        self.y = np.array([float(r["y"]) for r in rows])
        self.groups = np.array([r["group"] for r in rows])
        self.configs = np.array([r["config"] for r in rows])
        self.angle = np.array([float(r["angle_to_layers_deg"]) for r in rows])
        self.f_fea = np.array([float(r["f_fea_n"]) for r in rows])
        self.source = {r["source"] for r in rows}

    def subset(self, idx) -> "Data":
        return Data([self.rows[i] for i in idx])

    def __len__(self):
        return len(self.rows)


def fit_normalizer(d: Data) -> tuple[Normalizer, np.ndarray]:
    fill = fill_values(d.raw)
    X = np.stack([raw_vector(r, fill) for r in d.raw])
    norm = Normalizer.fit(X, fill)
    return norm, X


def encode(norm: Normalizer, d: Data) -> np.ndarray:
    return norm.transform(np.stack([raw_vector(r, norm.fill) for r in d.raw]))


# --------------------------------------------------------------------------
# The network ensemble
# --------------------------------------------------------------------------

def train_net(X, y, Xval, yval, seed, epochs, patience, lr=1e-3, wd=1e-4, device="cpu"):
    """One member. Early stopping on (Xval, yval) if given, else a fixed number of epochs.
    Returns (net, best_epoch)."""
    torch.manual_seed(seed)
    net = KnockdownNet().to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=wd)
    Xt = torch.tensor(X, dtype=torch.float32, device=device)
    yt = torch.tensor(y, dtype=torch.float32, device=device)
    has_val = Xval is not None and len(Xval) > 0
    if has_val:
        Xv = torch.tensor(Xval, dtype=torch.float32, device=device)
        yv = torch.tensor(yval, dtype=torch.float32, device=device)
    best, best_ep, best_state, since = math.inf, epochs, None, 0
    for ep in range(1, epochs + 1):
        net.train()
        opt.zero_grad()
        m, lv = net(Xt)
        loss = gaussian_nll(m, lv, yt)
        loss.backward()          # autograd: gradient of the loss for every weight
        opt.step()               # AdamW step against the gradient, with weight decay
        if has_val:
            net.eval()
            with torch.no_grad():
                vm, vlv = net(Xv)
                vloss = gaussian_nll(vm, vlv, yv).item()
            if vloss < best - 1e-5:
                best, best_ep, since = vloss, ep, 0
                best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
            else:
                since += 1
                if since >= patience:
                    break
    if best_state is not None:
        net.load_state_dict(best_state)
    return net.cpu(), best_ep


def train_ensemble(X, y, groups, seeds, epochs, patience, fixed_epochs=None, device="cpu"):
    """Five members. Unless ``fixed_epochs`` is given, each member stops early on
    one print batch held out of its training data (a different batch per seed)."""
    nets, eps = [], []
    ug = np.unique(groups)
    for k, seed in enumerate(seeds):
        if fixed_epochs is None and len(ug) >= 3:
            vg = ug[(seed + k) % len(ug)]
            tr, va = groups != vg, groups == vg
            net, ep = train_net(X[tr], y[tr], X[va], y[va], seed, epochs, patience, device=device)
        else:
            net, ep = train_net(X, y, None, None, seed, fixed_epochs or 300, patience, device=device)
        nets.append(net)
        eps.append(ep)
    return nets, eps


# --------------------------------------------------------------------------
# Baselines
# --------------------------------------------------------------------------

def bucket(angle: float) -> str:
    for lo, hi, name in ORIENT_BUCKETS:
        if lo <= angle < hi:
            return name
    return ORIENT_BUCKETS[-1][2]


class Baselines:
    """(a) none, (b) constant per orientation, (c) linear, (d) boosting, (e) GP."""

    def __init__(self, seed=0):
        self.seed = seed

    def fit(self, Z, y, angle):
        self.global_mean = float(y.mean())
        self.per_orient = {}
        for b in {bucket(a) for a in angle}:
            m = np.array([bucket(a) == b for a in angle])
            self.per_orient[b] = float(y[m].mean())
        self.lin = Ridge(alpha=1.0).fit(Z, y)
        self.gbr = GradientBoostingRegressor(n_estimators=150, max_depth=2, learning_rate=0.05,
                                             subsample=0.8, random_state=self.seed).fit(Z, y)
        kernel = (ConstantKernel(0.1, (1e-3, 10)) * RBF(np.ones(Z.shape[1]), (1e-2, 1e3))
                  + WhiteKernel(0.01, (1e-5, 1)))
        self.gp = GaussianProcessRegressor(kernel=kernel, normalize_y=True, n_restarts_optimizer=3,
                                           random_state=self.seed).fit(Z, y)
        return self

    def predict(self, Z, angle) -> dict[str, tuple[np.ndarray, np.ndarray | None]]:
        n = len(Z)
        orient = np.array([self.per_orient.get(bucket(a), self.global_mean) for a in angle])
        gp_m, gp_s = self.gp.predict(Z, return_std=True)
        return {
            "a_datasheet_fea_only": (np.zeros(n), None),
            "b_constant_per_orientation": (orient, None),
            "c_linear_regression": (self.lin.predict(Z), None),
            "d_gradient_boosting": (self.gbr.predict(Z), None),
            "e_gaussian_process": (gp_m, gp_s),
        }


# --------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------

def metrics(y, mean, sd=None, scale=1.0) -> dict:
    """Errors in y (log space) and in failure load. Relative load error is
    |F_pred - F_meas| / F_meas = |exp(mean - y) - 1|."""
    err = mean - y
    rel = np.abs(np.expm1(err))
    out = {"n": int(len(y)), "mae_log": float(np.mean(np.abs(err))),
           "rmse_log": float(np.sqrt(np.mean(err ** 2))), "bias_log": float(np.mean(err)),
           "mean_abs_rel_error_load": float(rel.mean()), "median_abs_rel_error_load": float(np.median(rel)),
           "within_25pct": float(np.mean(rel <= 0.25))}
    if sd is not None:
        s = np.maximum(sd * scale, 1e-9)
        out["coverage_90"] = float(np.mean(np.abs(err) <= Z90 * s))
        out["mean_interval_width_log"] = float(np.mean(2 * Z90 * s))
        out["nll"] = float(np.mean(0.5 * np.log(2 * np.pi * s ** 2) + err ** 2 / (2 * s ** 2)))
    return out


def conformal_scale(abs_z: np.ndarray, level=0.90) -> float:
    """Scale so that ``level`` of |error| / sd fall within Z90 * scale (finite-sample quantile)."""
    n = len(abs_z)
    q = min(1.0, math.ceil((n + 1) * level) / n)
    return float(np.quantile(abs_z, q, method="higher") / Z90)


def mahalanobis_setup(Z: np.ndarray, shrink=0.1):
    center = Z.mean(0)
    C = np.cov(Z, rowvar=False) if len(Z) > 1 else np.eye(Z.shape[1])
    C = (1 - shrink) * C + shrink * np.diag(np.maximum(np.diag(C), 1e-6))
    P = np.linalg.pinv(C)
    d = np.sqrt(np.maximum(np.einsum("ij,jk,ik->i", Z - center, P, Z - center), 0))
    return center, P, d


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------

def run(a) -> dict:
    t0 = time.time()
    torch.set_num_threads(max(1, torch.get_num_threads()))
    device = a.device
    _, rows = read_csv(a.dataset)
    data = Data(rows)
    data_kind = "synthetic" if "synthetic" in data.source else "measured"
    if "synthetic" in data.source and "measured" in data.source:
        raise SystemExit("The dataset mixes synthetic and measured rows. Never do that.")
    seeds = list(range(a.seeds))

    test_mask = data.configs == a.holdout if a.holdout else np.zeros(len(data), bool)
    if a.holdout and not test_mask.any():
        raise SystemExit(f"Hold-out configuration '{a.holdout}' is not in the dataset. "
                         f"Configurations: {sorted(set(data.configs))}")
    dev_idx, test_idx = np.flatnonzero(~test_mask), np.flatnonzero(test_mask)
    dev, test = data.subset(dev_idx), data.subset(test_idx)
    print(f"{len(data)} examples ({data_kind}); development {len(dev)}, held-out test {len(test)} "
          f"({a.holdout or 'none'})")

    # ---- grouped cross-validation on the development set
    ug = np.unique(dev.groups)
    k = min(a.folds, len(ug))
    if k < 2:
        raise SystemExit("Need bars from at least 2 print batches for grouped cross-validation.")
    oof = {name: np.zeros(len(dev)) for name in
           ["a_datasheet_fea_only", "b_constant_per_orientation", "c_linear_regression",
            "d_gradient_boosting", "e_gaussian_process", "model1_ensemble"]}
    oof_sd = {"e_gaussian_process": np.zeros(len(dev)), "model1_ensemble": np.zeros(len(dev))}
    oof_epi = np.zeros(len(dev))
    fold_of = np.zeros(len(dev), int)
    best_epochs = []
    for f, (tr, va) in enumerate(GroupKFold(n_splits=k).split(np.zeros(len(dev)), dev.y, dev.groups)):
        dtr, dva = dev.subset(tr), dev.subset(va)
        norm, _ = fit_normalizer(dtr)
        Ztr, Zva = encode(norm, dtr), encode(norm, dva)
        nets, eps = train_ensemble(Ztr, dtr.y, dtr.groups, seeds, a.epochs, a.patience, device=device)
        best_epochs += eps
        m, se, sa = ensemble_predict(nets, torch.tensor(Zva, dtype=torch.float32))
        oof["model1_ensemble"][va] = m
        oof_sd["model1_ensemble"][va] = np.sqrt(se ** 2 + sa ** 2)
        oof_epi[va] = se
        for name, (pm, ps) in Baselines(seed=f).fit(Ztr, dtr.y, dtr.angle).predict(Zva, dva.angle).items():
            oof[name][va] = pm
            if ps is not None:
                oof_sd[name][va] = ps
        fold_of[va] = f
        print(f"  fold {f + 1}/{k}: held-out batches {', '.join(sorted(set(map(str, dva.groups))))}, "
              f"ensemble MAE(log) {np.mean(np.abs(m - dva.y)):.3f}, epochs {eps}")

    # ---- calibration on out-of-fold results
    z_ens = np.abs(oof["model1_ensemble"] - dev.y) / np.maximum(oof_sd["model1_ensemble"], 1e-9)
    scale = conformal_scale(z_ens)
    z_gp = np.abs(oof["e_gaussian_process"] - dev.y) / np.maximum(oof_sd["e_gaussian_process"], 1e-9)
    scale_gp = conformal_scale(z_gp)

    cv = {}
    for name in oof:
        sd = oof_sd.get(name)
        cv[name] = metrics(dev.y, oof[name], sd)
        if sd is not None:
            cv[name]["calibrated"] = metrics(dev.y, oof[name], sd,
                                             scale if name == "model1_ensemble" else scale_gp)

    # ---- final model on all development data
    norm, Xdev = fit_normalizer(dev)
    Zdev = encode(norm, dev)
    final_epochs = int(np.median(best_epochs)) if best_epochs else 300
    nets, _ = train_ensemble(Zdev, dev.y, dev.groups, seeds, a.epochs, a.patience,
                             fixed_epochs=final_epochs, device=device)
    center, P, d_train = mahalanobis_setup(Zdev)
    max_epi = float(max(np.quantile(oof_epi, 0.95) * a.spread_factor, 0.05))
    max_maha = float(max(d_train.max() * a.maha_factor, 1.0))

    # ---- held-out test set, opened once
    test_metrics = None
    test_rows = []
    if len(test):
        Zte = encode(norm, test)
        m, se, sa = ensemble_predict(nets, torch.tensor(Zte, dtype=torch.float32))
        sd = np.sqrt(se ** 2 + sa ** 2)
        test_metrics = {"model1_ensemble": metrics(test.y, m, sd, scale)}
        base = Baselines(seed=99).fit(Zdev, dev.y, dev.angle).predict(Zte, test.angle)
        for name, (pm, ps) in base.items():
            test_metrics[name] = metrics(test.y, pm, ps, scale_gp if ps is not None else 1.0)
        for i, r in enumerate(test.rows):
            test_rows.append({"specimen_id": r["specimen_id"], "config": r["config"], "y": test.y[i],
                              "y_pred": float(m[i]), "sd_total": float(sd[i] * scale),
                              "f_measured_n": float(r["f_measured_n"]), "f_fea_n": float(r["f_fea_n"]),
                              "f_pred_n": float(r["f_fea_n"]) * math.exp(m[i])})

    # ---- choose what to report as best (lowest CV log MAE among learned models)
    learned = ["b_constant_per_orientation", "c_linear_regression", "d_gradient_boosting",
               "e_gaussian_process", "model1_ensemble"]
    best = min(learned, key=lambda n: cv[n]["mae_log"])

    out_dir = MODELS / a.version
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"members": [n.state_dict() for n in nets]}, out_dir / "model.pt")
    data_hash = hashlib.sha256(Path(a.dataset).read_bytes()).hexdigest()
    created = datetime.now(timezone.utc).isoformat(timespec="seconds")
    stats = {
        "model_version": a.version, "data_kind": data_kind, "created": created,
        "dataset": str(Path(a.dataset).resolve().relative_to(ROOT)) if Path(a.dataset).resolve().is_relative_to(ROOT) else str(a.dataset),
        "dataset_sha256": data_hash, "git_commit": git_commit(),
        "n_train": len(dev), "n_test": len(test), "holdout_config": a.holdout,
        "material_families": sorted({r.material_family.lower() for r in dev.raw}),
        "label": "y = ln(F_measured / F_fea)",
        "architecture": {"hidden": [64, 64], "activation": "SiLU", "dropout": 0.1, "members": len(nets),
                         "weights_per_network": n_weights(nets[0])},
        "training": {"optimizer": "AdamW", "lr": 1e-3, "weight_decay": 1e-4, "full_batch": True,
                     "max_epochs": a.epochs, "patience": a.patience, "final_epochs": final_epochs},
        "normalizer": norm.to_json(),
        "calibration_scale": scale,
        "refusal": {"max_epistemic_sd": max_epi, "max_mahalanobis": max_maha,
                    "center": center.tolist(), "precision": P.tolist(),
                    "feature_range_margin": 0.10, "temperature_c": [15, 30],
                    "load_natures_refused": ["cyclic", "impact", "vibration"]},
    }
    dump_json(out_dir / "stats.json", stats)
    met = {
        "model_version": a.version, "data_kind": data_kind, "created": created,
        "n_examples": len(data), "n_development": len(dev), "n_test": len(test),
        "configurations": sorted(set(data.configs)), "print_batches": sorted(set(data.groups)),
        "cv": {"scheme": f"GroupKFold({k}) by print batch", "results": cv},
        "test": {"holdout_config": a.holdout, "results": test_metrics, "rows": test_rows},
        "calibration": {"method": "conformal scale on out-of-fold |error|/sd, 90% level",
                        "scale_model1": scale, "scale_gp": scale_gp,
                        "coverage_before": cv["model1_ensemble"].get("coverage_90"),
                        "coverage_after": cv["model1_ensemble"]["calibrated"].get("coverage_90")},
        "best_by_cv_mae_log": best,
        "beats_datasheet_fea": cv["model1_ensemble"]["mae_log"] < cv["a_datasheet_fea_only"]["mae_log"],
        "frozen_features": norm.to_json()["frozen"],
        "seconds": round(time.time() - t0, 1),
    }
    if data_kind == "synthetic":
        met["warning"] = "SYNTHETIC DATA: these metrics test the code only and are not results."
    dump_json(out_dir / "metrics.json", met)
    oof_rows = []
    for i, r in enumerate(dev.rows):
        row = {"specimen_id": r["specimen_id"], "group": r["group"], "config": r["config"],
               "fold": int(fold_of[i]), "y": dev.y[i], "f_fea_n": r["f_fea_n"], "f_measured_n": r["f_measured_n"]}
        for name in oof:
            row[name] = round(float(oof[name][i]), 5)
        row["model1_sd"] = round(float(oof_sd["model1_ensemble"][i] * scale), 5)
        oof_rows.append(row)
    write_csv(out_dir / "oof_predictions.csv", list(oof_rows[0]), oof_rows)
    print_table(met)
    if a.plots:
        make_plots(out_dir, dev, oof, oof_sd["model1_ensemble"] * scale, test_rows)
    print(f"saved -> {out_dir}  ({met['seconds']} s)")
    return met


def print_table(met: dict) -> None:
    print(f"\nGrouped cross-validation ({met['n_development']} bars)"
          + ("   [SYNTHETIC: code test only]" if met["data_kind"] == "synthetic" else ""))
    print(f"  {'model':<30}{'MAE log':>9}{'mean |err| load':>17}{'within 25%':>12}{'cov90':>8}")
    for name, m in met["cv"]["results"].items():
        cov = m.get("calibrated", m).get("coverage_90")
        print(f"  {name:<30}{m['mae_log']:>9.3f}{m['mean_abs_rel_error_load']:>17.1%}"
              f"{m['within_25pct']:>12.0%}{(f'{cov:.0%}' if cov is not None else '-'):>8}")
    t = met["test"]["results"]
    if t:
        print(f"Held-out configuration {met['test']['holdout_config']} ({t['model1_ensemble']['n']} bars):")
        for name, m in t.items():
            cov = m.get("coverage_90")
            print(f"  {name:<30}{m['mae_log']:>9.3f}{m['mean_abs_rel_error_load']:>17.1%}"
                  f"{m['within_25pct']:>12.0%}{(f'{cov:.0%}' if cov is not None else '-'):>8}")
    print(f"Best by CV: {met['best_by_cv_mae_log']}. Calibration scale {met['calibration']['scale_model1']:.2f}.")


def make_plots(out_dir: Path, dev: Data, oof: dict, sd: np.ndarray, test_rows: list[dict]) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed: no plots")
        return
    F_meas = np.array([float(r["f_measured_n"]) for r in dev.rows])
    fig, ax = plt.subplots(figsize=(5.5, 5))
    ax.scatter(F_meas, dev.f_fea, marker="x", color="#999999", label="Datasheet FEA only")
    pred = dev.f_fea * np.exp(oof["model1_ensemble"])
    lo, hi = dev.f_fea * np.exp(oof["model1_ensemble"] - Z90 * sd), dev.f_fea * np.exp(oof["model1_ensemble"] + Z90 * sd)
    ax.errorbar(F_meas, pred, yerr=[pred - lo, hi - pred], fmt="o", color="#1f5fbf", ms=4, lw=0.8,
                label="Model 1 (out-of-fold, 90% interval)")
    if test_rows:
        ax.scatter([r["f_measured_n"] for r in test_rows], [r["f_pred_n"] for r in test_rows],
                   marker="s", color="#d9480f", label="Model 1, held-out config")
    m = max(F_meas.max(), dev.f_fea.max(), hi.max()) * 1.05
    ax.plot([0, m], [0, m], color="black", lw=0.8)
    ax.set(xlim=(0, m), ylim=(0, m), xlabel="Measured failure load (N)", ylabel="Predicted failure load (N)",
           title="Predicted vs measured")
    ax.legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(out_dir / "predicted_vs_measured.png", dpi=150)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--dataset", type=Path, default=ROOT / "data" / "model1" / "round1_dataset.csv")
    ap.add_argument("--version", default="v1", help="folder name under models/fdm_knockdown/")
    ap.add_argument("--holdout", default="edge/0.12/4", help="configuration kept for the final test, '' for none")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seeds", type=int, default=5, help="ensemble members")
    ap.add_argument("--epochs", type=int, default=2000)
    ap.add_argument("--patience", type=int, default=100)
    ap.add_argument("--spread-factor", type=float, default=2.0,
                    help="refuse when ensemble spread > factor x 95th percentile on validation")
    ap.add_argument("--maha-factor", type=float, default=1.5,
                    help="refuse when Mahalanobis distance > factor x the largest training distance")
    ap.add_argument("--device", default="cpu", help="cpu (fine for this size), mps or cuda")
    ap.add_argument("--no-plots", dest="plots", action="store_false")
    run(ap.parse_args(argv))


if __name__ == "__main__":
    main()
