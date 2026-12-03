"""Leakage-free Kp benchmark on NASA OMNI2 (2000-2026) with IMF physics features.

Run from code/:
    python -m kp_benchmark.run_benchmark --quick --device cpu
    python -m kp_benchmark.run_benchmark --seeds 0 1 2 --device cuda

Every trained model's predictions are cached under --cache, so an interrupted
run resumes where it stopped. Delete the cache (or pass --fresh) to retrain.
"""
import argparse
import contextlib
import datetime as dt
import json
import os
import platform
import subprocess
import sys
import tempfile
import time

import numpy as np
import pandas as pd

from kp_benchmark.features import (COUPLING_COLS, FEATURE_COLS, IMF_COLS, apply_scaler,
                                   build_frame, fit_scaler, make_windows, split_by_time,
                                   tabular_features)
from kp_benchmark.metrics import (STORM_THR, block_bootstrap_rmse_diff, regression_metrics,
                                  skill_vs_persistence, storm_metrics)
from kp_benchmark.omni import _REPO_ROOT, load_omni

HORIZONS = (1, 3, 6)
H3 = HORIZONS.index(3)
LAMBDAS = (0.1, 1.0, 10.0)
GPU_LOCK = r"E:\Programming\.gpu-lock"

FULL_SPLIT = {"train_end": "2022-12-31 23:00", "val_end": "2024-04-30 23:00"}
QUICK = {"start": "2017-12-30", "end": "2020-12-31 23:00",
         "train_end": "2019-12-31 23:00", "val_end": "2020-06-30 23:00"}

NEURAL_LABELS = {"lstm": "LSTM", "pinn": "Physics-informed LSTM",
                 "quantum": "Quantum-inspired", "lstm_noimf": "LSTM (no IMF)"}
LABELS = {"persistence": "Persistence", "climatology": "Climatology (train mean)",
          "ridge": "Ridge", "rf": "Random Forest", "xgb": "XGBoost",
          "xgb_noimf": "XGBoost (no IMF)", **NEURAL_LABELS}


def log(msg):
    print(f"[{dt.datetime.now():%H:%M:%S}] {msg}", flush=True)


@contextlib.contextmanager
def gpu_lock(job, path=GPU_LOCK, wait_s=60):
    """Exclusive lock shared with other local GPU jobs."""
    while True:
        try:
            smi = subprocess.run(["nvidia-smi", "--query-gpu=memory.used",
                                  "--format=csv"], capture_output=True, text=True)
            log(f"nvidia-smi: {smi.stdout.strip().replace(chr(10), ' | ')}")
        except FileNotFoundError:
            log("nvidia-smi not found")
        try:
            with open(path, "x") as f:
                f.write(f"{job} {dt.datetime.now().isoformat()}\n")
            break
        except FileExistsError:
            with contextlib.suppress(OSError):
                log(f"GPU lock held: {open(path).read().strip()}; retrying in {wait_s}s")
            time.sleep(wait_s)
    try:
        yield
    finally:
        with contextlib.suppress(FileNotFoundError):
            os.remove(path)
        log("GPU lock released")


def git_commit():
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                              cwd=_REPO_ROOT).stdout.strip()
    except OSError:
        return None


class Cache:
    """Per-run prediction cache so long runs are resumable."""

    def __init__(self, path, fresh=False):
        self.path = path
        self.fresh = fresh
        os.makedirs(path, exist_ok=True)

    def _f(self, key):
        return os.path.join(self.path, f"{key}.npz")

    def get(self, key):
        if self.fresh or not os.path.exists(self._f(key)):
            return None
        z = np.load(self._f(key), allow_pickle=False)
        meta = json.loads(str(z["meta"]))
        return {"val": z["val"], "test": z["test"], **meta}

    def put(self, key, val, test, **meta):
        tmp = self._f(key) + ".tmp.npz"
        np.savez(tmp, val=val, test=test, meta=json.dumps(meta))
        os.replace(tmp, self._f(key))
        return {"val": val, "test": test, **meta}


def evaluate(y, p, persist):
    """Metrics per horizon for one prediction matrix (n, len(HORIZONS))."""
    out = {}
    for k, h in enumerate(HORIZONS):
        m = regression_metrics(y[:, k], p[:, k])
        m["skill_vs_persistence"] = skill_vs_persistence(y[:, k], p[:, k], persist)
        m.update(storm_metrics(y[:, k], p[:, k]))
        out[f"{h}h"] = m
    return out


def summarize(per_seed):
    """Mean/std across seeds for every numeric metric."""
    seeds = list(per_seed)
    out = {}
    for hk in per_seed[seeds[0]]:
        out[hk] = {}
        for mk in per_seed[seeds[0]][hk]:
            vals = np.array([per_seed[s][hk][mk] for s in seeds], float)
            out[hk][mk] = {"mean": float(np.nanmean(vals)),
                           "std": float(np.nanstd(vals)) if len(vals) > 1 else 0.0}
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    ap.add_argument("--out", default=os.path.join("model_output", "kp_benchmark"))
    ap.add_argument("--cache", default=None, help="prediction cache dir (resume)")
    ap.add_argument("--quick", action="store_true", help="2018-2020 slice, 2 epochs, seed 0")
    ap.add_argument("--refresh-data", action="store_true")
    ap.add_argument("--fresh", action="store_true", help="ignore cached predictions")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--time-epoch", action="store_true",
                    help="time one full-data PINN and LSTM epoch, then exit")
    args = ap.parse_args(argv)

    t_start = time.time()
    if args.quick:
        args.seeds, args.epochs = [0], 2
        args.out = os.path.join(tempfile.gettempdir(), "kp_benchmark_quick")
        split_cfg = {k: QUICK[k] for k in ("train_end", "val_end")}
    else:
        split_cfg = FULL_SPLIT
    cache_dir = args.cache or (os.path.join(args.out, "_cache") if args.quick else
                               os.path.join(_REPO_ROOT, "data", "kp_benchmark_runs"))
    cache = Cache(cache_dir, fresh=args.fresh)
    os.makedirs(args.out, exist_ok=True)

    # 1. Data
    omni, sha = load_omni(refresh=args.refresh_data)
    log(f"OMNI2 rows {len(omni)}  {omni.index.min()} -> {omni.index.max()}  sha256 {sha[:12]}")
    if args.quick:
        omni = omni.loc[QUICK["start"]:QUICK["end"]]

    # 2. Frame, windows, split
    frame = build_frame(omni)
    X, Y, persist, t_index, t_pos = make_windows(frame, FEATURE_COLS, horizons=HORIZONS)
    masks = split_by_time(t_index, max_h=max(HORIZONS), **split_cfg)
    tr, va, te = masks["train"], masks["val"], masks["test"]
    t_index = pd.DatetimeIndex(t_index)
    split_info = {name: {"n": int(m.sum()), "first_issue": str(t_index[m].min()),
                         "last_issue": str(t_index[m].max())}
                  for name, m in masks.items()}
    log(f"samples: " + ", ".join(f"{k} {v['n']}" for k, v in split_info.items()))

    y_te, y_va, p_te = Y[te], Y[va], persist[te]
    noimf_cols = [c for c in FEATURE_COLS if c not in IMF_COLS]
    noimf_idx = [FEATURE_COLS.index(c) for c in noimf_cols]
    tab = tabular_features(frame).to_numpy(np.float32)[t_pos]
    tab_noimf = tabular_features(frame, noimf_cols).to_numpy(np.float32)[t_pos]

    runs = {}          # model -> seed -> {"val","test", meta}
    wall = {}

    def record(model, seed, res):
        runs.setdefault(model, {})[seed] = res
        wall[model] = wall.get(model, 0.0) + float(res.get("seconds", 0.0))

    # 3. Reference forecasts
    pers = np.repeat(persist[:, None], len(HORIZONS), axis=1)
    record("persistence", 0, {"val": pers[va], "test": pers[te], "seconds": 0.0})
    clim = np.tile(Y[tr].mean(axis=0), (len(Y), 1))
    record("climatology", 0, {"val": clim[va], "test": clim[te], "seconds": 0.0})

    # 4. Tabular models (CPU)
    from kp_benchmark.models import fit_rf, fit_ridge, fit_xgb

    def tabular(key, fit, Xtab):
        res = cache.get(key)
        if res is None:
            log(f"fit {key}")
            t0 = time.time()
            m = fit()
            res = cache.put(key, m.predict(Xtab[va]), m.predict(Xtab[te]),
                            seconds=time.time() - t0)
            log(f"  done in {res['seconds']:.0f}s")
        return res

    def run_tabular():
        record("ridge", 0, tabular("ridge", lambda: fit_ridge(tab[tr], Y[tr]), tab))
        record("rf", 0, tabular("rf", lambda: fit_rf(
            tab[tr], Y[tr], n_estimators=20 if args.quick else 300), tab))
        for s in args.seeds:
            record("xgb", s, tabular(f"xgb_s{s}", lambda: fit_xgb(
                tab[tr], Y[tr], tab[va], Y[va], seed=s,
                n_estimators=50 if args.quick else 2000), tab))
        record("xgb_noimf", 0, tabular("xgb_noimf_s0", lambda: fit_xgb(
            tab_noimf[tr], Y[tr], tab_noimf[va], Y[va], seed=0,
            n_estimators=50 if args.quick else 2000), tab_noimf))

    if not args.time_epoch:
        run_tabular()

    # 5. Neural models
    import torch
    from kp_benchmark.models import (LSTMNet, PINNNet, QuantumInspiredNet, predict_torch,
                                     set_seed, train_torch)
    device = args.device
    if device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA requested but not available")
    scaler = fit_scaler(X[tr])
    Xs = apply_scaler(scaler, X)
    y_mean, y_std = Y[tr].mean(axis=0), Y[tr].std(axis=0)
    Ys = ((Y - y_mean) / y_std).astype(np.float32)
    coupling_idx = [FEATURE_COLS.index(c) for c in COUPLING_COLS]
    lookback = X.shape[1]

    def make(kind, n_feat):
        if kind == "quantum":
            return QuantumInspiredNet(lookback, n_feat)
        return PINNNet(n_feat) if kind == "pinn" else LSTMNet(n_feat)

    def neural(key, kind, seed, cols=None, lam=None):
        res = cache.get(key)
        if res is not None:
            return res
        Xk = Xs if cols is None else np.ascontiguousarray(Xs[:, :, cols])
        physics = None if lam is None else {"lam": lam, "idx": coupling_idx,
                                            "y_mean": y_mean, "y_std": y_std}
        log(f"train {key} on {device}")
        ckpt = os.path.join(cache.path, f"{key}.ckpt.pt")
        set_seed(seed)
        t0 = time.time()
        model, hist = train_torch(make(kind, Xk.shape[2]), Xk[tr], Ys[tr], Xk[va], Ys[va],
                                  device, seed, epochs=args.epochs, physics=physics,
                                  log=lambda m: log(m), ckpt_path=ckpt)
        sec = time.time() - t0
        pv = predict_torch(model, Xk[va], device) * y_std + y_mean
        pt = predict_torch(model, Xk[te], device) * y_std + y_mean
        del model
        if device == "cuda":
            torch.cuda.empty_cache()
        sec = float(np.sum(hist["epoch_seconds"]))   # includes epochs before a resume
        res = cache.put(key, pv, pt, seconds=sec, epochs_run=hist["epochs_run"],
                        best_val_mse_std=hist["best_val"], lam=lam,
                        mean_epoch_seconds=float(np.mean(hist["epoch_seconds"])))
        with contextlib.suppress(FileNotFoundError):
            os.remove(ckpt)
        return res

    if args.time_epoch:
        with gpu_lock("cme-kp-benchmark-timing") if device == "cuda" else contextlib.nullcontext():
            for kind, lam in (("lstm", None), ("pinn", 1.0)):
                physics = None if lam is None else {"lam": lam, "idx": coupling_idx,
                                                    "y_mean": y_mean, "y_std": y_std}
                set_seed(0)
                _, hist = train_torch(make(kind, Xs.shape[2]), Xs[tr], Ys[tr], Xs[va], Ys[va],
                                      device, 0, epochs=1, physics=physics, log=log)
                log(f"{kind}: {hist['epoch_seconds'][0]:.1f}s per epoch")
        return

    use_lock = device == "cuda"
    with gpu_lock("cme-kp-benchmark") if use_lock else contextlib.nullcontext():
        # λ sweep with seed 0, chosen by validation RMSE at 3 h (never the test split)
        sweep = {}
        for lam in LAMBDAS:
            r = neural(f"pinn_lam{lam:g}_s0", "pinn", 0, lam=lam)
            sweep[lam] = float(np.sqrt(np.mean((r["val"][:, H3] - y_va[:, H3]) ** 2)))
            log(f"  lambda {lam:g}: val RMSE@3h {sweep[lam]:.4f}")
        lam_best = min(sweep, key=sweep.get)
        log(f"chosen lambda = {lam_best:g}")
        for s in args.seeds:
            # seed 0 at the chosen lambda is the sweep run itself (identical config)
            record("pinn", s, neural(f"pinn_lam{lam_best:g}_s{s}", "pinn", s, lam=lam_best))
        for s in args.seeds:
            record("lstm", s, neural(f"lstm_s{s}", "lstm", s))
        for s in args.seeds:
            record("quantum", s, neural(f"quantum_s{s}", "quantum", s))
        for s in args.seeds:
            record("lstm_noimf", s, neural(f"lstm_noimf_s{s}", "lstm", s, cols=noimf_idx))

    # 6. Metrics on the test split (and validation RMSE for selection)
    results = {}
    for model, seeds in runs.items():
        per_seed = {s: evaluate(y_te, r["test"], p_te) for s, r in seeds.items()}
        val_rmse = {f"{h}h": float(np.mean([np.sqrt(np.mean((r["val"][:, k] - y_va[:, k]) ** 2))
                                            for r in seeds.values()]))
                    for k, h in enumerate(HORIZONS)}
        results[model] = {
            "label": LABELS[model], "seeds": sorted(seeds),
            "per_seed": {str(s): v for s, v in per_seed.items()},
            "summary": summarize(per_seed), "val_rmse_mean": val_rmse,
            "train_seconds_total": wall.get(model, 0.0),
        }
        meta = next(iter(seeds.values()))
        if "epochs_run" in meta:
            results[model]["epochs_run"] = {str(s): int(r["epochs_run"]) for s, r in seeds.items()}

    # 7. Bootstrap RMSE differences at 3 h (seed-averaged RMSE on each resample)
    def stack(model):
        return np.stack([r["test"][:, H3] for r in runs[model].values()])

    neural_models = ["pinn", "lstm", "quantum"]
    best_neural = min(neural_models, key=lambda m: results[m]["val_rmse_mean"]["3h"])
    comparisons = [("pinn", "xgb"), (best_neural, "persistence"), ("xgb", "persistence"),
                   ("lstm", "lstm_noimf"), ("xgb", "xgb_noimf"), ("pinn", "lstm")]
    bootstrap = {}
    for a, b in comparisons:
        key = f"{a}_vs_{b}"
        if key in bootstrap:
            continue
        bootstrap[key] = block_bootstrap_rmse_diff(y_te[:, H3], stack(a), stack(b),
                                                   block=24, n=1000, seed=0)
        bootstrap[key].update({"a": a, "b": b, "horizon": "3h"})

    try:
        import torch
        dev_name = torch.cuda.get_device_name(0) if device == "cuda" else platform.processor()
    except Exception:
        dev_name = device

    out = {
        "description": "Leakage-free Kp forecast benchmark on NASA OMNI2 hourly data. "
                       "Issue time t uses only rows <= t and only completed 3-hour Kp blocks; "
                       "scalers fit on train; early stopping and lambda selection on validation.",
        "mode": "quick" if args.quick else "full",
        "generated_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "git_commit": git_commit(),
        "device": device, "device_name": dev_name, "python": sys.version.split()[0],
        "omni": {"sha256": sha, "rows": int(len(omni)), "first": str(omni.index.min()),
                 "last": str(omni.index.max()),
                 "last_solar_wind": str(omni["speed"].dropna().index.max()),
                 "last_kp": str(omni["kp"].dropna().index.max()),
                 "source": "https://omniweb.gsfc.nasa.gov/cgi/nx1.cgi (omni2, hourly)"},
        "horizons_hours": list(HORIZONS), "lookback_hours": int(lookback),
        "storm_threshold_kp": STORM_THR,
        "features": FEATURE_COLS, "imf_features": IMF_COLS, "noimf_features": noimf_cols,
        "tabular_feature_count": int(tab.shape[1]),
        "split": {**split_cfg, **split_info},
        "seeds": args.seeds, "epochs_max": args.epochs, "patience": 8,
        "pinn": {"lambda_grid": list(LAMBDAS), "val_rmse_3h": {f"{k:g}": v for k, v in sweep.items()},
                 "lambda_chosen": lam_best, "coupling_features": COUPLING_COLS,
                 "loss": "MSE + lambda * sum_k mean(relu(-d yhat_k / d x[:, -3:, j])^2) "
                         "+ 0.1 * mean(relu(Kp-9)^2 + relu(-Kp)^2), j in coupling_features"},
        "best_neural_by_val_3h": best_neural,
        "models": results, "bootstrap_3h": bootstrap,
        "wall_seconds_total": time.time() - t_start,
    }
    with open(os.path.join(args.out, "results.json"), "w") as f:
        json.dump(out, f, indent=2)
    write_report(out, os.path.join(args.out, "report.md"))
    plot(out, runs, y_te, p_te, t_index[te], os.path.join(args.out, "benchmark.png"))
    log(f"wrote results.json, report.md, benchmark.png to {args.out}")


ORDER = ["persistence", "climatology", "ridge", "rf", "xgb", "lstm", "quantum", "pinn",
         "lstm_noimf", "xgb_noimf"]


def _ms(m, digits=3):
    if m["std"] == 0:
        return f"{m['mean']:.{digits}f}"
    return f"{m['mean']:.{digits}f} ± {m['std']:.{digits}f}"


def write_report(res, path):
    M = res["models"]
    sp = res["split"]
    L = ["# Leakage-free Kp benchmark (OMNI2 + IMF physics)", "",
         "Generated by `python -m kp_benchmark.run_benchmark` from `results.json`. "
         "Do not edit by hand.", "",
         f"- Mode: {res['mode']}; commit `{res['git_commit']}`; device {res['device_name']}",
         f"- OMNI2 hourly {res['omni']['first']} to {res['omni']['last']} "
         f"(sha256 `{res['omni']['sha256'][:12]}`)",
         f"- Train: issue times {sp['train']['first_issue']} to {sp['train']['last_issue']} "
         f"(n = {sp['train']['n']:,})",
         f"- Validation: {sp['val']['first_issue']} to {sp['val']['last_issue']} "
         f"(n = {sp['val']['n']:,})",
         f"- Test: {sp['test']['first_issue']} to {sp['test']['last_issue']} "
         f"(n = {sp['test']['n']:,})",
         f"- Lookback {res['lookback_hours']} h; seeds {res['seeds']}; values are mean ± std "
         f"over seeds where a model has more than one seed.",
         f"- Physics-informed LSTM lambda chosen on validation: {res['pinn']['lambda_chosen']:g} "
         f"(val RMSE@3h by lambda: " +
         ", ".join(f"{k}: {v:.4f}" for k, v in res["pinn"]["val_rmse_3h"].items()) + ")", ""]

    hz = [f"{h}h" for h in res["horizons_hours"]]
    L += ["## Test RMSE (Kp units) and skill vs persistence", "",
          "| Model | " + " | ".join(f"RMSE {h}" for h in hz) + " | " +
          " | ".join(f"Skill {h}" for h in hz) + " |",
          "|---|" + "---|" * (2 * len(hz))]
    for m in ORDER:
        if m not in M:
            continue
        s = M[m]["summary"]
        L.append(f"| {M[m]['label']} | " + " | ".join(_ms(s[h]["rmse"]) for h in hz) + " | " +
                 " | ".join(_ms(s[h]["skill_vs_persistence"]) for h in hz) + " |")

    L += ["", "Skill = 1 − MSE(model) / MSE(persistence). Persistence = latest completed "
          "3-hour Kp block at issue time.", "",
          "## 3-hour horizon detail", "",
          "| Model | MAE | R² | Acc ±0.5 (%) | Acc ±1 (%) | Storm RMSE | POD | FAR | HSS |",
          "|---|---|---|---|---|---|---|---|---|"]
    for m in ORDER:
        if m not in M:
            continue
        s = M[m]["summary"]["3h"]
        L.append(f"| {M[m]['label']} | {_ms(s['mae'])} | {_ms(s['r2'])} | "
                 f"{_ms(s['accuracy_within_05'], 1)} | {_ms(s['accuracy_within_1'], 1)} | "
                 f"{_ms(s['storm_rmse'])} | {_ms(s['pod'])} | {_ms(s['far'])} | {_ms(s['hss'])} |")
    storm_n = M["persistence"]["summary"]["3h"]["storm_n"]["mean"]
    L += ["", f"Storm rows: test targets with Kp ≥ {res['storm_threshold_kp']} (5-, NOAA G1), "
          f"n = {int(storm_n)}. POD/FAR/HSS are for the event forecast Kp ≥ "
          f"{res['storm_threshold_kp']}.", "",
          "## RMSE differences at 3 h (24 h block bootstrap, 1000 resamples)", "",
          "| Comparison | ΔRMSE (A − B) | 95% CI |", "|---|---|---|"]
    for k, b in res["bootstrap_3h"].items():
        L.append(f"| {M[b['a']]['label']} − {M[b['b']]['label']} | {b['diff']:+.4f} | "
                 f"[{b['ci_low']:+.4f}, {b['ci_high']:+.4f}] |")
    L += ["", "Negative ΔRMSE means A is better. A CI that excludes 0 means the difference "
          "holds across resampled 24 h blocks of the test period.", "",
          f"Best neural model by validation RMSE@3h: {M[res['best_neural_by_val_3h']]['label']}.",
          ""]
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(L))


def plot(res, runs, y_te, p_te, t_te, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    M = res["models"]
    hs = res["horizons_hours"]
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    ax = axes[0]
    for m in ORDER:
        if m not in M or m == "climatology":
            continue
        mean = [M[m]["summary"][f"{h}h"]["rmse"]["mean"] for h in hs]
        std = [M[m]["summary"][f"{h}h"]["rmse"]["std"] for h in hs]
        style = dict(ls="--", color="k", lw=2) if m == "persistence" else dict(marker="o")
        ax.errorbar(hs, mean, yerr=std, label=M[m]["label"], capsize=3, **style)
    ax.set_xlabel("Forecast horizon (h)")
    ax.set_ylabel("Test RMSE (Kp)")
    ax.set_xticks(hs)
    ax.set_title("Test RMSE by horizon")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)

    ax = axes[1]
    target_t = t_te + pd.Timedelta(hours=3)
    win = (target_t >= pd.Timestamp("2024-05-09", tz="UTC")) & \
          (target_t < pd.Timestamp("2024-05-14", tz="UTC"))
    if win.any():
        ax.plot(target_t[win], y_te[win, H3], color="k", lw=2, label="Observed Kp")
        ax.plot(target_t[win], p_te[win], color="gray", ls="--", label="Persistence")
        for m, c in (("xgb", "tab:orange"), ("pinn", "tab:blue")):
            pm = np.mean([r["test"][:, H3] for r in runs[m].values()], axis=0)
            ax.plot(target_t[win], pm[win], color=c, label=f"{M[m]['label']} (seed mean)")
        ax.axhline(res["storm_threshold_kp"], color="r", lw=0.8, ls=":")
        ax.set_title("3 h ahead Kp, May 2024 storm")
        ax.legend(fontsize=8)
        fig.autofmt_xdate()
    else:
        ax.set_title("May 2024 storm not in test window")
    ax.set_ylabel("Kp")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    main()
