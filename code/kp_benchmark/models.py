"""Models for the Kp benchmark: neural nets (PyTorch) and tabular baselines."""
import copy
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ─── Neural models ──────────────────────────────────────────────────────────

class LSTMNet(nn.Module):
    def __init__(self, n_features, n_out=3, hidden=64):
        super().__init__()
        self.lstm = nn.LSTM(n_features, hidden, num_layers=2, batch_first=True, dropout=0.2)
        self.head = nn.Sequential(nn.Linear(hidden, 32), nn.ReLU(), nn.Dropout(0.2),
                                  nn.Linear(32, n_out))

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.head(out[:, -1, :])


class PINNNet(LSTMNet):
    """Same architecture as LSTMNet; trained with the physics loss in `train_torch`."""


class QuantumLayer(nn.Module):
    """Ported from code/model_comparison.py (classical simulation of rotation layers)."""

    def __init__(self, n_qubits, n_layers=3):
        super().__init__()
        self.n_qubits = n_qubits
        self.n_layers = n_layers
        self.thetas = nn.Parameter(torch.randn(n_layers, n_qubits, 3) * 0.1)

    def forward(self, x):
        state = x
        for layer in range(self.n_layers):
            rx = torch.cos(self.thetas[layer, :, 0]) * state + torch.sin(self.thetas[layer, :, 0])
            ry = torch.cos(self.thetas[layer, :, 1]) * rx + torch.sin(self.thetas[layer, :, 1])
            rz = torch.cos(self.thetas[layer, :, 2]) * ry + torch.sin(self.thetas[layer, :, 2])
            shifted = torch.roll(rz, shifts=1, dims=-1)
            state = torch.tanh(rz + shifted)
        return state


class QuantumInspiredNet(nn.Module):
    def __init__(self, lookback, n_features, n_out=3, n_qubits=8, n_qlayers=4):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(lookback * n_features, 32), nn.Tanh(),
                                     nn.Linear(32, n_qubits), nn.Tanh())
        self.quantum = QuantumLayer(n_qubits, n_qlayers)
        self.decoder = nn.Sequential(nn.Linear(n_qubits, 16), nn.ReLU(), nn.Linear(16, n_out))

    def forward(self, x):
        return self.decoder(self.quantum(self.encoder(x.reshape(x.shape[0], -1))))


def physics_penalty(model, xb, physics):
    """Monotonicity of predicted Kp in solar-wind coupling plus a [0, 9] range penalty.

    physics: dict with keys
      lam      weight of the monotonicity term
      idx      feature indices of coupling inputs (e.g. newell, vbs)
      y_mean, y_std  tensors (n_out,) to convert standardized outputs to Kp units
      last     number of most recent time steps constrained (default 3)
    Returns (pred, penalty).
    """
    x = xb.detach().requires_grad_(True)
    pred = model(x)
    last = physics.get("last", 3)
    mono = x.new_zeros(())
    for k in range(pred.shape[1]):
        g = torch.autograd.grad(pred[:, k].sum(), x, create_graph=True)[0]
        g = g[:, -last:, physics["idx"]]
        mono = mono + torch.relu(-g).pow(2).mean()
    kp = pred * physics["y_std"] + physics["y_mean"]
    bounds = (torch.relu(kp - 9).pow(2) + torch.relu(-kp).pow(2)).mean()
    return pred, physics["lam"] * mono + 0.1 * bounds


def _predict(model, X, chunk=8192):
    model.eval()
    outs = []
    with torch.no_grad():
        for i in range(0, len(X), chunk):
            outs.append(model(X[i:i + chunk]))
    return torch.cat(outs)


def predict_torch(model, X, device):
    Xt = torch.as_tensor(X, dtype=torch.float32, device=device)
    return _predict(model, Xt).cpu().numpy()


def train_torch(model, Xtr, Ytr, Xva, Yva, device, seed, epochs=60, patience=8,
                lr=1e-3, batch=512, physics=None, log=print, ckpt_path=None):
    """Train with AdamW; early-stop on validation MSE and restore the best weights.

    Inputs are standardized numpy arrays; tensors are kept on `device`.
    With `ckpt_path`, state is saved after every epoch and training resumes from it.
    """
    set_seed(seed)
    device = torch.device(device)
    model = model.to(device)
    Xtr = torch.as_tensor(Xtr, dtype=torch.float32, device=device)
    Ytr = torch.as_tensor(Ytr, dtype=torch.float32, device=device)
    Xva = torch.as_tensor(Xva, dtype=torch.float32, device=device)
    Yva = torch.as_tensor(Yva, dtype=torch.float32, device=device)
    if physics is not None:
        physics = dict(physics)
        physics["y_mean"] = torch.as_tensor(physics["y_mean"], dtype=torch.float32, device=device)
        physics["y_std"] = torch.as_tensor(physics["y_std"], dtype=torch.float32, device=device)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=3)
    mse = nn.MSELoss()
    gen = torch.Generator(device=device).manual_seed(seed)

    best, best_state, wait = float("inf"), None, 0
    history = {"train": [], "val": [], "epoch_seconds": []}
    start_ep = 0
    if ckpt_path and os.path.exists(ckpt_path):
        ck = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        gen.set_state(ck["gen"].to(gen.get_state().device))
        best, best_state, wait = ck["best"], ck["best_state"], ck["wait"]
        history, start_ep = ck["history"], ck["epoch"] + 1
        if log:
            log(f"    resumed from checkpoint after epoch {start_ep}")
    n = len(Xtr)
    # cuDNN RNN kernels do not support double backward, which the physics term needs.
    cudnn_ok = physics is None
    stop = wait >= patience
    for ep in range(start_ep, epochs):
        if stop:
            break
        t0 = time.time()
        model.train()
        perm = torch.randperm(n, device=device, generator=gen)
        tot = 0.0
        with torch.backends.cudnn.flags(enabled=cudnn_ok and torch.backends.cudnn.enabled):
            for i in range(0, n, batch):
                b = perm[i:i + batch]
                xb, yb = Xtr[b], Ytr[b]
                opt.zero_grad(set_to_none=True)
                if physics is None:
                    pred = model(xb)
                    loss = mse(pred, yb)
                else:
                    pred, pen = physics_penalty(model, xb, physics)
                    loss = mse(pred, yb) + pen
                loss.backward()
                opt.step()
                tot += loss.item() * len(b)
        val = mse(_predict(model, Xva), Yva).item()
        sched.step(val)
        history["train"].append(tot / n)
        history["val"].append(val)
        history["epoch_seconds"].append(time.time() - t0)
        if log:
            log(f"    epoch {ep + 1:3d}  train {tot / n:.4f}  val {val:.4f}  "
                f"({history['epoch_seconds'][-1]:.1f}s)")
        if val < best - 1e-6:
            best, wait = val, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            wait += 1
            stop = wait >= patience
        if ckpt_path:
            tmp = ckpt_path + ".tmp"
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(),
                        "sched": sched.state_dict(), "gen": gen.get_state(), "best": best,
                        "best_state": best_state, "wait": wait, "history": history,
                        "epoch": ep}, tmp)
            os.replace(tmp, ckpt_path)
    if best_state is not None:
        model.load_state_dict(best_state)
    history["best_val"] = best
    history["epochs_run"] = len(history["val"])
    return model, history


# ─── Tabular models (one estimator per horizon) ─────────────────────────────

class PerHorizon:
    def __init__(self, models):
        self.models = models

    def predict(self, X):
        return np.stack([m.predict(X) for m in self.models], axis=1)


def fit_ridge(Xtr, Ytr):
    return PerHorizon([make_pipeline(StandardScaler(), Ridge(alpha=1.0)).fit(Xtr, Ytr[:, k])
                       for k in range(Ytr.shape[1])])


def fit_xgb(Xtr, Ytr, Xva, Yva, seed, n_estimators=2000, n_jobs=None):
    from xgboost import XGBRegressor
    models = []
    for k in range(Ytr.shape[1]):
        m = XGBRegressor(n_estimators=n_estimators, learning_rate=0.05, max_depth=6,
                         subsample=0.8, colsample_bytree=0.8, tree_method="hist",
                         early_stopping_rounds=50, random_state=seed, n_jobs=n_jobs,
                         device="cpu", verbosity=0)
        m.fit(Xtr, Ytr[:, k], eval_set=[(Xva, Yva[:, k])], verbose=False)
        models.append(m)
    return PerHorizon(models)


def fit_rf(Xtr, Ytr, n_estimators=300, seed=0):
    return PerHorizon([
        RandomForestRegressor(n_estimators=n_estimators, max_depth=15, min_samples_leaf=2,
                              max_features="sqrt", n_jobs=-1, random_state=seed)
        .fit(Xtr, Ytr[:, k]) for k in range(Ytr.shape[1])])
