import numpy as np
import torch
import torch.nn as nn

from kp_benchmark.models import (LSTMNet, PINNNet, QuantumInspiredNet, fit_rf, fit_ridge,
                                 fit_xgb, physics_penalty, predict_torch, set_seed,
                                 train_torch)

N, T, F = 400, 24, 6


def _data(seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(N, T, F)).astype(np.float32)
    Y = np.stack([X[:, -1, 0] + 0.1 * k for k in range(3)], axis=1).astype(np.float32)
    return X[:300], Y[:300], X[300:], Y[300:]


def test_neural_models_train_and_predict():
    Xtr, Ytr, Xva, Yva = _data()
    physics = {"lam": 1.0, "idx": [0, 1], "y_mean": np.zeros(3), "y_std": np.ones(3)}
    for name, net, phys in [("lstm", LSTMNet(F), None), ("pinn", PINNNet(F), physics),
                            ("qi", QuantumInspiredNet(T, F), None)]:
        set_seed(0)
        model, hist = train_torch(net, Xtr, Ytr, Xva, Yva, "cpu", seed=0, epochs=2,
                                  physics=phys, log=None)
        p = predict_torch(model, Xva, "cpu")
        assert p.shape == (len(Xva), 3), name
        assert np.isfinite(p).all(), name
        assert hist["epochs_run"] == 2


def test_tabular_models_shapes():
    Xtr, Ytr, Xva, Yva = _data()
    Xtr2, Xva2 = Xtr[:, -1, :], Xva[:, -1, :]
    for m in [fit_ridge(Xtr2, Ytr), fit_rf(Xtr2, Ytr, n_estimators=5),
              fit_xgb(Xtr2, Ytr, Xva2, Yva, seed=0, n_estimators=10)]:
        p = m.predict(Xva2)
        assert p.shape == (len(Xva2), 3)
        assert np.isfinite(p).all()


class _MonotoneLinear(nn.Module):
    def __init__(self):
        super().__init__()
        self.lin = nn.Linear(F, 3)
        with torch.no_grad():
            self.lin.weight.fill_(0.01)
            self.lin.bias.zero_()

    def forward(self, x):
        return self.lin(x[:, -1, :])


def test_physics_penalty_zero_for_monotone_model():
    x = torch.rand(32, T, F)
    physics = {"lam": 10.0, "idx": [0, 1], "y_mean": torch.full((3,), 4.0),
               "y_std": torch.ones(3)}
    _, pen = physics_penalty(_MonotoneLinear(), x, physics)
    assert pen.item() == 0.0


def test_physics_penalty_positive_for_decreasing_model():
    m = _MonotoneLinear()
    with torch.no_grad():
        m.lin.weight.fill_(-0.01)
    x = torch.rand(32, T, F)
    physics = {"lam": 10.0, "idx": [0, 1], "y_mean": torch.full((3,), 4.0),
               "y_std": torch.ones(3)}
    _, pen = physics_penalty(m, x, physics)
    assert pen.item() > 0.0
