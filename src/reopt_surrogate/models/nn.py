"""PyTorch MLP ensemble surrogate (optional dependency: pip install reopt-surrogate[nn])."""
from __future__ import annotations

import numpy as np


def torch_available() -> bool:
    try:
        import torch  # noqa: F401
        return True
    except ImportError:
        return False


class NNEnsemble:
    """K independently-initialised MLPs; predict -> (mean, std) over members. Handles its own standardisation."""

    def __init__(self, n_members: int = 5, hidden: tuple[int, ...] = (128, 128), epochs: int = 300, lr: float = 2e-3,
                 weight_decay: float = 1e-5, batch_size: int = 64, patience: int = 30, seed: int = 0):
        self.n_members, self.hidden, self.epochs, self.lr = n_members, hidden, epochs, lr
        self.weight_decay, self.batch_size, self.patience, self.seed = weight_decay, batch_size, patience, seed
        self.nets: list = []

    def _make(self, d_in: int, d_out: int):
        import torch.nn as nn
        layers, d = [], d_in
        for h in self.hidden:
            layers += [nn.Linear(d, h), nn.SiLU()]
            d = h
        layers.append(nn.Linear(d, d_out))
        return nn.Sequential(*layers)

    def fit(self, X: np.ndarray, Y: np.ndarray, X_val=None, Y_val=None) -> "NNEnsemble":
        import torch
        self.xm, self.xs = X.mean(0), X.std(0) + 1e-8
        self.ym, self.ys = Y.mean(0), Y.std(0) + 1e-8
        Xt = torch.tensor((X - self.xm) / self.xs, dtype=torch.float32)
        Yt = torch.tensor((Y - self.ym) / self.ys, dtype=torch.float32)
        if X_val is not None and len(X_val):
            Xv = torch.tensor((X_val - self.xm) / self.xs, dtype=torch.float32)
            Yv = torch.tensor((Y_val - self.ym) / self.ys, dtype=torch.float32)
        else:
            Xv = Yv = None
        self.nets = []
        for k in range(self.n_members):
            torch.manual_seed(self.seed + k)
            g = torch.Generator().manual_seed(self.seed + k)
            net = self._make(X.shape[1], Y.shape[1])
            opt = torch.optim.AdamW(net.parameters(), lr=self.lr, weight_decay=self.weight_decay)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=self.epochs)
            best, best_state, bad = np.inf, None, 0
            n = len(Xt)
            for _ in range(self.epochs):
                net.train()
                perm = torch.randperm(n, generator=g)
                for i in range(0, n, self.batch_size):
                    b = perm[i:i + self.batch_size]
                    opt.zero_grad()
                    loss = torch.nn.functional.smooth_l1_loss(net(Xt[b]), Yt[b])
                    loss.backward()
                    opt.step()
                sched.step()
                if Xv is not None:
                    net.eval()
                    with torch.no_grad():
                        vl = torch.nn.functional.smooth_l1_loss(net(Xv), Yv).item()
                    if vl < best - 1e-6:
                        best, bad = vl, 0
                        best_state = {kk: v.clone() for kk, v in net.state_dict().items()}
                    else:
                        bad += 1
                        if bad >= self.patience:
                            break
            if best_state is not None:
                net.load_state_dict(best_state)
            net.eval()
            self.nets.append(net)
        return self

    def predict(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        import torch
        Xt = torch.tensor((X - self.xm) / self.xs, dtype=torch.float32)
        with torch.no_grad():
            preds = np.stack([n(Xt).numpy() * self.ys + self.ym for n in self.nets])
        return preds.mean(0), preds.std(0)
