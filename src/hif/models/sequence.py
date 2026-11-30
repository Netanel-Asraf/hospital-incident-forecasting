"""Sequence models: they read the raw window (seq__ columns) instead of
hand-made summary features. Same fit/predict interface as the baselines.

Both also get a few STATIC inputs (ward, day of week, holiday, bin of day),
so a gain over logistic regression comes from the sequence, not from
knowing the ward.

Build the table with TaskSpec(seq_len=L).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.preprocessing import StandardScaler

from hif.features import sequence_array
from hif.models.baselines import Model


def _static(df: pd.DataFrame, wards: list[str]) -> np.ndarray:
    w = pd.get_dummies(pd.Categorical(df.ward, categories=wards), dtype=float).to_numpy()
    dow = pd.get_dummies(pd.Categorical(df.dow, categories=range(7)), dtype=float).to_numpy()
    return np.hstack([w, dow, df[["holiday", "bin_of_day"]].to_numpy(float)])


class MiniRocketModel(Model):
    """Random convolution kernels (aeon MiniRocket) + logistic regression."""
    name = "minirocket"

    def __init__(self, seed: int = 0, n_kernels: int = 2000,
                 C_grid=(1e-4, 3e-4, 1e-3, 3e-3, 1e-2), val_frac: float = 0.15):
        self.seed, self.n_kernels, self.C_grid, self.val_frac = seed, n_kernels, C_grid, val_frac

    def _features(self, df):
        X, _ = sequence_array(df)
        return np.hstack([self.rocket.transform(X), _static(df, self.wards)])

    def fit(self, train):
        from aeon.transformations.collection.convolution_based import MiniRocket
        self.wards = sorted(train.ward.unique())
        X, _ = sequence_array(train)
        self.rocket = MiniRocket(n_kernels=self.n_kernels, random_state=self.seed).fit(X)
        F = self._features(train)
        y = train.target.to_numpy()

        # choose C on the LAST part of the training period (time-ordered), then refit on all
        val = (train.time > train.time.quantile(1 - self.val_frac)).to_numpy()
        sc = StandardScaler().fit(F[~val])
        losses = {}
        for C in self.C_grid:
            m = LogisticRegression(C=C, max_iter=3000).fit(sc.transform(F[~val]), y[~val])
            losses[C] = log_loss(y[val], m.predict_proba(sc.transform(F[val]))[:, 1], labels=[0, 1])
        self.C = min(losses, key=losses.get)

        self.scaler = StandardScaler().fit(F)
        self.clf = LogisticRegression(C=self.C, max_iter=3000).fit(self.scaler.transform(F), y)
        return self

    def predict(self, test):
        return self.clf.predict_proba(self.scaler.transform(self._features(test)))[:, 1]


class LSTMModel(Model):
    """Small LSTM over the window; static inputs joined before the output head.

    Early stopping on the LAST 15% of the training period (time-ordered),
    never on a random subset.
    """
    name = "lstm"

    def __init__(self, seed: int = 0, hidden: int = 32, epochs: int = 40, lr: float = 1e-3,
                 batch: int = 128, patience: int = 5, val_frac: float = 0.15):
        self.seed, self.hidden, self.epochs, self.lr = seed, hidden, epochs, lr
        self.batch, self.patience, self.val_frac = batch, patience, val_frac

    def _tensors(self, df):
        import torch
        X, _ = sequence_array(df)
        X = (X - self.mu[None, :, None]) / self.sd[None, :, None]
        S = (_static(df, self.wards) - self.s_mu) / self.s_sd
        return (torch.tensor(X.transpose(0, 2, 1), dtype=torch.float32),     # (n, L, ch)
                torch.tensor(S, dtype=torch.float32))

    def fit(self, train):
        import torch
        from torch import nn

        torch.manual_seed(self.seed)
        torch.set_num_threads(4)
        self.wards = sorted(train.ward.unique())
        X, _ = sequence_array(train)
        self.mu, self.sd = X.mean(axis=(0, 2)), X.std(axis=(0, 2)) + 1e-6
        S = _static(train, self.wards)
        self.s_mu, self.s_sd = S.mean(0), S.std(0) + 1e-6

        cut = train.time.quantile(1 - self.val_frac)
        tr, va = train[train.time <= cut], train[train.time > cut]
        Xt, St = self._tensors(tr)
        Xv, Sv = self._tensors(va)
        yt = torch.tensor(tr.target.to_numpy(), dtype=torch.float32)
        yv = torch.tensor(va.target.to_numpy(), dtype=torch.float32)

        hidden = self.hidden

        class Net(nn.Module):
            def __init__(self, n_ch, n_static):
                super().__init__()
                self.lstm = nn.LSTM(n_ch, hidden, batch_first=True)
                self.head = nn.Sequential(nn.Linear(hidden + n_static, 16), nn.ReLU(), nn.Linear(16, 1))

            def forward(self, x, s):
                _, (h, _) = self.lstm(x)
                return self.head(torch.cat([h[-1], s], dim=1)).squeeze(-1)

        self.net = Net(Xt.shape[2], St.shape[1])
        opt = torch.optim.Adam(self.net.parameters(), lr=self.lr, weight_decay=1e-4)
        loss_fn = nn.BCEWithLogitsLoss()
        g = torch.Generator().manual_seed(self.seed)

        best, best_state, bad = np.inf, None, 0
        for _ in range(self.epochs):
            self.net.train()
            for idx in torch.randperm(len(yt), generator=g).split(self.batch):
                opt.zero_grad()
                loss_fn(self.net(Xt[idx], St[idx]), yt[idx]).backward()
                opt.step()
            self.net.eval()
            with torch.no_grad():
                v = loss_fn(self.net(Xv, Sv), yv).item()
            if v < best - 1e-4:
                best, bad = v, 0
                best_state = {k: t.clone() for k, t in self.net.state_dict().items()}
            else:
                bad += 1
                if bad >= self.patience:
                    break
        self.net.load_state_dict(best_state)
        return self

    def predict(self, test):
        import torch
        X, S = self._tensors(test)
        self.net.eval()
        with torch.no_grad():
            return torch.sigmoid(self.net(X, S)).numpy()
