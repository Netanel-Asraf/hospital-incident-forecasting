"""The baseline ladder. Every model has the same tiny interface:

    model.fit(train_table) -> self
    model.predict(test_table) -> np.ndarray of probabilities

Models receive the full feature table and pick their own columns, so the
harness treats them all the same.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from hif.features import feature_columns


class Model:
    name = "model"

    def fit(self, train: pd.DataFrame) -> "Model":
        return self

    def predict(self, test: pd.DataFrame) -> np.ndarray:
        raise NotImplementedError


class Constant(Model):
    """The floor: overall training rate for every row."""
    name = "constant"

    def fit(self, train):
        self.rate = train.target.mean()
        return self

    def predict(self, test):
        return np.full(len(test), self.rate)


class Persistence(Model):
    """'There was an incident in the previous bin' (with ward rate breaking ties)."""
    name = "persistence"

    def fit(self, train):
        self.ward = WardRate().fit(train)
        return self

    def predict(self, test):
        return (test.inc_lag1 > 0).to_numpy(float) + 1e-3 * self.ward.predict(test)


class WardRate(Model):
    """Training-set rate per ward (and per bin-of-day if bins are sub-daily)."""
    name = "ward_rate"

    def fit(self, train):
        self.keys = ["ward", "bin_of_day"]
        self.rates = train.groupby(self.keys).target.mean()
        self.default = train.target.mean()
        return self

    def predict(self, test):
        idx = pd.MultiIndex.from_frame(test[self.keys])
        return self.rates.reindex(idx).fillna(self.default).to_numpy()


class Logistic(Model):
    name = "logistic"

    def __init__(self, C: float = 1.0):
        self.C = C

    def _X(self, df):
        X = df[feature_columns(df)].astype(float)
        X = X.drop(columns=["ward_code"])
        wards = pd.get_dummies(df.ward, prefix="w").reindex(columns=self.ward_cols, fill_value=0)
        return pd.concat([X, wards.astype(float)], axis=1)

    def fit(self, train):
        self.ward_cols = [f"w_{w}" for w in sorted(train.ward.unique())]
        self.clf = make_pipeline(StandardScaler(), LogisticRegression(C=self.C, max_iter=3000))
        self.clf.fit(self._X(train), train.target)
        return self

    def predict(self, test):
        return self.clf.predict_proba(self._X(test))[:, 1]


class GradientBoosting(Model):
    name = "gbm"

    def __init__(self, seed: int = 0, **params):
        self.params = dict(max_depth=3, learning_rate=0.05, max_iter=200,
                           l2_regularization=1.0, random_state=seed) | params

    def fit(self, train):
        self.cols = feature_columns(train)
        cat = [c == "ward_code" for c in self.cols]
        self.clf = HistGradientBoostingClassifier(categorical_features=cat, **self.params)
        self.clf.fit(train[self.cols].astype(float), train.target)
        return self

    def predict(self, test):
        return self.clf.predict_proba(test[self.cols].astype(float))[:, 1]


def ladder(seed: int = 0) -> list[Model]:
    return [Constant(), Persistence(), WardRate(), Logistic(), GradientBoosting(seed=seed)]


def full_ladder(seed: int = 0) -> list[Model]:
    """Baselines + sequence models. Needs a table built with TaskSpec(seq_len>0)."""
    from hif.models.sequence import LSTMModel, MiniRocketModel
    return ladder(seed) + [MiniRocketModel(seed=seed), LSTMModel(seed=seed)]
