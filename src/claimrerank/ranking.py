"""Rerankers over the 40 baseline candidates.

C  : untrained combination z(best passage similarity) + 0.5 * z(classification proximity).
M1 : linear model trained with the pairwise logistic (RankNet) loss on feature differences of
     relevant-irrelevant candidate pairs; features standardised with training statistics, no intercept, C=1.
GBDT: histogram gradient boosting on the same features (pointwise), used only in cross-validation."""
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

ALL = list(range(9))


def baseline(F):
    return -F[:, 1]


def score_c(F, prox_col=None):
    return F[:, 0] + 0.5 * (F[:, 8] if prox_col is None else prox_col)


class LinearRanker:
    def __init__(self, train, cols=ALL):
        self.cols = list(cols)
        X = np.vstack([t["F"][:, self.cols] for t in train])
        self.scaler = StandardScaler().fit(X)
        D = []
        for t in train:
            Fs = self.scaler.transform(t["F"][:, self.cols])
            D += [Fs[i] - Fs[j] for i in np.where(t["y"] == 1)[0] for j in np.where(t["y"] == 0)[0]]
        D = np.array(D)
        self.n_pairs = len(D)
        self.model = LogisticRegression(C=1.0, fit_intercept=False, max_iter=2000).fit(
            np.vstack([D, -D]), np.r_[np.ones(len(D)), np.zeros(len(D))])
        self.coef = self.model.coef_[0]

    def __call__(self, F):
        return self.scaler.transform(F[:, self.cols]) @ self.coef

    def contributions(self, F):
        return self.scaler.transform(F[:, self.cols]) * self.coef


class GBDTRanker:
    def __init__(self, train):
        X = np.vstack([t["F"] for t in train])
        self.scaler = StandardScaler().fit(X)
        self.model = HistGradientBoostingClassifier(max_depth=3, max_iter=100, learning_rate=.05, random_state=0).fit(
            self.scaler.transform(X), np.concatenate([t["y"] for t in train]))

    def __call__(self, F):
        return self.model.predict_proba(self.scaler.transform(F))[:, 1]


def order(scores):
    return np.argsort(-scores, kind="stable")
