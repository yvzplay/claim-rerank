"""Three-fold cross-validation on the training set (Table 5): out-of-fold predictions with patent families kept
in the same fold; baseline, C, M1 without classification proximity, M1 and gradient boosted trees.

Input : data/features/train.jsonl.gz
Output: results/cross_validation.json"""
import json

import numpy as np
from sklearn.model_selection import GroupKFold

from claimrerank import data
from claimrerank.evaluation import measures
from claimrerank.paths import RESULTS
from claimrerank.ranking import GBDTRanker, LinearRanker, baseline, score_c

TR = data.features("train")
groups = np.array([t["family_id"] for t in TR])
rows = [None] * len(TR)
for a, b in GroupKFold(3).split(TR, groups=groups):
    train = [TR[i] for i in a]
    models = {"M1": LinearRanker(train), "M1_without_classification": LinearRanker(train, range(8)), "GBDT": GBDTRanker(train)}
    for i in b:
        t = TR[i]
        r = {"baseline": measures(t["y"], baseline(t["F"]), t["n_relevant"]), "C": measures(t["y"], score_c(t["F"]), t["n_relevant"])}
        for m, f in models.items():
            r[m] = measures(t["y"], f(t["F"]), t["n_relevant"])
        rows[i] = r

METHODS = ("baseline", "C", "M1_without_classification", "M1", "GBDT")
out = {"queries": len(rows), "means": {m: {k: float(np.mean([r[m][k] for r in rows])) for k in ("r5", "r10", "mrr")} for m in METHODS}, "differences": {}}
for m in METHODS:
    print(f"{m:26s} " + " ".join(f"{k} {out['means'][m][k]:.3f}" for k in ("r5", "r10", "mrr")))
rs = np.random.RandomState(0)
n = len(rows)
for a, b in (("C", "baseline"), ("M1_without_classification", "baseline"), ("M1", "baseline"), ("GBDT", "baseline"), ("M1", "C"), ("GBDT", "C"), ("M1", "M1_without_classification")):
    d = np.array([r[a]["r5"] - r[b]["r5"] for r in rows])
    bs = [d[rs.randint(0, n, n)].mean() for _ in range(10_000)]
    out["differences"][f"{a}-{b}"] = {"r5": float(d.mean()), "ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]}
    print(f"Recall@5 {a} - {b}: {d.mean():+.4f} [{np.percentile(bs, 2.5):+.3f}; {np.percentile(bs, 97.5):+.3f}]")
json.dump({**out, "per_query": rows}, open(RESULTS / "cross_validation.json", "w"), indent=1, default=float)
