"""Sensitivity to the source and granularity of classification codes (Table 9). M1 and C keep their weights; only
the proximity feature is recomputed from IPC codes (query: application publications A1/A2; candidate: all
publications) or from main groups only. Exploratory.

Input : data/features/*, data/classification.json
Output: results/classification_source.json"""
import json

import numpy as np

from claimrerank import data
from claimrerank.classification import cpc, ipc_document, ipc_query, proximities
from claimrerank.evaluation import field_bootstrap, recall_at
from claimrerank.paths import RESULTS
from claimrerank.ranking import LinearRanker, baseline, score_c


def z(x):
    s = x.std()
    return (x - x.mean()) / s if s > 1e-12 else np.zeros_like(x)


FIELDS = {"F24": "final_f24", "F16K": "final_f16k"}
CODES = data.classification()
FINAL = {f: data.features(n) for f, n in FIELDS.items()}

# check: proximity recomputed from CPC equals the released ninth feature
gap = max(np.abs(z(proximities(cpc(CODES, t["query"]), [cpc(CODES, d) for d in t["docs"]])) - t["F"][:, 8]).max() for f in FIELDS for t in FINAL[f])
print(f"check: recomputed CPC proximity vs feature 9, max difference {gap:.2e}")
assert gap < 1e-4
stats = {}
for f in FIELDS:
    for t in FINAL[f]:
        qi, di = ipc_query(CODES, t["query"]), [ipc_document(CODES, d) for d in t["docs"]]
        t["ipc"] = z(proximities(qi, di))
        t["ipc_main"] = z(proximities(qi, di, True))
        t["cpc_main"] = z(proximities(cpc(CODES, t["query"]), [cpc(CODES, d) for d in t["docs"]], True))
    stats[f] = {"mean_ipc_codes_per_query": float(np.mean([len(ipc_query(CODES, t["query"])) for t in FINAL[f]])),
                "mean_cpc_codes_per_query": float(np.mean([len(cpc(CODES, t["query"])) for t in FINAL[f]]))}
    print(f, {k: round(v, 1) for k, v in stats[f].items()})

m1 = LinearRanker(data.features("train"))


def m1_with(t, col=None):
    F = t["F"].copy()
    if col:
        F[:, 8] = t[col]
    return m1(F)


rs = np.random.RandomState(0)
out = {"codes_per_query": stats}


def report(name, a, b=None):
    b = b or (lambda t: baseline(t["F"]))
    d = {f: np.array([recall_at(t["y"], a(t), t["n_relevant"]) - recall_at(t["y"], b(t), t["n_relevant"]) for t in FINAL[f]]) for f in FIELDS}
    bo = field_bootstrap(d, 5_000, rs)
    mean = float(np.mean([v.mean() for v in d.values()]))
    out[name] = {"mean": mean, "ci95": [float(np.percentile(bo, 2.5)), float(np.percentile(bo, 97.5))], **{f: float(v.mean()) for f, v in d.items()}}
    print(f"{name:40s} {mean:+.4f} [{out[name]['ci95'][0]:+.3f}; {out[name]['ci95'][1]:+.3f}] | " + " | ".join(f"{f} {v.mean():+.4f}" for f, v in d.items()))


report("M1 CPC - baseline", m1_with)
report("M1 IPC - baseline", lambda t: m1_with(t, "ipc"))
report("M1 IPC main group - baseline", lambda t: m1_with(t, "ipc_main"))
report("M1 CPC main group - baseline", lambda t: m1_with(t, "cpc_main"))
report("C CPC - baseline", lambda t: score_c(t["F"]))
report("C IPC - baseline", lambda t: score_c(t["F"], t["ipc"]))
report("C IPC main group - baseline", lambda t: score_c(t["F"], t["ipc_main"]))
report("M1 IPC - M1 CPC", lambda t: m1_with(t, "ipc"), m1_with)
report("C IPC - C CPC", lambda t: score_c(t["F"], t["ipc"]), lambda t: score_c(t["F"]))
report("C CPC main group - baseline", lambda t: score_c(t["F"], t["cpc_main"]))
json.dump(out, open(RESULTS / "classification_source.json", "w"), indent=1)
