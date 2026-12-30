"""Feature ablation, simple baselines and label permutation (Table 8), plus pool diagnostics (Section 4.3).
Exploratory analyses on the final queries; each ablated model is retrained on the training set.

Input : data/features/{train,final_f24,final_f16k}.jsonl.gz, data/pools.csv
Output: results/ablation.json"""
import json

import numpy as np

from claimrerank import data
from claimrerank.evaluation import field_bootstrap, recall_at
from claimrerank.paths import RESULTS
from claimrerank.ranking import LinearRanker, baseline, score_c

FIELDS = {"F24": "final_f24", "F16K": "final_f16k"}
TR = data.features("train")
FINAL = {f: data.features(n) for f, n in FIELDS.items()}
rs = np.random.RandomState(0)


def report(name, score, show=True):
    d = {f: np.array([recall_at(t["y"], score(t["F"]), t["n_relevant"]) - recall_at(t["y"], baseline(t["F"]), t["n_relevant"]) for t in FINAL[f]]) for f in FIELDS}
    bo = field_bootstrap(d, 5_000, rs)
    mean = float(np.mean([v.mean() for v in d.values()]))
    res = {"mean": mean, "ci95": [float(np.percentile(bo, 2.5)), float(np.percentile(bo, 97.5))], **{f: float(v.mean()) for f, v in d.items()}}
    if show:
        print(f"{name:40s} {mean:+.4f} [{res['ci95'][0]:+.3f}; {res['ci95'][1]:+.3f}] | " + " | ".join(f"{f} {v.mean():+.4f}" for f, v in d.items()))
    return res


out = {"ablation": {}, "simple_baselines": {}}
print("Feature ablation (0 best sim, 1 rank, 2 top3, 3 top10, 4 gap, 5 BM25, 6 BM25 rank, 7 log passages, 8 classification)")
for name, cols in (("M1 (nine features)", range(9)), ("without classification proximity", [0, 1, 2, 3, 4, 5, 6, 7]),
                   ("without passage count", [0, 1, 2, 3, 4, 5, 6, 8]), ("without classification and passage count", [0, 1, 2, 3, 4, 5, 6]),
                   ("without BM25 features", [0, 1, 2, 3, 4, 7, 8]), ("embedding similarity features only", [0, 1, 2, 3, 4]),
                   ("embedding similarity and BM25", [0, 1, 2, 3, 4, 5, 6]), ("classification proximity and baseline rank only", [1, 8])):
    out["ablation"][name] = report(name, LinearRanker(TR, cols))
print("Simple baselines on the same 40 candidates")
for name, f in (("BM25 rank only", lambda F: -F[:, 6]), ("reciprocal rank fusion of PaECTER and BM25 (k=60)", lambda F: 1 / (60 + F[:, 1]) + 1 / (60 + F[:, 6])),
                ("log passage count, longer first", lambda F: F[:, 7]), ("log passage count, shorter first", lambda F: -F[:, 7]), ("C", score_c)):
    out["simple_baselines"][name] = report(name, f)

# pool diagnostics: passage counts, publication years, documents added as references of the final queries
pools = {f: {r["doc"]: r for r in data.pool(n)} for f, n in FIELDS.items()}
out["pool_diagnostics"] = {}
for f in FIELDS:
    T = FINAL[f]
    y = np.concatenate([t["y"] for t in T])
    lp = np.concatenate([t["F"][:, 7] for t in T])
    added = np.array([pools[f][d]["entry"] == "final_reference" for t in T for d in t["docs"]])
    year = np.array([int(pools[f][d]["pub_date"][:4]) for t in T for d in t["docs"]])
    out["pool_diagnostics"][f] = {"mean_log_passages_relevant": float(lp[y == 1].mean()), "mean_log_passages_other": float(lp[y == 0].mean()),
                                  "mean_year_relevant": float(year[y == 1].mean()), "mean_year_other": float(year[y == 0].mean()),
                                  "share_of_top40_added_as_final_reference": float(added.mean()), "share_of_relevant_added_as_final_reference": float(added[y == 1].mean())}
    print(f, {k: round(v, 3) for k, v in out["pool_diagnostics"][f].items()})

print("Label permutation (20 repetitions)")
prs = np.random.RandomState(1)
perm = []
for _ in range(20):
    shuffled = [{**t, "y": prs.permutation(t["y"])} for t in TR]
    perm.append(report("permuted", LinearRanker(shuffled), show=False)["mean"])
out["label_permutation"] = {"mean": float(np.mean(perm)), "min": float(min(perm)), "max": float(max(perm)), "runs": perm}
print(f"permuted-label M1: mean {np.mean(perm):+.4f} (min {min(perm):+.4f}, max {max(perm):+.4f})")
json.dump(out, open(RESULTS / "ablation.json", "w"), indent=1)
