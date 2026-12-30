"""Descriptive figures quoted in the text of the article (no model training, CPU only):
  * Table 2  - training and final evaluation sets: queries, query-reference pairs, candidate documents,
               coverage of the top 40 candidates (query-averaged Recall@40);
  * Sec. 3.6 - correlations between features among the training candidates;
  * Sec. 4.3 - share of the reference relevant documents among the top 40 candidates that entered the pool as
               references of a final query, and mean publication years of reference documents and other candidates.

Input : data/features/*, data/qrels.csv, data/pools.csv
Output: results/text_statistics.json"""
import json

import numpy as np

from claimrerank import data
from claimrerank.paths import RESULTS

FIELDS = {"F24": "final_f24", "F16K": "final_f16k"}
TRAIN_POOLS = ("train_docs", "earlier_f24", "earlier_f16k_dev")
out = {"table2": {}, "feature_correlations": {}, "pool_entry": {}}

# Table 2
TR = data.features("train")
out["table2"]["train"] = {"queries": len(TR), "candidate_documents": len({r["doc"] for p in TRAIN_POOLS for r in data.pool(p)})}
for f, name in FIELDS.items():
    T = data.features(name)
    out["table2"][f] = {"queries": len(T), "query_reference_pairs": sum(len(v) for v in data.qrels(name).values()),
                        "candidate_documents": len(data.pool(name)),
                        "recall_at_40": float(np.mean([sum(t["y"]) / t["n_relevant"] for t in T]))}
print("Table 2", out["table2"])

# Sec. 3.6: correlations among the training candidates (features before the final scaling)
F = np.concatenate([np.asarray(t["F"]) for t in TR])
for name, (i, j) in {"best_passage_similarity~baseline_rank": (0, 1), "top3_mean~top10_mean": (2, 3),
                     "bm25_score~bm25_rank": (5, 6)}.items():
    out["feature_correlations"][name] = float(np.corrcoef(F[:, i], F[:, j])[0, 1])
print("correlations", {k: round(v, 2) for k, v in out["feature_correlations"].items()})

# Sec. 4.3: how the candidates entered the pool, publication years
for f, name in FIELDS.items():
    P = {r["doc"]: r for r in data.pool(name)}
    T = data.features(name)
    y = np.array([v for t in T for v in t["y"]])
    added = np.array([P[d]["entry"] == "final_reference" for t in T for d in t["docs"]])
    year = np.array([int(P[d]["pub_date"][:4]) for t in T for d in t["docs"]])
    out["pool_entry"][f] = {"references_entered_as_reference": float(added[y == 1].mean()),
                            "mean_year_references": float(year[y == 1].mean()), "mean_year_others": float(year[y == 0].mean())}
    print(f, {k: round(v, 3) for k, v in out["pool_entry"][f].items()})

json.dump(out, open(RESULTS / "text_statistics.json", "w"), indent=1)
