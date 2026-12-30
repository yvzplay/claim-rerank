"""Rank changes of reference documents between the baseline and M1 on the final queries (Tables 11 and 12):
top-5 transitions, rank changes, and the example cases chosen by the rule "rank change closest to the median,
ties broken by the smaller query number" within the groups moved into and out of the top five.

Input : data/features/{train,final_f24,final_f16k}.jsonl.gz, data/qrels.csv
Output: results/rank_changes.json"""
import json

import numpy as np

from claimrerank import data
from claimrerank.paths import RESULTS
from claimrerank.ranking import LinearRanker
from claimrerank.retrieval import FEATURE_NAMES

FIELDS = {"F24": "final_f24", "F16K": "final_f16k"}
m1 = LinearRanker(data.features("train"))
out = {"coefficients": dict(zip(FEATURE_NAMES, map(float, m1.coef))), "scale": dict(zip(FEATURE_NAMES, map(float, m1.scaler.scale_))),
       "mean": dict(zip(FEATURE_NAMES, map(float, m1.scaler.mean_)))}
moved_in, moved_out = [], []
for f, name in FIELDS.items():
    T = data.features(name)
    rel = sum(len(v) for v in data.qrels(name).values())
    cases = []
    for t in T:
        s = m1(t["F"])
        rank = np.empty(40, int)
        rank[np.argsort(-s, kind="stable")] = np.arange(1, 41)
        contrib = m1.contributions(t["F"])
        for i in np.where(t["y"] == 1)[0]:
            cases.append({"field": f, "query": t["query"], "doc": t["docs"][i], "baseline_rank": int(t["F"][i, 1]), "m1_rank": int(rank[i]),
                          "features": {a: round(float(v), 2) for a, v in zip(FEATURE_NAMES, t["F"][i])},
                          "contributions": {a: round(float(v), 2) for a, v in zip(FEATURE_NAMES, contrib[i])}})
    b = np.array([c["baseline_rank"] for c in cases])
    m = np.array([c["m1_rank"] for c in cases])
    d = b - m
    out[f] = {"relations": rel, "in_top40": len(cases), "top5_both": int(((b <= 5) & (m <= 5)).sum()), "top5_baseline_only": int(((b <= 5) & (m > 5)).sum()),
              "top5_m1_only": int(((b > 5) & (m <= 5)).sum()), "top5_neither": int(((b > 5) & (m > 5)).sum()), "not_in_top40": rel - len(cases),
              "rank_up": int((d > 0).sum()), "rank_same": int((d == 0).sum()), "rank_down": int((d < 0).sum())}
    print(f, out[f])
    moved_in += [c for c in cases if c["baseline_rank"] > 5 and c["m1_rank"] <= 5]
    moved_out += [c for c in cases if c["baseline_rank"] <= 5 and c["m1_rank"] > 5]


def example(group, sign):
    ch = np.array([sign * (c["baseline_rank"] - c["m1_rank"]) for c in group])
    med = float(np.median(ch))
    best = min(range(len(group)), key=lambda i: (abs(ch[i] - med), group[i]["query"]))
    return {"median_change": med, "case": group[best]}


out["examples"] = {"moved_into_top5": {"n": len(moved_in), **example(moved_in, 1)}, "moved_out_of_top5": {"n": len(moved_out), **example(moved_out, -1)}}
for k, v in out["examples"].items():
    c = v["case"]
    print(k, "n", v["n"], "median", v["median_change"], c["query"], c["doc"], c["baseline_rank"], "->", c["m1_rank"])
json.dump(out, open(RESULTS / "rank_changes.json", "w"), indent=1)
