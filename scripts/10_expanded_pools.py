"""Enlarged candidate pools (Table 10): the same queries, weights unchanged, with pools enlarged by label-independent
EP documents of the same subclasses (2008-2022). Added documents are treated as non-relevant. Exploratory.

Input : data/features/{train,final_*,expanded_*}.jsonl.gz
Output: results/expanded_pools.json"""
import json

import numpy as np

from claimrerank import data
from claimrerank.evaluation import field_bootstrap, recall_at
from claimrerank.paths import RESULTS
from claimrerank.ranking import LinearRanker, baseline, score_c

FIELDS = {"F24": ("final_f24", "expanded_f24"), "F16K": ("final_f16k", "expanded_f16k")}
m1 = LinearRanker(data.features("train"))
SCORES = {"baseline": baseline, "C": score_c, "M1": m1}
rs = np.random.RandomState(0)
out = {}
for version, ix in (("original pools", 0), ("enlarged pools", 1)):
    sets = {f: data.features(v[ix]) for f, v in FIELDS.items()}
    o = out[version] = {}
    for f in FIELDS:
        T = sets[f]
        o[f] = {"queries": len(T), "pool_size": len(data.pool(FIELDS[f][ix])), "coverage40": float(np.mean([t["y"].sum() / t["n_relevant"] for t in T])),
                **{f"{m}_R@{k}": float(np.mean([recall_at(t["y"], s(t["F"]), t["n_relevant"], k) for t in T])) for m, s in SCORES.items() for k in (5, 10)}}
        if ix:
            orig = {t["query"]: set(t["docs"]) for t in data.features(FIELDS[f][0])}
            o[f]["share_new_in_top40"] = float(np.mean([len(set(t["docs"]) - orig[t["query"]]) / 40 for t in T]))
        print(version, f, {k: round(v, 3) if isinstance(v, float) else v for k, v in o[f].items()})
    for m in ("C", "M1"):
        d = {f: np.array([recall_at(t["y"], SCORES[m](t["F"]), t["n_relevant"]) - recall_at(t["y"], baseline(t["F"]), t["n_relevant"]) for t in sets[f]]) for f in FIELDS}
        bo = field_bootstrap(d, 5_000, rs)
        mean = float(np.mean([v.mean() for v in d.values()]))
        o[f"{m} - baseline"] = {"mean": mean, "ci95": [float(np.percentile(bo, 2.5)), float(np.percentile(bo, 97.5))],
                                **{f: {"diff": float(v.mean()), "wins_ties_losses": [int((v > 0).sum()), int((v == 0).sum()), int((v < 0).sum())]} for f, v in d.items()}}
        print(f"  {m} - baseline {mean:+.4f} [{o[f'{m} - baseline']['ci95'][0]:+.3f}; {o[f'{m} - baseline']['ci95'][1]:+.3f}]",
              {f: (round(v["diff"], 4), v["wins_ties_losses"]) for f, v in o[f"{m} - baseline"].items() if f in FIELDS})
json.dump(out, open(RESULTS / "expanded_pools.json", "w"), indent=1)
