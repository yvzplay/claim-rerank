"""Final evaluation (Tables 6 and 7): baseline, C and M1 on the 300 final queries, prespecified criteria,
Holm ordering, and the post hoc paired sign-flip permutation test.

Input : data/features/{train,final_f24,final_f16k}.jsonl.gz
Output: results/final_evaluation.json (per-query measures and summary), results/permutation_test.json"""
import json

import numpy as np

from claimrerank import data
from claimrerank.evaluation import bootstrap_p, field_bootstrap_each, holm, measures, sign_flip_test
from claimrerank.paths import RESULTS
from claimrerank.ranking import LinearRanker, baseline, score_c

FIELDS = {"F24": "final_f24", "F16K": "final_f16k"}
B = 10_000

m1 = LinearRanker(data.features("train"))
print("M1 coefficients", [round(float(x), 2) for x in m1.coef])
rows = []
for field, name in FIELDS.items():
    for t in data.features(name):
        F = t["F"]
        rows.append({"field": field, "query": t["query"], "coverage40": float(t["y"].sum() / t["n_relevant"]),
                     "baseline": measures(t["y"], baseline(F), t["n_relevant"]),
                     "C": measures(t["y"], score_c(F), t["n_relevant"]),
                     "M1": measures(t["y"], m1(F), t["n_relevant"])})

summary = {"M1_coefficients": [float(x) for x in m1.coef], "M1_training_pairs": m1.n_pairs, "fields": {}, "comparisons": {}}
for field in FIELDS:
    q = [r for r in rows if r["field"] == field]
    summary["fields"][field] = {"queries": len(q), "coverage40": float(np.mean([r["coverage40"] for r in q])),
                                **{m: {k: float(np.mean([r[m][k] for r in q])) for k in ("r5", "r10", "mrr")} for m in ("baseline", "C", "M1")}}
    print(field, {m: round(summary["fields"][field][m]["r5"], 3) for m in ("baseline", "C", "M1")})

rs = np.random.RandomState(0)


def diffs(a, b, k="r5"):
    return {f: np.array([r[a][k] - r[b][k] for r in rows if r["field"] == f]) for f in FIELDS}


boots = {}
for a, b in (("C", "baseline"), ("M1", "baseline"), ("M1", "C")):
    d = diffs(a, b)
    bs = field_bootstrap_each(d, B, rs)
    bo = np.mean([bs[f] for f in FIELDS], axis=0)
    mean = float(np.mean([v.mean() for v in d.values()]))
    res = {"mean_diff": mean, "ci95": [float(np.percentile(bo, 2.5)), float(np.percentile(bo, 97.5))],
           "ci97_5": [float(np.percentile(bo, 1.25)), float(np.percentile(bo, 98.75))], "bootstrap_p": bootstrap_p(bo), "fields": {}}
    for f in FIELDS:
        res["fields"][f] = {"diff": float(d[f].mean()), "ci95": [float(np.percentile(bs[f], 2.5)), float(np.percentile(bs[f], 97.5))],
                            "one_sided_lower95": float(np.percentile(bs[f], 5)),
                            "wins_ties_losses": [int((d[f] > 0).sum()), int((d[f] == 0).sum()), int((d[f] < 0).sum())]}
    for k in ("r10", "mrr"):           # secondary measures (also advance the random state as in the original analysis)
        d2 = diffs(a, b, k)
        field_bootstrap_each(d2, B, rs)
        res[k] = {f: float(d2[f].mean()) for f in FIELDS}
    summary["comparisons"][f"{a}-{b}"] = res
    boots[(a, b)] = (bo, bs)
    print(f"{a} - {b}: {mean:+.4f} [95% {res['ci95'][0]:+.3f}; {res['ci95'][1]:+.3f}] [97.5% {res['ci97_5'][0]:+.3f}; {res['ci97_5'][1]:+.3f}] p~{res['bootstrap_p']:.4f} | "
          + " | ".join(f"{f} {v['diff']:+.4f} [{v['ci95'][0]:+.3f}; {v['ci95'][1]:+.3f}] lower {v['one_sided_lower95']:+.3f} W/T/L {v['wins_ties_losses']}" for f, v in res["fields"].items()))

# prespecified criteria with Holm ordering: the comparison with the smaller p uses the 97.5% interval
conf = sorted((("C", "baseline"), ("M1", "baseline")), key=lambda x: summary["comparisons"][f"{x[0]}-{x[1]}"]["bootstrap_p"])
summary["criteria"] = {}
for i, (a, b) in enumerate(conf):
    c = summary["comparisons"][f"{a}-{b}"]
    lower = c["ci97_5"][0] if i == 0 else c["ci95"][0]
    crit1 = c["mean_diff"] >= 0.040 and lower > 0
    crit2 = all(v["one_sided_lower95"] > -0.030 for v in c["fields"].values())
    summary["criteria"][f"{a}-{b}"] = {"level": "97.5%" if i == 0 else "95%", "lower": lower, "criterion1": crit1, "criterion2": crit2}
    print(f"{a} - {b}: criterion 1 {'met' if crit1 else 'not met'} (lower {lower:+.3f}), criterion 2 {'met' if crit2 else 'not met'}")

# post hoc: paired sign-flip permutation test (not part of the prespecified protocol)
perm = {}
prs = np.random.RandomState(1)
for a, b in (("M1", "baseline"), ("C", "baseline")):
    d = diffs(a, b)
    d = {f: d[f] for f in sorted(d)}          # fields in alphabetical order (F16K, F24), as in the reported test
    obs, count, p = sign_flip_test(d, rs=prs)
    per_field = {f: sign_flip_test({f: v}, rs=prs)[2] for f, v in d.items()}      # descriptive, unadjusted
    perm[f"{a}-{b}"] = {"statistic": obs, "extreme_draws": count, "p": p, "field_p": per_field}
adj = holm({k: v["p"] for k, v in perm.items()})
for k in perm:
    perm[k]["p_holm"] = adj[k]
    print(f"permutation {k}: p = {perm[k]['p']:.6f}, Holm-adjusted {adj[k]:.6f}")

json.dump({"summary": summary, "queries": rows}, open(RESULTS / "final_evaluation.json", "w"), indent=1)
json.dump({"B": 100_000, "seed": 1, "tests": perm}, open(RESULTS / "permutation_test.json", "w"), indent=1)
