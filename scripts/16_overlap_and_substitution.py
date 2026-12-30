"""Two checks on the final queries that need only the released files.

overlap       C and M1 after excluding the queries that are focal patents in the PaECTER training or validation
              data (Section 4.2)
substitution  C and M1 separately for directly cited reference documents and for substituted family members; the
              denominator is the number of the query's reference documents of the respective type (Section 4.3)

Input : data/features/{train,final_f24,final_f16k}.jsonl.gz, data/qrels.csv, results/paecter_overlap.json
Output: results/overlap_and_substitution.json"""
import json

import numpy as np

from claimrerank import data
from claimrerank.evaluation import compare_to_baseline, print_comparison, recall_at
from claimrerank.paths import RESULTS
from claimrerank.ranking import LinearRanker, baseline, score_c

FIELDS = {"F24": "final_f24", "F16K": "final_f16k"}
FINAL = {f: data.features(n) for f, n in FIELDS.items()}
METHODS = {"baseline": baseline, "C": score_c, "M1": LinearRanker(data.features("train"))}
out = {}

overlap = json.load(open(RESULTS / "paecter_overlap.json", encoding="utf-8"))
values = {}
for f, n in FIELDS.items():
    focal = set(overlap[n]["focal_in_paecter_data"])
    kept = [t for t in FINAL[f] if t["query"] not in focal]
    values[f] = {m: np.array([recall_at(t["y"], s(t["F"]), t["n_relevant"]) for t in kept]) for m, s in METHODS.items()}
out["without_paecter_focal_patents"] = compare_to_baseline(values)
print_comparison("Without the focal patents of the PaECTER data", out["without_paecter_focal_patents"])

for kind, flag in (("directly_cited", "0"), ("substituted_family_members", "1")):
    values, pairs = {}, {}
    for f, n in FIELDS.items():
        rel = data.qrels(n)
        values[f], pairs[f] = {m: [] for m in METHODS}, 0
        for t in FINAL[f]:
            docs = {r["doc"] for r in rel[t["query"]] if r["substituted"] == flag}
            if not docs:
                continue
            pairs[f] += len(docs)
            y = np.array([d in docs for d in t["docs"]], dtype=int)
            for m, s in METHODS.items():
                values[f][m].append(recall_at(y, s(t["F"]), len(docs)))
        values[f] = {m: np.array(v) for m, v in values[f].items()}
    out[kind] = {"query_reference_pairs": pairs, **compare_to_baseline(values)}
    print_comparison(f"{kind} ({sum(pairs.values())} pairs)", out[kind])

json.dump(out, open(RESULTS / "overlap_and_substitution.json", "w"), indent=1)
