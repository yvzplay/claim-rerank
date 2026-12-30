"""Descriptive diagnostics on the final queries:
  * Table 1  - disjointness of training and final sets and candidate document overlap;
  * Sec. 4.3 - ROC-AUC among candidates that entered the pool as references of final queries;
  * Sec. 4.3 - candidates sharing no classification code with the query, percentile position of reference
               documents by classification proximity, codes per query.

Input : data/features/*, data/queries.csv, data/pools.csv, data/classification.json
Output: results/diagnostics.json"""
import json

import numpy as np

from claimrerank import data
from claimrerank.classification import cpc, proximities
from claimrerank.evaluation import auc, recall_at
from claimrerank.paths import RESULTS
from claimrerank.ranking import LinearRanker, baseline, score_c

FIELDS = {"F24": "final_f24", "F16K": "final_f16k"}
TR = data.features("train")
CODES = data.classification()
m1 = LinearRanker(TR)
out = {"overlap": {}, "auc_added_references": {}, "classification_sharing": {}}

tr_q = {t["query"] for t in TR}
tr_fam = {t["family_id"] for t in TR}
tr_cand = {d for t in TR for d in t["docs"]}
tr_pos = {d for t in TR for d, y in zip(t["docs"], t["y"]) if y == 1}
for f, name in FIELDS.items():
    T = data.features(name)
    fam = {q["query"]: q["family_id"] for q in data.queries(name)}
    cand = {d for t in T for d in t["docs"]}
    ref = {d for t in T for d, y in zip(t["docs"], t["y"]) if y == 1}
    out["overlap"][f] = {"queries": len(T), "queries_in_training": len({t["query"] for t in T} & tr_q),
                         "families_in_training": len({fam[t["query"]] for t in T} & tr_fam),
                         "unique_top40_candidates": len(cand), "candidates_seen_as_training_candidates": len(cand & tr_cand),
                         "unique_top40_references": len(ref), "references_seen_as_training_candidates": len(ref & tr_cand),
                         "references_relevant_to_a_training_query": len(ref & tr_pos)}
    print("Table 1", f, out["overlap"][f])

    # ROC-AUC among candidates added to the pool as references of final queries
    entry = {r["doc"]: r["entry"] for r in data.pool(name)}
    A = {"baseline": [], "C": [], "M1": []}
    for t in T:
        added = np.array([entry[d] == "final_reference" for d in t["docs"]])
        y = t["y"][added]
        if y.sum() == 0 or (y == 0).sum() == 0:
            continue
        for m, s in (("baseline", baseline(t["F"])), ("C", score_c(t["F"])), ("M1", m1(t["F"]))):
            A[m].append(auc(s[added], y))
    out["auc_added_references"][f] = {"queries": len(A["M1"]), **{m: float(np.mean(v)) for m, v in A.items()}}
    print("ROC-AUC", f, {k: round(v, 3) for k, v in out["auc_added_references"][f].items()})

    # classification code sharing
    zero, pct, nq = [], [], []
    for t in T:
        q = cpc(CODES, t["query"])
        nq.append(len(q))
        v = proximities(q, [cpc(CODES, d) for d in t["docs"]])
        zero.append((v == 0).mean())
        pct += [(v < v[i]).mean() + .5 * (v == v[i]).mean() for i in np.where(t["y"] == 1)[0]]
    base = np.mean([recall_at(t["y"], baseline(t["F"]), t["n_relevant"]) for t in T])
    out["classification_sharing"][f] = {"share_candidates_without_shared_code": float(np.mean(zero)), "reference_percentile": float(np.mean(pct)),
                                        "cpc_codes_per_query": float(np.mean(nq)), "baseline_r5": float(base)}
    print("codes", f, {k: round(v, 3) for k, v in out["classification_sharing"][f].items()})
json.dump(out, open(RESULTS / "diagnostics.json", "w"), indent=1)
