"""Single prespecified measurement of C on the earlier-stage evaluation set (Sec. 4.1): 119 queries (F24B/C 59,
F16K 60), before the final evaluation set was built. C = z(best passage similarity) + 0.5 * z(classification code
proximity) over the PaECTER top 40; per-field Recall@5 differences with 95% query-resampling intervals
(10,000 resamples) and the two-field mean.

Requires work/texts and work/emb (scripts 01-02); a GPU is recommended for the query embeddings.
Output: results/earlier_stage_c.json"""
import json

import numpy as np

from claimrerank import data, encoder
from claimrerank.classification import cpc, proximities
from claimrerank.paths import RESULTS
from claimrerank.retrieval import Pool, zscore

SETS = {"F24": "earlier_f24", "F16K": "earlier_f16k"}
texts, claims, codes = data.doc_texts(), data.query_claims(), data.classification()


def recall5(order, docs, relevant):
    top = {docs[i] for i in order[:5]}
    return float(np.mean([r in top for r in relevant]))


diffs, out = {}, {"fields": {}}
for field, name in SETS.items():
    pool = Pool([name], texts)
    names = [d["doc"] for d in pool.docs]
    rel = data.qrels(name)
    rows = []
    for q in data.queries(name):
        relevant = [r["doc"] for r in rel.get(q["query"], []) if r["doc"] in pool.index]
        if not relevant:
            continue
        qv = encoder.encode([claims[q["query"]]], max_length=512, batch_size=1)[0]
        best = pool.doc_max(pool.passage_scores(qv))
        top = np.argsort(-np.where(pool.allowed(q["cutoff_date"], q["family_id"]), best, -1e18), kind="stable")[:40]
        prox = proximities(cpc(codes, q["query"]), [cpc(codes, names[i]) for i in top])
        s = zscore(best[top].astype(np.float64)) + 0.5 * zscore(prox)
        reranked = top[np.argsort(-s, kind="stable")]
        rows.append({"query": q["query"], "baseline": recall5(top, names, relevant), "C": recall5(reranked, names, relevant)})
    diffs[field] = np.array([r["C"] - r["baseline"] for r in rows])
    out["fields"][field] = {"queries": len(rows), "baseline_r5": float(np.mean([r["baseline"] for r in rows])),
                            "C_r5": float(np.mean([r["C"] for r in rows]))}
    del pool

rs = np.random.RandomState(0)
for field, d in diffs.items():
    bs = [d[rs.randint(0, len(d), len(d))].mean() for _ in range(10_000)]
    out["fields"][field].update({"diff": float(d.mean()), "ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]})
    print(field, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in out["fields"][field].items()})
out["two_field_mean_diff"] = float(np.mean([d.mean() for d in diffs.values()]))
print("two-field mean", round(out["two_field_mean_diff"], 3))
json.dump(out, open(RESULTS / "earlier_stage_c.json", "w"), indent=1)
