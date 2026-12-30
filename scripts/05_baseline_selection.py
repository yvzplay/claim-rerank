"""Baseline selection on the earlier-stage evaluation set (Table 4): PaECTER best passage, passage-level BM25,
full-text BM25, passage BM25 with k1=0.9, b=0.4, and reciprocal rank fusion of PaECTER and passage BM25 (k=60).
Requires work/texts and work/emb (scripts 01-02) and results/paecter_overlap.json (script 04).

Output: results/baseline_selection.json"""
import json

import numpy as np

from claimrerank import data, encoder
from claimrerank.paths import RESULTS
from claimrerank.retrieval import BM25, Pool

SETS = {"F24": ("earlier_f24", "earlier_f24"), "F16K": ("earlier_f16k", "earlier_f16k")}
METHODS = ("BM25_passage", "BM25_full_text", "BM25_passage_k0.9_b0.4", "PaECTER", "RRF")
texts, claims = data.doc_texts(), data.query_claims()
overlap = json.load(open(RESULTS / "paecter_overlap.json"))


def rrf(*scores):
    s = np.zeros(len(scores[0]))
    for x in scores:
        o = np.argsort(-x)
        r = np.empty_like(o)
        r[o] = np.arange(len(o))
        s += 1 / (61 + r)
    return s


ranks = {}
for field, (set_name, pool_name) in SETS.items():
    pool = Pool([pool_name], texts)
    full = BM25([texts[d["doc"]]["text"] for d in pool.docs])
    rel = data.qrels(set_name)
    ranks[field] = {}
    for q in data.queries(set_name):
        relevant = [pool.index[r["doc"]] for r in rel.get(q["query"], []) if r["doc"] in pool.index]
        if not relevant:
            continue
        claim = claims[q["query"]]
        allowed = pool.allowed(q["cutoff_date"], q["family_id"])
        qv = encoder.encode([claim], max_length=512, batch_size=1)[0]
        S = {"BM25_passage": pool.doc_max(pool.bm25(claim)), "BM25_full_text": full.score(claim),
             "BM25_passage_k0.9_b0.4": pool.doc_max(pool.bm25_index.score(claim, .9, .4)), "PaECTER": pool.doc_max(pool.passage_scores(qv))}
        mask = lambda v: np.where(allowed, v.astype(np.float64), -1e18)
        S["RRF"] = rrf(mask(S["PaECTER"]), mask(S["BM25_passage"]))
        r = {}
        for m, v in S.items():
            o = list(np.argsort(-np.where(allowed, v, -1e18)))
            r[m] = [o.index(i) + 1 for i in relevant]
        ranks[field][q["query"]] = r
    del pool

r5 = lambda rk: float(np.mean([x <= 5 for x in rk]))
out = {"recall_at_5": {}, "differences": {}}
for field in SETS:
    R = ranks[field]
    out["recall_at_5"][field] = {"queries": len(R), **{m: float(np.mean([r5(r[m]) for r in R.values()])) for m in METHODS}}
    print(field, {k: round(v, 3) if isinstance(v, float) else v for k, v in out["recall_at_5"][field].items()})

# PaECTER - passage BM25 per field, all queries and without PaECTER focal patents (5,000 resamples each)
diff = lambda R, b, keep=None: np.array([r5(r["PaECTER"]) - r5(r[b]) for q, r in R.items() if keep is None or keep(q)])
for field, (set_name, _) in SETS.items():
    rs = np.random.RandomState(0)
    d = diff(ranks[field], "BM25_passage")
    bs = [d[rs.randint(0, len(d), len(d))].mean() for _ in range(5_000)]
    focal = overlap[set_name]["focal_in_paecter_data"]
    rs = np.random.RandomState(0)
    d2 = diff(ranks[field], "BM25_passage", lambda q: q not in focal)
    bs2 = [d2[rs.randint(0, len(d2), len(d2))].mean() for _ in range(5_000)]
    out["differences"][field] = {"PaECTER-BM25_passage": {"diff": float(d.mean()), "ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]},
                                 "without_focal": {"queries": len(d2), "diff": float(d2.mean()), "ci95": [float(np.percentile(bs2, 2.5)), float(np.percentile(bs2, 97.5))]}}
    print(field, out["differences"][field])

# PaECTER - full-text BM25, both fields, equal weights, resampling within fields (post hoc)
G = {f: diff(ranks[f], "BM25_full_text") for f in SETS}
rs = np.random.RandomState(0)
bo = np.mean([[v[rs.randint(0, len(v), len(v))].mean() for _ in range(5_000)] for v in G.values()], axis=0)
out["PaECTER-BM25_full_text"] = {"diff": float(np.mean([v.mean() for v in G.values()])), "ci95": [float(np.percentile(bo, 2.5)), float(np.percentile(bo, 97.5))]}
print("PaECTER - full-text BM25", out["PaECTER-BM25_full_text"])
json.dump({**out, "ranks": ranks}, open(RESULTS / "baseline_selection.json", "w"), indent=1)
