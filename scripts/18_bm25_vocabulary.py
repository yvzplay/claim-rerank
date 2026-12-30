"""BM25 vocabulary check (Section 4.3): terms occurring in only one passage are retained.

The BM25 features of the training and final sets are recomputed with min_df = 1, M1 is retrained with the same
settings and compared with the baseline.

Needs work/texts, work/emb and the PaECTER query encoder (steps 01 and 02).
Output: results/bm25_vocabulary.json"""
import json

import numpy as np

from claimrerank import data, encoder
from claimrerank.classification import cpc, proximities
from claimrerank.evaluation import compare_to_baseline, print_comparison, recall_at
from claimrerank.paths import RESULTS
from claimrerank.ranking import LinearRanker, baseline, score_c
from claimrerank.retrieval import Pool

FIELDS = {"F24": "final_f24", "F16K": "final_f16k"}
POOLS = {"train": ["train_docs", "earlier_f24", "earlier_f16k_dev"], "final_f24": ["final_f24"], "final_f16k": ["final_f16k"]}
texts, claims, codes = data.doc_texts(), data.query_claims(), data.classification()
tables = {}
for name, pools in POOLS.items():
    pool = Pool(pools, texts, min_df=1)
    rel = data.qrels(name)
    Q = data.queries(name)
    rows = []
    for q, qv in zip(Q, encoder.encode_queries([claims[q["query"]] for q in Q])):
        relevant = {r["doc"] for r in rel.get(q["query"], []) if r["doc"] in pool.index}
        if not relevant:
            continue
        ps = pool.passage_scores(qv)
        cands = pool.top_k(ps, q["cutoff_date"], q["family_id"])
        docs = [pool.docs[j]["doc"] for j in cands]
        y = np.array([d in relevant for d in docs], dtype=int)
        if name == "train" and y.sum() == 0:
            continue
        F = pool.features(ps, pool.bm25(claims[q["query"]]), cands, proximities(cpc(codes, q["query"]), [cpc(codes, d) for d in docs]))
        rows.append({"F": F, "y": y, "n_relevant": len(relevant)})
    tables[name] = rows
    print(name, len(rows), "queries", flush=True)
    del pool

m1 = LinearRanker(tables["train"])
methods = {"baseline": baseline, "C": score_c, "M1": m1}
values = {f: {m: np.array([recall_at(t["y"], s(t["F"]), t["n_relevant"]) for t in tables[n]]) for m, s in methods.items()} for f, n in FIELDS.items()}
out = {"M1_coefficients": [float(x) for x in m1.coef], **compare_to_baseline(values)}
print_comparison("BM25 with terms occurring in a single passage", out)
json.dump(out, open(RESULTS / "bm25_vocabulary.json", "w"), indent=1)
