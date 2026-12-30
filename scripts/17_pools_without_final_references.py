"""Pools without the reference documents added for the final queries (Section 4.4).

The documents that entered a pool only as references of final queries (`entry = final_reference`) are removed from
the original and the enlarged pools; the BM25 index, the top 40 candidates and all features are recomputed, and the
weights of M1 are unchanged. Two summaries: all 300 queries with the original denominators (Recall@5 is zero for
queries without a remaining reference document), and only the queries and reference documents that remain.

Needs work/texts, work/emb and the PaECTER query encoder (steps 01 and 02).
Output: results/pools_without_final_references.json"""
import json

import numpy as np

from claimrerank import data, encoder
from claimrerank.classification import cpc, proximities
from claimrerank.evaluation import compare_to_baseline, print_comparison, recall_at
from claimrerank.paths import RESULTS
from claimrerank.ranking import LinearRanker, baseline, score_c
from claimrerank.retrieval import Pool

FIELDS = {"F24": "final_f24", "F16K": "final_f16k"}
POOLS = {"original": FIELDS, "enlarged": {"F24": "expanded_f24", "F16K": "expanded_f16k"}}
METHODS = {"baseline": baseline, "C": score_c, "M1": LinearRanker(data.features("train"))}
texts, claims, codes = data.doc_texts(), data.query_claims(), data.classification()
queries = {f: data.queries(n) for f, n in FIELDS.items()}
vectors = {f: encoder.encode_queries([claims[q["query"]] for q in Q]) for f, Q in queries.items()}
out = {}

for variant, names in POOLS.items():
    every, present, info = {}, {}, {}
    for f, n in FIELDS.items():
        pool = Pool([names[f]], texts, exclude_entries=("final_reference",))
        rel = data.qrels(n)
        n_relevant = {t["query"]: t["n_relevant"] for t in data.features(n)}
        every[f], present[f] = {m: [] for m in METHODS}, {m: [] for m in METHODS}
        pairs = 0
        for q, qv in zip(queries[f], vectors[f]):
            relevant = {r["doc"] for r in rel[q["query"]] if r["doc"] in pool.index}
            pairs += len(relevant)
            if not relevant:
                for m in METHODS:
                    every[f][m].append(0.0)
                continue
            ps = pool.passage_scores(qv)
            cands = pool.top_k(ps, q["cutoff_date"], q["family_id"])
            docs = [pool.docs[j]["doc"] for j in cands]
            y = np.array([d in relevant for d in docs], dtype=int)
            F = pool.features(ps, pool.bm25(claims[q["query"]]), cands, proximities(cpc(codes, q["query"]), [cpc(codes, d) for d in docs]))
            for m, s in METHODS.items():
                every[f][m].append(recall_at(y, s(F), n_relevant[q["query"]]))
                present[f][m].append(recall_at(y, s(F), len(relevant)))
        every[f] = {m: np.array(v) for m, v in every[f].items()}
        present[f] = {m: np.array(v) for m, v in present[f].items()}
        info[f] = {"pool_size": len(pool.docs), "remaining_pairs": pairs, "queries_with_remaining_reference": len(present[f]["M1"])}
        print(variant, f, info[f], flush=True)
        del pool
    out[variant] = {"info": info, "all_queries": compare_to_baseline(every), "queries_with_remaining_reference": compare_to_baseline(present)}
    print_comparison(f"{variant}: all queries, original denominators", out[variant]["all_queries"])
    print_comparison(f"{variant}: queries with a remaining reference", out[variant]["queries_with_remaining_reference"])

json.dump(out, open(RESULTS / "pools_without_final_references.json", "w"), indent=1)
