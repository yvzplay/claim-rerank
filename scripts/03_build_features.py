"""Baseline retrieval and the nine reranking features.

For each query the pool documents published before its cutoff date (priority date, or filing date if none) and
outside its patent family are ranked by best-passage cosine similarity to the PaECTER embedding of the first
claim; the top 40 are kept and described by the nine features (claimrerank.retrieval).

Sets and pools:
  train          queries of set "train", pool = train_docs + earlier_f24 + earlier_f16k_dev; only queries with at
                 least one relevant document among their top 40 are kept (744 of 866)
  final_f24      set final_f24,  pool final_f24       expanded_f24   set final_f24,  pool expanded_f24
  final_f16k     set final_f16k, pool final_f16k      expanded_f16k  set final_f16k, pool expanded_f16k

Output: work/features/<name>.jsonl.gz (same format as data/features). Usage: python scripts/03_build_features.py [name ...]"""
import gzip
import json
import sys

import numpy as np

from claimrerank import data, encoder
from claimrerank.classification import cpc, proximities
from claimrerank.paths import WORK
from claimrerank.retrieval import Pool

BUILD = {"train": ("train", ["train_docs", "earlier_f24", "earlier_f16k_dev"]),
         "final_f24": ("final_f24", ["final_f24"]), "final_f16k": ("final_f16k", ["final_f16k"]),
         "expanded_f24": ("final_f24", ["expanded_f24"]), "expanded_f16k": ("final_f16k", ["expanded_f16k"])}
OUT = WORK / "features"
OUT.mkdir(parents=True, exist_ok=True)
texts, claims, codes = data.doc_texts(), data.query_claims(), data.classification()

for name in sys.argv[1:] or list(BUILD):
    set_name, pools = BUILD[name]
    pool = Pool(pools, texts)
    Q = data.queries(set_name)
    rel = data.qrels(set_name)
    qv = encoder.encode_queries([claims[q["query"]] for q in Q])
    rows = []
    for i, q in enumerate(Q):
        relevant = {r["doc"] for r in rel.get(q["query"], []) if r["doc"] in pool.index}
        if not relevant:
            continue
        ps = pool.passage_scores(qv[i])
        cands = pool.top_k(ps, q["cutoff_date"], q["family_id"])
        docs = [pool.docs[j]["doc"] for j in cands]
        y = np.array([d in relevant for d in docs], dtype=int)
        if set_name == "train" and y.sum() == 0:
            continue
        prox = proximities(cpc(codes, q["query"]), [cpc(codes, d) for d in docs])
        F = pool.features(ps, pool.bm25(claims[q["query"]]), cands, prox)
        rows.append({"query": q["query"], "family_id": q["family_id"], "docs": docs, "labels": y.tolist(), "n_relevant": len(relevant), "features": F.tolist()})
    with gzip.open(OUT / f"{name}.jsonl.gz", "wt", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(name, "queries", len(rows), "| baseline Recall@5", round(float(np.mean([sum(r["labels"][:5]) / r["n_relevant"] for r in rows])), 3), flush=True)
    del pool
