"""Download the texts needed to rebuild the features from EPO OPS (requires OPS_KEY / OPS_SECRET):
  * English first claim of every query (data/queries.csv)            -> work/texts/queries.jsonl
  * English description of every pool document (data/pools.csv)      -> work/texts/docs.jsonl
  * optionally (--classification) CPC and IPC codes of queries and pool documents -> work/texts/classification.json
Publication dates and families are taken from data/pools.csv. Responses are cached in work/ops_cache.

Usage: python scripts/01_fetch.py [--limit N] [--classification]"""
import argparse
import csv
import json

from claimrerank import epo
from claimrerank.paths import DATA, TEXTS

ap = argparse.ArgumentParser()
ap.add_argument("--limit", type=int, default=None, help="fetch only the first N queries and N documents (for testing)")
ap.add_argument("--classification", action="store_true")
args = ap.parse_args()
TEXTS.mkdir(parents=True, exist_ok=True)

queries = list(dict.fromkeys(r["query"] for r in csv.DictReader(open(DATA / "queries.csv", encoding="utf-8"))))
docs = {}
for r in csv.DictReader(open(DATA / "pools.csv", encoding="utf-8")):
    docs.setdefault(r["doc"], r)
queries, doc_ids = queries[:args.limit], list(docs)[:args.limit]

missing = []
with open(TEXTS / "queries.jsonl", "w", encoding="utf-8") as f:
    for i, q in enumerate(queries):
        cl = epo.claims(q)
        if not cl:
            missing.append(q)
            continue
        f.write(json.dumps({"query": q, "claim1": cl[0]}, ensure_ascii=False) + "\n")
        if i % 100 == 0:
            print(f"queries {i}/{len(queries)}", flush=True)
with open(TEXTS / "docs.jsonl", "w", encoding="utf-8") as f:
    for i, d in enumerate(doc_ids):
        t = epo.description(d)
        if not t or t[0] != "en":
            missing.append(d)
            continue
        f.write(json.dumps({"doc": d, "pub_date": docs[d]["pub_date"], "family_id": docs[d]["family_id"], "text": t[1]}, ensure_ascii=False) + "\n")
        if i % 500 == 0:
            print(f"documents {i}/{len(doc_ids)}", flush=True)
if args.classification:
    codes = {n: {"cpc": epo.cpc_codes(n), "ipc": epo.ipc_codes_by_kind(n)} for n in queries + doc_ids}
    json.dump(codes, open(TEXTS / "classification.json", "w"), indent=0)
print("done; not available:", len(missing), missing[:10])
