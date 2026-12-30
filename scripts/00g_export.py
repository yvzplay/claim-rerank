"""Dataset construction, step g: write the rebuilt lists in the format of data/queries.csv, data/qrels.csv and
data/pools.csv to work/build/{queries,qrels,pools}.csv (the released files in data/ are not touched)."""
import csv

from claimrerank import build
from claimrerank.paths import BUILD

SETS = ("train", "earlier_f24", "earlier_f16k", "final_f24", "final_f16k")
POOLS = ("train_docs", "earlier_f24", "earlier_f16k_dev", "earlier_f16k", "final_f24", "final_f16k", "expanded_f24", "expanded_f16k")
BASE = {"final_f24": "earlier_f24", "final_f16k": "earlier_f16k", "expanded_f24": "earlier_f24", "expanded_f16k": "earlier_f16k"}

queries, qrels = [], []
for name in SETS:
    for q in build.load(f"sets/{name}")["queries"]:
        if name != "train" and q["split"] != "evaluation":
            continue
        queries.append({"set": name, "query": q["no"], "family_id": q["family"], "cutoff_date": q["cutoff"], "subclass": q["subclass"]})
        if name == "train":
            for p in q["pos"]:
                qrels.append({"set": name, "query": q["no"], "doc": p["doc"], "category": "".join(p["categories"]),
                              "cited_as": p["doc"], "substituted": 0})
            continue
        cats = {}
        for g in q["gold"]:
            cats.setdefault(g["doc"], (set(), g["cited"]))[0].update(g["categories"])
        for d in q["claim1_gold"]:
            c, cited = cats[d]
            qrels.append({"set": name, "query": q["no"], "doc": d, "category": "".join(sorted(c)), "cited_as": cited,
                          "substituted": int(cited != d)})

pools = []
for name in POOLS:
    rows = build.load("sets/train" if name == "train_docs" else f"sets/{name}")["pool"]
    base = {r["doc"] for r in build.load(f"sets/{BASE[name]}")["pool"]} if name in BASE else None
    for r in rows:
        entry = "expansion" if r["entry"] == "expansion" else ("final_reference" if base is not None and r["doc"] not in base else "base")
        pools.append({"pool": name, "doc": r["doc"], "pub_date": r["pub_date"], "family_id": r["family"],
                      "subclass": r["subclass"], "entry": entry})

for fname, rows in (("queries.csv", queries), ("qrels.csv", qrels), ("pools.csv", pools)):
    with open(BUILD / fname, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    build.log(fname, len(rows))
