"""Loading the released data files: queries, relevance judgements, pools, classification codes and feature tables."""
import csv
import gzip
import json

import numpy as np

from .paths import DATA, FEATURES, TEXTS

SETS = ("train", "earlier_f24", "earlier_f16k", "final_f24", "final_f16k")
FIELDS = {"F24": "F24B/C", "F16K": "F16K"}


def _csv(name):
    with open(DATA / name, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def queries(set_name):
    """Queries of one set, in file order: [{query, family_id, cutoff_date, subclass}]."""
    return [r for r in _csv("queries.csv") if r["set"] == set_name]


def qrels(set_name):
    """{query: [relevance rows]} with doc, category, cited_as and substituted (family-member substitution)."""
    out = {}
    for r in _csv("qrels.csv"):
        if r["set"] == set_name:
            out.setdefault(r["query"], []).append(r)
    return out


def pool(name):
    """Documents of a candidate pool, in pool order: [{doc, pub_date, family_id, subclass, entry}]."""
    return [r for r in _csv("pools.csv") if r["pool"] == name]


def classification():
    """{publication number: {"cpc": [...], "ipc": {kind: [...]}}} as retrieved from EPO OPS."""
    return json.load(open(DATA / "classification.json", encoding="utf-8"))


def features(name):
    """Feature table of a set: per query the 40 candidates in baseline order, labels and the nine features."""
    out = []
    with gzip.open(FEATURES / f"{name}.jsonl.gz", "rt", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            r["F"] = np.array(r.pop("features"), dtype=np.float32)
            r["y"] = np.array(r.pop("labels"), dtype=int)
            out.append(r)
    return out


def doc_texts():
    """{doc: {pub_date, family_id, text}} from the downloaded description texts (scripts/01_fetch.py)."""
    out = {}
    with open(TEXTS / "docs.jsonl", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            out[r["doc"]] = r
    return out


def query_claims():
    """{query: first claim (English)} from scripts/01_fetch.py."""
    with open(TEXTS / "queries.jsonl", encoding="utf-8") as f:
        return {r["query"]: r["claim1"] for r in map(json.loads, f)}
