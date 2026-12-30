"""Overlap between the evaluation queries and the PaECTER training data (Hugging Face dataset
mpi-inno-comp/paecter_dataset): queries that occur as focal patents in PaECTER training or validation data.
Publication numbers are compared without kind codes.

Usage: python scripts/04_paecter_overlap.py [--local DIR]   (DIR: a local copy of the dataset)
Output: results/paecter_overlap.json"""
import argparse
import json
import re
from pathlib import Path

from claimrerank import data
from claimrerank.paths import RESULTS

ap = argparse.ArgumentParser()
ap.add_argument("--local", default=None)
args = ap.parse_args()


def dataset_file(rel):
    if args.local:
        return Path(args.local) / rel
    from huggingface_hub import hf_hub_download
    return Path(hf_hub_download("mpi-inno-comp/paecter_dataset", rel, repo_type="dataset"))


strip_kind = lambda s: re.sub(r"[A-Z]\d?$", "", s.strip())
focal = {}
for split in ("training", "validation"):
    f = dataset_file(f"train_validation_set/{split}.jsonl")
    if not f.exists():
        continue
    for line in open(f, encoding="utf-8"):
        focal[strip_kind(json.loads(line)["query"])] = split
print("PaECTER focal patents:", len(focal))
out = {}
for s in ("earlier_f24", "earlier_f16k", "final_f24", "final_f16k", "train"):
    qs = [q["query"] for q in data.queries(s)]
    hit = {q: focal[q] for q in qs if q in focal}
    out[s] = {"queries": len(qs), "focal_in_paecter_data": hit}
    print(s, len(qs), "queries;", len(hit), "are PaECTER focal patents")
json.dump(out, open(RESULTS / "paecter_overlap.json", "w"), indent=1)
