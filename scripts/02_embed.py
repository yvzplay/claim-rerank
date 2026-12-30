"""PaECTER passage embeddings for each candidate pool: the first 120 passages (120 words, 30-word overlap) of every
pool document, 256-token limit, mean pooling. Output: work/emb/<pool>.npy (float32, rows in pool order).
A GPU is recommended (the training pool has about 240,000 passages).

Usage: python scripts/02_embed.py [pool ...]   (default: all pools in data/pools.csv)"""
import sys

import numpy as np

from claimrerank import data, encoder
from claimrerank.paths import DATA, EMB
from claimrerank.retrieval import MAX_PASSAGES, passages

EMB.mkdir(parents=True, exist_ok=True)
names = sys.argv[1:] or list(dict.fromkeys(line.split(",")[0] for line in open(DATA / "pools.csv", encoding="utf-8").read().splitlines()[1:]))
texts = data.doc_texts()
for name in names:
    P = [p for r in data.pool(name) for p in passages(texts[r["doc"]]["text"])[:MAX_PASSAGES]]
    print(name, "passages", len(P), flush=True)
    np.save(EMB / f"{name}.npy", encoder.encode_passages(P))
