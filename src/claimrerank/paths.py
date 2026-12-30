"""Repository locations. The working directory (downloaded texts, embeddings) defaults to ./work and can be
overridden with the CLAIMRERANK_WORK environment variable."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
RESULTS = ROOT / "results"
WORK = Path(os.environ.get("CLAIMRERANK_WORK", ROOT / "work"))
TEXTS = WORK / "texts"
EMB = WORK / "emb"
BUILD = WORK / "build"
OPS_CACHE = Path(os.environ.get("CLAIMRERANK_OPS_CACHE", WORK / "ops_cache"))
FEATURES = Path(os.environ.get("CLAIMRERANK_FEATURES", DATA / "features"))

for _p in (RESULTS,):
    _p.mkdir(parents=True, exist_ok=True)
