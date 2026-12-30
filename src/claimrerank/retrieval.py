"""Candidate pools, passage-level dense and BM25 scoring, top-40 baseline retrieval and the nine reranking features.

Feature order (columns of F):
  0 best passage similarity (z within the 40 candidates)   5 BM25 score of the best BM25 passage (z)
  1 baseline rank (1-40)                                    6 BM25 rank among the 40 candidates (1-40)
  2 mean similarity of the best three non-adjacent passages (z)   7 log number of passages
  3 mean similarity of the best ten passages (z)            8 classification code proximity (z)
  4 similarity difference to the first candidate (raw, <= 0)
"""
import re

import numpy as np
from sklearn.feature_extraction.text import CountVectorizer

from . import data
from .paths import EMB

PASSAGE_WORDS, PASSAGE_OVERLAP, MAX_PASSAGES, TOP_K = 120, 30, 120, 40
FEATURE_NAMES = ["best_passage_sim", "baseline_rank", "top3_passage_sim", "top10_passage_sim", "sim_gap_to_first",
                 "bm25_best_passage", "bm25_rank", "log_passage_count", "classification_proximity"]


def passages(text, n=PASSAGE_WORDS, overlap=PASSAGE_OVERLAP):
    """Split a text into n-word passages with `overlap` words shared between consecutive passages."""
    w, out, i = text.split(), [], 0
    while i < len(w):
        out.append(" ".join(w[i:i + n]))
        i += n - overlap
    return out


def tokenize(s):
    """BM25 tokens: lower-cased alphanumeric strings starting with at least two letters."""
    return re.findall(r"[a-z]{2,}[a-z0-9]*", s.lower())


def zscore(x):
    return (x - x.mean()) / max(x.std(), 1e-6)


class BM25:
    """Okapi BM25 over a list of texts; IDF from the same texts; English stop words and terms occurring in fewer
    than `min_df` texts are removed (2 in the article: terms occurring in a single passage are dropped)."""

    def __init__(self, texts, k1=1.2, b=0.75, min_df=2):
        self.k1, self.b = k1, b
        self.cv = CountVectorizer(tokenizer=tokenize, lowercase=False, token_pattern=None, min_df=min_df, stop_words="english")
        self.X = self.cv.fit_transform(texts).tocsc().astype(np.float32)
        self.dl = np.asarray(self.X.sum(1)).ravel()
        self.avg = self.dl.mean()
        df = np.diff(self.X.indptr)
        self.N = len(texts)
        self.idf = np.log(1 + (self.N - df + .5) / (df + .5))

    def score(self, q, k1=None, b=None):
        k1 = self.k1 if k1 is None else k1
        b = self.b if b is None else b
        out = np.zeros(self.N, dtype=np.float32)
        for t in set(tokenize(q)):
            j = self.cv.vocabulary_.get(t)
            if j is None:
                continue
            col = self.X.getcol(j)
            r, tf = col.indices, col.data
            out[r] += self.idf[j] * tf * (k1 + 1) / (tf + k1 * (1 - b + b * self.dl[r] / self.avg))
        return out


class Pool:
    """A candidate pool made of one or more released pools (data/pools.csv), deduplicated in order.
    Passage embeddings are read from work/emb/<pool>.npy (rows = first 120 passages of each pool document).
    Documents whose `entry` value is in `exclude_entries` are left out of the candidates and of the BM25 index."""

    def __init__(self, names, texts=None, min_df=2, exclude_entries=()):
        texts = texts if texts is not None else data.doc_texts()
        self.docs, P, PD, E, seen = [], [], [], [], set()
        for name in names:
            rows = data.pool(name)
            Ey = np.load(EMB / f"{name}.npy")
            k, keep = 0, []
            for r in rows:
                ps = passages(texts[r["doc"]]["text"])[:MAX_PASSAGES]
                if r["doc"] not in seen:
                    seen.add(r["doc"])
                    if r["entry"] not in exclude_entries:
                        self.docs.append(r)
                        P += ps
                        PD += [len(self.docs) - 1] * len(ps)
                        keep += list(range(k, k + len(ps)))
                k += len(ps)
            assert k == Ey.shape[0], f"embedding rows of {name} do not match its passages"
            E.append(Ey[keep].astype(np.float32))
        self.passages, self.pdoc, self.E = P, np.array(PD), np.vstack(E)
        self.index = {r["doc"]: i for i, r in enumerate(self.docs)}
        n = len(self.docs)
        self.start = np.searchsorted(self.pdoc, np.arange(n))
        self.end = np.searchsorted(self.pdoc, np.arange(n), side="right")
        self.bm25_index = BM25(P, min_df=min_df)

    def passage_scores(self, qv):
        return self.E @ qv

    def bm25(self, q):
        return self.bm25_index.score(q)

    def allowed(self, cutoff, family):
        """Documents published before the query's priority (or filing) date and outside its patent family."""
        return np.array([(d["pub_date"] < cutoff) and d["family_id"] != family for d in self.docs])

    def doc_max(self, ps):
        d = np.full(len(self.docs), -1e9, dtype=np.float32)
        np.maximum.at(d, self.pdoc, ps.astype(np.float32))
        return d

    def top_k(self, ps, cutoff, family, k=TOP_K):
        """Indices of the k documents with the highest best-passage similarity after date and family filters."""
        return [int(i) for i in np.argsort(-np.where(self.allowed(cutoff, family), self.doc_max(ps), -1e18))[:k]]

    def best3_passages(self, ps, di, k=3):
        p = ps[self.start[di]:self.end[di]]
        sel = []
        for i in np.argsort(-p):
            if all(abs(i - x) > 1 for x in sel):
                sel.append(int(i))
            if len(sel) == k:
                break
        return [self.passages[self.start[di] + i] for i in sel]

    def features(self, ps, bp, cands, proximity):
        """The nine features for candidates `cands` (pool indices, baseline order)."""
        n = len(cands)
        F = np.zeros((n, 9), dtype=np.float32)
        mx, t3, t10, bm = np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n)
        for j, di in enumerate(cands):
            p = ps[self.start[di]:self.end[di]]
            mx[j] = p.max()
            sel = []
            for i in np.argsort(-p):
                if all(abs(i - x) > 1 for x in sel):
                    sel.append(i)
                if len(sel) == 3:
                    break
            t3[j] = p[sel].mean()
            t10[j] = np.sort(p)[-10:].mean()
            bm[j] = bp[self.start[di]:self.end[di]].max()
            F[j, 7] = np.log(len(p))
        F[:, 0] = zscore(mx)
        F[:, 1] = np.arange(1, n + 1)
        F[:, 2] = zscore(t3)
        F[:, 3] = zscore(t10)
        F[:, 4] = mx - mx[0]
        F[:, 5] = zscore(bm)
        br = np.empty(n)
        br[np.argsort(-bm, kind="stable")] = np.arange(1, n + 1)
        F[:, 6] = br
        F[:, 8] = zscore(proximity)
        return F
