"""Evaluation measures and inference.

Recall@k is computed per query with all reference relevant documents in the denominator (including those not
among the 40 candidates) and averaged over queries. Two fields are weighted equally. Confidence intervals are
percentile intervals from resampling queries within each field."""
import numpy as np

from .ranking import order


def measures(y, scores, n_relevant):
    o = y[order(scores)]
    first = np.where(o == 1)[0]
    return {"r5": o[:5].sum() / n_relevant, "r10": o[:10].sum() / n_relevant,
            "mrr": 1 / (first[0] + 1) if len(first) and first[0] < 10 else 0.0}


def recall_at(y, scores, n_relevant, k=5):
    return y[order(scores)][:k].sum() / n_relevant


def field_bootstrap(diffs, B, rs):
    """Equal-weight mean over fields of query-resampled mean differences; `diffs` is an ordered
    {field: array}. Fields are resampled one after another with the same RandomState."""
    return np.mean([[v[rs.randint(0, len(v), len(v))].mean() for _ in range(B)] for v in diffs.values()], axis=0)


def field_bootstrap_each(diffs, B, rs):
    """Per-field bootstrap means {field: array(B)} (same draw order as field_bootstrap)."""
    return {f: np.array([v[rs.randint(0, len(v), len(v))].mean() for _ in range(B)]) for f, v in diffs.items()}


def compare_to_baseline(values, methods=("C", "M1"), B=10_000, seed=0):
    """Recall@5 differences from the baseline for {field: {method: array per query}}: equal-weight mean over the
    fields and per field, with uncorrected 95% percentile intervals and wins/ties/losses."""
    out = {"means": {f: {m: float(v.mean()) for m, v in values[f].items()} for f in values}}
    for m in methods:
        d = {f: values[f][m] - values[f]["baseline"] for f in values}
        bs = field_bootstrap_each(d, B, np.random.RandomState(seed))
        bo = np.mean([bs[f] for f in d], axis=0)
        ci = lambda x: [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]
        out[f"{m}-baseline"] = {"mean_diff": float(np.mean([v.mean() for v in d.values()])), "ci95": ci(bo),
                                "fields": {f: {"queries": len(v), "diff": float(v.mean()), "ci95": ci(bs[f]),
                                               "wins_ties_losses": [int((v > 0).sum()), int((v == 0).sum()), int((v < 0).sum())]}
                                           for f, v in d.items()}}
    return out


def print_comparison(title, r):
    print(title)
    for k in ("C-baseline", "M1-baseline"):
        c = r[k]
        print(f"  {k}: {c['mean_diff']:+.4f} [{c['ci95'][0]:+.3f}; {c['ci95'][1]:+.3f}] | " + " | ".join(
            f"{f} (n={v['queries']}) {v['diff']:+.4f} [{v['ci95'][0]:+.3f}; {v['ci95'][1]:+.3f}]" for f, v in c["fields"].items()), flush=True)


def bootstrap_p(boot):
    """Two-sided p value approximated from the bootstrap distribution: twice the smaller tail proportion."""
    return float(min(1, 2 * min((boot <= 0).mean(), (boot >= 0).mean())))


def sign_flip_test(diffs, B=100_000, rs=None):
    """Paired sign-flip permutation test of the equal-weight mean difference; signs flipped within each field.
    Returns (observed statistic, number of null draws at least as extreme, Monte Carlo p = (count + 1) / (B + 1))."""
    rs = rs or np.random.RandomState(1)
    obs = np.mean([v.mean() for v in diffs.values()])
    null = np.mean([(v[None, :] * rs.choice([-1, 1], (B, len(v)))).mean(1) for v in diffs.values()], axis=0)
    count = int((np.abs(null) >= abs(obs) - 1e-12).sum())
    return float(obs), count, (count + 1) / (B + 1)


def holm(pvalues):
    """Holm step-down adjusted p values for a {name: p} mapping."""
    names = sorted(pvalues, key=pvalues.get)
    out, prev = {}, 0.0
    for i, n in enumerate(names):
        prev = max(prev, min(1.0, (len(names) - i) * pvalues[n]))
        out[n] = prev
    return out


def auc(scores, y):
    """ROC-AUC (Mann-Whitney), ties counted as one half."""
    p, n = scores[y == 1], scores[y == 0]
    return float(((p[:, None] > n[None, :]).sum() + .5 * (p[:, None] == n[None, :]).sum()) / (len(p) * len(n)))
