"""Classification code proximity: mean of the Jaccard similarities of full codes (e.g. F24C3/12) and of main
groups (e.g. F24C3) between the query and a candidate."""
import numpy as np


def jaccard(a, b):
    return len(a & b) / len(a | b) if a | b else 0.0


def main_groups(codes):
    return {x.split("/")[0] for x in codes}


def proximity(q, d, main_group_only=False):
    q, d = set(q), set(d)
    if main_group_only:
        return jaccard(main_groups(q), main_groups(d))
    return (jaccard(q, d) + jaccard(main_groups(q), main_groups(d))) / 2


def cpc(codes, no):
    return set(codes.get(no, {}).get("cpc", []))


def ipc_query(codes, no):
    """IPC of the query: codes of the application publications (A1/A2) only."""
    v = codes.get(no, {}).get("ipc", {})
    return set().union(*[set(x) for k, x in v.items() if k in ("A1", "A2")] or [set()])


def ipc_document(codes, no):
    """IPC of a candidate: union over all its publications."""
    return set().union(*[set(x) for x in codes.get(no, {}).get("ipc", {}).values()] or [set()])


def proximities(qcodes, dcodes_list, main_group_only=False):
    return np.array([proximity(qcodes, d, main_group_only) for d in dcodes_list])
