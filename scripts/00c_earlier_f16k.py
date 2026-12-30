"""Dataset construction, step c: earlier-stage F16K evaluation set `earlier_f16k` (60 queries, seed 20261113),
family-disjoint from the F16K development queries; pool = the `earlier_f16k_dev` pool + the new reference
documents. Output: work/build/sets/earlier_f16k.json"""
from claimrerank import build

dev = build.load("sets/earlier_f16k_dev")
queries, pool = build.build_claim1_set(
    build.load("candidates/f16k_2015_2020"), build.Pool(dev["pool"]),
    excluded_nos={q["no"] for q in dev["queries"]}, excluded_families={str(q["family"]) for q in dev["queries"]},
    n=60, seed=20261113, log=build.log)
for q in queries:
    q["split"] = "evaluation"
build.save("sets/earlier_f16k", {"queries": queries, "pool": pool.rows()})
build.save_offline_misses("c")
