"""Dataset construction, step e: final evaluation sets (150 + 150 queries, seed 20261114).

Family-disjoint from all earlier-stage queries and from all raw training samples. `final_f24` uses the F24B/F24C
applications published 2021-2024 (the 2015-2020 candidates contain no further eligible application), on the
`earlier_f24` pool; `final_f16k` uses the F16K candidates on the `earlier_f16k` pool. New reference documents are
appended to the pools. Output: work/build/sets/{final_f24, final_f16k}.json"""
from claimrerank import build

prev = [q for s in ("earlier_f24", "earlier_f16k_dev", "earlier_f16k") for q in build.load(f"sets/{s}")["queries"]]
raw = build.load("sets/train")["raw_samples"]
nos = {q["no"] for q in prev} | {o["no"] for o in raw}
families = {str(q["family"]) for q in prev} | {str(o["family"]) for o in raw}
for name, cand, base in (("final_f24", "f24_2021_2024", "earlier_f24"), ("final_f16k", "f16k_2015_2020", "earlier_f16k")):
    build.log(name)
    queries, pool = build.build_claim1_set(build.load(f"candidates/{cand}"), build.Pool(build.load(f"sets/{base}")["pool"]),
                                           nos, families, n=150, seed=20261114, log=build.log)
    for q in queries:
        q["split"] = "evaluation"
    build.save(f"sets/{name}", {"queries": queries, "pool": pool.rows()})
build.save_offline_misses("e")
