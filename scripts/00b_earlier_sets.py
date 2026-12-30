"""Dataset construction, step b: earlier-stage sets with balanced X/Y sampling (seed 7).

  earlier_f24       50 X-type + 50 Y-type F24B/F24C queries were sought (94 found); pool = their reference
                    documents + 70 EP documents per subclass and publication year 2006-2019. The first 15 X-type and
                    15 Y-type queries were used during method development; the other 64 form the earlier-stage
                    evaluation set `earlier_f24`.
  earlier_f16k_dev  25 X-type + 25 Y-type F16K queries (development only); pool = their reference documents + 40 EP
                    documents per year 2006-2019.

Relevance for evaluation: reference documents whose X/Y category covers claim 1 (`build.claim1_gold`).
Output: work/build/sets/{earlier_f24, earlier_f16k_dev}.json"""
from claimrerank import build

for name, cand, n_y, n_x, per_year in (("earlier_f24", "f24_2015_2020", 50, 50, 70),
                                       ("earlier_f16k_dev", "f16k_2015_2020", 25, 25, 40)):
    build.log(name)
    queries, pool = build.build_balanced_set(build.load(f"candidates/{cand}"), n_y, n_x, per_year, seed=7, log=build.log)
    split = build.development_split(queries) if name == "earlier_f24" else {q["no"]: "development" for q in queries}
    for q in queries:
        q["claim1_gold"] = build.claim1_gold(q)
        q["split"] = split[q["no"]]
    build.save(f"sets/{name}", {"queries": queries, "pool": pool.rows()})
build.save_offline_misses("b")
