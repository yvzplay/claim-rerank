"""Dataset construction, step f: expanded pools (label-independent documents added to the final pools).

For each subclass, publication year 2022 back to 2008 and quarter: up to 30 EP documents with English full text
that are not yet in the pool and are not queries. Subclass order F24C, F24B for `expanded_f24`.
Output: work/build/sets/{expanded_f24, expanded_f16k}.json"""
from claimrerank import build

for name, base, subclasses in (("expanded_f24", "final_f24", ["F24C", "F24B"]), ("expanded_f16k", "final_f16k", ["F16K"])):
    build.log(name)
    s = build.load(f"sets/{base}")
    pool = build.Pool(s["pool"])
    build.add_quarter_documents(pool, subclasses, 2008, 2022, 30, {q["no"] for q in s["queries"]}, log=build.log)
    build.save(f"sets/{name}", {"queries": s["queries"], "pool": pool.rows()})
build.save_offline_misses("f")
