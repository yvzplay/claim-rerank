"""Dataset construction, step d: training queries (`train`) and the training pool (`train_docs`).

Raw samples are collected first from the F24B/F24C candidates and then from the A47J/H05B/F24F/F24D candidates,
excluding the earlier-stage queries and their families (`build.build_training_samples`). They are then reduced to
claim-1 positives that are directly cited EP/WO documents with English full text, excluding every earlier-stage
family (`build.clean_training_samples`). The training pool holds all resolved citation documents of the raw samples
(any language), in first-seen order. Output: work/build/sets/train.json"""
from claimrerank import build

earlier = [q for s in ("earlier_f24", "earlier_f16k_dev") for q in build.load(f"sets/{s}")["queries"]]
samples, docs = [], {}
for cand in ("f24_2015_2020", "training_2015_2020"):
    build.log(cand)
    s, d = build.build_training_samples(build.load(f"candidates/{cand}"), {q["no"] for q in earlier},
                                        {q["family"] for q in earlier}, log=build.log)
    seen = {o["no"] for o in samples}
    samples += [o for o in s if o["no"] not in seen]
    for k, v in d.items():
        docs.setdefault(k, v)
excluded = earlier + build.load("sets/earlier_f16k")["queries"]
queries = build.clean_training_samples(samples, docs, {q["no"] for q in excluded}, {str(q["family"]) for q in excluded},
                                       log=build.log)
pool = build.Pool()
for v in docs.values():
    pool.add(v["doc"], v["pub_date"], v["family"], "")
build.save("sets/train", {"queries": queries, "pool": pool.rows(),
                          "raw_samples": [{"no": o["no"], "family": o["family"]} for o in samples]})
build.save_offline_misses("d")
