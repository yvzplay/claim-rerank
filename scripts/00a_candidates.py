"""Dataset construction, step a: candidate EP applications with their search report citations.

  f24_2015_2020        IPC F24B, F24C, publication years 2015-2020 (earlier F24 set, F24 training samples)
  f16k_2015_2020       IPC F16K, 2015-2020 (earlier F16K sets, final F16K set)
  training_2015_2020   IPC A47J, H05B, F24F, F24D, 2015-2020 (training samples)
  f24_2021_2024        IPC F24B, F24C, 2021-2024 by half-year (final F24 set)

Up to 200 search results per subclass and period. Output: work/build/candidates/<name>.json.
Usage: python scripts/00a_candidates.py [name ...]"""
import sys

from claimrerank import build

LISTS = {
    "f24_2015_2020": (["F24B", "F24C"], 2015, 2020, False),
    "f16k_2015_2020": (["F16K"], 2015, 2020, False),
    "training_2015_2020": (["A47J", "H05B", "F24F", "F24D"], 2015, 2020, False),
    "f24_2021_2024": (["F24B", "F24C"], 2021, 2024, True),
}
for name in sys.argv[1:] or LISTS:
    subclasses, y0, y1, half = LISTS[name]
    build.log(name, subclasses, y0, y1)
    build.save(f"candidates/{name}", build.collect_candidates(subclasses, y0, y1, half_years=half, log=build.log))
build.save_offline_misses("a")
