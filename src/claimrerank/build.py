"""Construction of the query sets, relevance judgements and candidate pools from EPO OPS (scripts/00a-00g).

The procedures follow the order in which the sets were originally built; every random choice uses the seed given
in the corresponding script. All OPS requests go through the cached client (`ops.get`), so with a complete cache
the construction is deterministic.

Record formats (JSON, field names as below):
  candidate  {no, kind, subclass, family, title, filing_date, priority_date,
              citations: [{no, country, categories, passages}]}
  query      {no, type, subclass, family, cutoff, claim1, gold: [{cited, doc, categories, passages}], split}
  pool doc   {doc, pub_date, family, subclass, entry}
"""
import json
import random

from . import epo, ops
from .ops import as_list, failed
from .paths import BUILD

MIN_CLAIM_CHARS = 200


# ---------------------------------------------------------------------------------------------------------------
# candidate applications

def application_record(no, subclass):
    """Bibliographic record of an EP publication with its examiner citations (all categories), or None when the
    publication has no examiner patent citations. The first exchange document with citations is used."""
    b = ops.get(f"published-data/publication/epodoc/{no}/biblio")
    if failed(b):
        return None
    for d in as_list(b["ops:world-patent-data"]["exchange-documents"]["exchange-document"]):
        bib = d.get("bibliographic-data")
        if not bib or not bib.get("references-cited"):
            continue
        cits = []
        for c in as_list(bib["references-cited"]["citation"]):
            if c.get("@cited-by") != "examiner" or "patcit" not in c:
                continue
            ids = {x.get("@document-id-type"): x for x in as_list(c["patcit"]["document-id"])}
            e = ids.get("epodoc") or ids.get("docdb")
            if not e:
                continue
            dd = ids.get("docdb", {})
            cits.append({"no": e["doc-number"]["$"], "country": dd.get("country", {}).get("$", e["doc-number"]["$"][:2]),
                         "categories": [x["$"] for x in as_list(c.get("category"))],
                         "passages": [p["$"] for rp in as_list(c.get("rel-passage")) for p in as_list(rp.get("passage"))]})
        if not cits:
            continue
        app = {x.get("@document-id-type"): x.get("date", {}).get("$") for x in as_list(bib["application-reference"]["document-id"])}
        prio = [x.get("date", {}).get("$") for p in as_list(bib.get("priority-claims", {}).get("priority-claim"))
                for x in as_list(p.get("document-id")) if x.get("date")]
        return {"no": no, "kind": d["@kind"], "subclass": subclass, "family": d.get("@family-id"),
                "title": next((t["$"] for t in as_list(bib.get("invention-title")) if t.get("@lang") == "en"), ""),
                "filing_date": app.get("epodoc") or app.get("docdb"), "priority_date": min(prio) if prio else None,
                "citations": cits}
    return None


def collect_candidates(subclasses, first_year, last_year, half_years=False, per_query=200, log=print):
    """EP publications by IPC subclass and publication year (up to `per_query` search results per year, or per
    half-year), with their search report citations. Publications are kept in search order; a publication found
    under several subclasses keeps the first."""
    periods = (("0101", "0630"), ("0701", "1231")) if half_years else (("0101", "1231"),)
    found = {}
    for s in subclasses:
        for year in range(first_year, last_year + 1):
            for d1, d2 in periods:
                for cc, no, _ in epo.search(f'ipc={s} and pn=EP and pd within "{year}{d1} {year}{d2}"', per_query):
                    found.setdefault(cc + no, s)
    log(f"publications found: {len(found)}")
    out = []
    for n, s in found.items():
        r = application_record(n, s)
        if r:
            out.append(r)
    log(f"with examiner citations: {len(out)}")
    return out


def cutoff_date(c):
    """Priority date, or filing date if there is no priority claim."""
    return c["priority_date"] or c["filing_date"]


def _xy(categories):
    return bool({"X", "Y"} & set(categories))


# ---------------------------------------------------------------------------------------------------------------
# pools

class Pool:
    """Ordered candidate pool: {doc: {doc, pub_date, family, subclass, entry}}."""

    def __init__(self, docs=()):
        self.docs = {}
        for d in docs:
            self.docs[d["doc"]] = dict(d)

    def __contains__(self, no):
        return no in self.docs

    def __len__(self):
        return len(self.docs)

    def put(self, doc, pub_date, family, subclass, entry="base"):
        """Insert or overwrite (the position of an existing document is kept)."""
        self.docs[doc] = {"doc": doc, "pub_date": pub_date, "family": family, "subclass": subclass, "entry": entry}

    def add(self, doc, pub_date, family, subclass, entry="base"):
        """Insert only if absent."""
        if doc not in self.docs:
            self.put(doc, pub_date, family, subclass, entry)

    def rows(self):
        return list(self.docs.values())


def english_document(no):
    """(publication date, family) of a publication with an English description, or None."""
    t = epo.description(no)
    if not t or t[0] != "en":
        return None
    date, family = epo.publication_date_and_family(no)
    return date, family


def add_year_documents(pool, subclasses, first_year, last_year, per_year, excluded_families, per_query=200, log=print):
    """Label-independent pool documents: for each subclass and publication year (latest year first) up to
    `per_year` EP publications with an English description, excluding the families of the queries."""
    for s in subclasses:
        for year in range(last_year, first_year - 1, -1):
            added = 0
            for cc, no, _ in epo.search(f'ipc={s} and pn=EP and pd within "{year}0101 {year}1231"', per_query):
                if added >= per_year:
                    break
                n = cc + no
                if n in pool:
                    continue
                r = english_document(n)
                if not r or not r[0] or r[1] in excluded_families:
                    continue
                pool.put(n, r[0], r[1], s)
                added += 1
        log(f"  {s}: pool {len(pool)}")


def add_quarter_documents(pool, subclasses, first_year, last_year, per_quarter, excluded, per_query=200, log=print):
    """Pool expansion: for each subclass, year (latest first) and quarter up to `per_quarter` EP publications with
    an English description that are not yet in the pool and are not queries (no family filter)."""
    quarters = (("0101", "0331"), ("0401", "0630"), ("0701", "0930"), ("1001", "1231"))
    for s in subclasses:
        for year in range(last_year, first_year - 1, -1):
            for d1, d2 in quarters:
                added = 0
                for cc, no, _ in epo.search(f'ipc={s} and pn=EP and pd within "{year}{d1} {year}{d2}"', per_query):
                    if added >= per_quarter:
                        break
                    n = cc + no
                    if n in pool or n in excluded:
                        continue
                    r = english_document(n)
                    if not r or not r[0]:
                        continue
                    pool.put(n, r[0], r[1], s, entry="expansion")
                    added += 1
        log(f"  {s}: pool {len(pool)}")


# ---------------------------------------------------------------------------------------------------------------
# earlier-stage sets (balanced X/Y sampling)

def build_balanced_set(candidates, n_y, n_x, per_year, seed=7, first_year=2006, last_year=2019, log=print):
    """Earlier-stage query set and pool.

    Candidates are shuffled with `seed` and taken in order until `n_y` Y-type queries (at least two Y citations)
    and `n_x` X-type queries (at least one X citation, no Y citation) are found. A query needs an A1 publication,
    a cutoff date and an English first claim of at least 200 characters; each X/Y citation is mapped to an English
    full-text EP/WO document published before the cutoff (`epo.resolve_cited_document`). Resolved citations enter
    the pool even when the application is not selected in the end. The pool is completed with `per_year` EP
    documents per subclass and year (`add_year_documents`)."""
    cands = list(candidates)
    random.seed(seed)
    random.shuffle(cands)
    pool, queries, count = Pool(), [], {"Y": 0, "X": 0}
    for k in cands:
        if count["Y"] >= n_y and count["X"] >= n_x:
            break
        ny = sum("Y" in a["categories"] for a in k["citations"])
        nx = sum("X" in a["categories"] for a in k["citations"])
        kind = "Y" if ny >= 2 else ("X" if nx >= 1 and ny == 0 else None)
        if not kind or count[kind] >= (n_y if kind == "Y" else n_x) or k["kind"] != "A1":
            continue
        cutoff = cutoff_date(k)
        if not cutoff:
            continue
        cl = epo.claims(k["no"])
        if not cl or len(cl[0]) < MIN_CLAIM_CHARS:
            continue
        gold = []
        for a in k["citations"]:
            if not _xy(a["categories"]):
                continue
            c = epo.resolve_cited_document(a["no"])
            if not c or not c[1] or c[1] >= cutoff:
                continue
            gold.append({"cited": a["no"], "doc": c[0], "categories": a["categories"], "passages": a["passages"]})
            pool.put(c[0], c[1], c[2], k["subclass"])
        if not ((sum("Y" in a["categories"] for a in gold) >= 2) if kind == "Y" else gold):
            continue
        count[kind] += 1
        queries.append({"no": k["no"], "type": kind, "subclass": k["subclass"], "family": k["family"], "cutoff": cutoff,
                        "claim1": cl[0], "gold": gold})
    log(f"queries {len(queries)} {count}; reference documents in pool {len(pool)}")
    add_year_documents(pool, sorted({q["subclass"] for q in queries}), first_year, last_year, per_year,
                       {q["family"] for q in queries}, log=log)
    return queries, pool


def citation_pairs(no):
    """{cited number: [(category, claim range)]} of the examiner patent citations of a publication."""
    out = {}
    for d in epo.biblio(no) or []:
        for c in as_list((d.get("bibliographic-data", {}).get("references-cited") or {}).get("citation")):
            if c.get("@cited-by") != "examiner" or "patcit" not in c:
                continue
            ids = {y.get("@document-id-type"): y for y in as_list(c["patcit"]["document-id"])}
            e = ids.get("epodoc") or ids.get("docdb")
            if not e:
                continue
            cats = [y["$"] for y in as_list(c.get("category"))]
            rels = [y["$"] for y in as_list(c.get("rel-claims"))]
            pairs = out.setdefault(e["doc-number"]["$"], [])
            for j in range(max(len(cats), len(rels))):
                pairs.append((cats[j] if j < len(cats) else (cats[-1] if cats else None),
                              rels[j] if j < len(rels) else (rels[-1] if rels else None)))
    return out


def claim1_gold(query):
    """Reference documents of a query whose X/Y category covers claim 1, in gold order (one entry per citation).
    A citation is looked up under its cited number, else under the substituted document number."""
    pairs = citation_pairs(query["no"])
    out = []
    for g in query["gold"]:
        p = pairs.get(g["cited"]) or pairs.get(g["doc"]) or []
        if any(c and c[0] in "XY" and epo._covers_claim_1(r) for c, r in p):
            out.append(g["doc"])
    return out


def development_split(queries, n_per_type=15):
    """The first `n_per_type` X-type and Y-type queries (in selection order) were used during method development;
    the remaining queries form the earlier-stage evaluation set."""
    dev = [q["no"] for q in queries if q["type"] == "X"][:n_per_type] + [q["no"] for q in queries if q["type"] == "Y"][:n_per_type]
    return {q["no"]: ("development" if q["no"] in dev else "evaluation") for q in queries}


# ---------------------------------------------------------------------------------------------------------------
# claim-1 sets (earlier F16K evaluation set, final sets)

def build_claim1_set(candidates, base_pool, excluded_nos, excluded_families, n, seed, log=print):
    """Query set with claim-1 relevance, family-disjoint from `excluded_families`.

    Candidates are shuffled with `seed` and taken in order until `n` queries are found. A query needs an A1
    publication, at least one X/Y citation, a cutoff date, at least one examiner citation of category X or Y for a
    claim range including claim 1 (`epo.claim1_xy_citations`), an English first claim of at least 200 characters,
    and at least one such citation resolvable to an English full-text EP/WO document published before the cutoff
    and outside the query's family. Reference documents are appended to a copy of `base_pool`."""
    cands = list(candidates)
    random.seed(seed)
    random.shuffle(cands)
    families = set(excluded_families)
    pool, queries = Pool(base_pool.rows()), []
    stats = {"examined": 0, "no_claim": 0, "no_reference": 0}
    for k in cands:
        if len(queries) >= n:
            break
        if k["no"] in excluded_nos or str(k["family"]) in families or k["kind"] != "A1":
            continue
        if not any(_xy(a["categories"]) for a in k["citations"]):
            continue
        cutoff = cutoff_date(k)
        if not cutoff:
            continue
        stats["examined"] += 1
        valid = epo.claim1_xy_citations(k["no"])
        if not valid:
            stats["no_reference"] += 1
            continue
        cl = epo.claims(k["no"])
        if not cl or len(cl[0]) < MIN_CLAIM_CHARS:
            stats["no_claim"] += 1
            continue
        gold, new = [], {}
        for a in k["citations"]:
            if not _xy(a["categories"]) or a["no"] not in valid:
                continue
            c = epo.resolve_cited_document(a["no"])
            if not c or not c[1] or c[1] >= cutoff or str(c[2]) == str(k["family"]):
                continue
            gold.append({"cited": a["no"], "doc": c[0], "categories": a["categories"], "passages": a["passages"]})
            new[c[0]] = (c[1], c[2], k["subclass"])
        if not gold:
            stats["no_reference"] += 1
            continue
        for d, (date, fam, s) in new.items():
            pool.add(d, date, fam, s, entry="reference")
        families.add(str(k["family"]))
        queries.append({"no": k["no"], "type": "Y" if any("Y" in a["categories"] for a in gold) else "X",
                        "subclass": k["subclass"], "family": k["family"], "cutoff": cutoff, "claim1": cl[0], "gold": gold,
                        "claim1_gold": sorted({a["doc"] for a in gold})})
    log(f"queries {len(queries)}; pool {len(pool)}; {stats}")
    return queries, pool


# ---------------------------------------------------------------------------------------------------------------
# training data

def resolve_cited_document_any_language(no, max_members=3):
    """Like `epo.resolve_cited_document`, but a description in any language is accepted (English preferred among
    the first `max_members` candidates). Returns (used number, publication date, family, language, text length)."""
    first = None
    for cand in ([no] if no[:2] in ("EP", "WO") else epo.family_members_ep_wo(no))[:max_members]:
        t = epo.description(cand)
        if not t:
            continue
        if t[0] == "en" or first is None:
            first = (cand, t)
        if t[0] == "en":
            break
    if not first:
        return None
    date, family = epo.publication_date_and_family(first[0])
    return first[0], date, family, first[1][0], len(first[1][1])


def build_training_samples(candidates, excluded_nos, excluded_families, log=print):
    """Raw training samples: every A1 application outside the excluded queries/families with an X/Y citation, a
    cutoff date and an English first claim of at least 200 characters. All citations are resolved (any language);
    those published before the cutoff are kept, X/Y as positives and the others as negatives. Applications without
    a positive are dropped. Returns (samples, documents) with documents in first-seen order."""
    cands = [k for k in candidates if k["no"] not in excluded_nos and k["family"] not in excluded_families and k["kind"] == "A1"]
    log(f"candidates {len(cands)}")
    docs, samples = {}, []
    for k in cands:
        cutoff = cutoff_date(k)
        if not cutoff or not any(_xy(a["categories"]) for a in k["citations"]):
            continue
        cl = epo.claims(k["no"])
        if not cl or len(cl[0]) < MIN_CLAIM_CHARS:
            continue
        pos, neg = [], []
        for a in k["citations"]:
            c = resolve_cited_document_any_language(a["no"])
            if not c or not c[1] or c[1] >= cutoff:
                continue
            docs[c[0]] = {"doc": c[0], "pub_date": c[1], "family": c[2], "lang": c[3], "text_chars": c[4]}
            (pos if _xy(a["categories"]) else neg).append({"doc": c[0], "categories": a["categories"]})
        if pos:
            samples.append({"no": k["no"], "subclass": k["subclass"], "family": k["family"], "cutoff": cutoff,
                            "claim1": cl[0], "pos": pos, "neg": neg})
    log(f"samples {len(samples)}; documents {len(docs)}")
    return samples, docs


def claim1_citation_categories(no):
    """{cited EPODOC number: set of categories whose claim range includes claim 1} (examiner citations only)."""
    out = {}
    for d in epo.biblio(no) or []:
        for c in as_list((d.get("bibliographic-data", {}).get("references-cited") or {}).get("citation")):
            if c.get("@cited-by") != "examiner" or "patcit" not in c:
                continue
            ids = {y.get("@document-id-type"): y for y in as_list(c["patcit"]["document-id"])}
            e = ids.get("epodoc")
            if not e:
                continue
            cats = [y["$"] for y in as_list(c.get("category"))]
            rels = [y["$"] for y in as_list(c.get("rel-claims"))]
            k1 = set()
            for j in range(max(len(cats), len(rels))):
                k = cats[j] if j < len(cats) else (cats[-1] if cats else None)
                r = rels[j] if j < len(rels) else (rels[-1] if rels else None)
                if k and epo._covers_claim_1(r):
                    k1.add(k)
            out.setdefault(e["doc-number"]["$"], set()).update(k1)
    return out


def clean_training_samples(samples, docs, excluded_nos, excluded_families, log=print):
    """Training queries with claim-1 positives: applications outside the evaluation families; a positive is a
    directly cited EP/WO document (no family-member substitution) with an English description of at least 1,500
    characters, outside the evaluation families, whose X/Y category covers claim 1."""
    out = []
    for o in samples:
        if str(o["family"]) in excluded_families or o["no"] in excluded_nos:
            continue
        cats = claim1_citation_categories(o["no"])
        pos = []
        for p in o["pos"]:
            b = docs.get(p["doc"])
            if not b or b["lang"] != "en" or b["text_chars"] < 1500:
                continue
            if str(b["family"]) in excluded_families or p["doc"] in excluded_nos:
                continue
            if p["doc"] not in cats:
                continue
            k1 = cats[p["doc"]] & {"X", "Y"}
            if k1:
                pos.append({"doc": p["doc"], "categories": sorted(k1)})
        if pos:
            out.append({"no": o["no"], "subclass": o["subclass"], "family": o["family"], "cutoff": o["cutoff"],
                        "claim1": o["claim1"], "pos": pos})
    log(f"training queries {len(out)}; positives {sum(len(o['pos']) for o in out)}")
    return out


# ---------------------------------------------------------------------------------------------------------------
# intermediate files (work/build)

def save(name, obj):
    """Write work/build/<name>.json."""
    p = BUILD / f"{name}.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=0)


def load(name):
    with open(BUILD / f"{name}.json", encoding="utf-8") as f:
        return json.load(f)


def save_offline_misses(step):
    """In offline mode, write the requests that were not in the cache to work/build/offline_misses_<step>.json."""
    if ops.OFFLINE:
        save(f"offline_misses_{step}", ops.offline_misses)
        log(f"requests not in the OPS cache: {len(ops.offline_misses)}")


def log(*a):
    print(*a, flush=True)
