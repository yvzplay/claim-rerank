"""Patent data from EPO OPS: first claims, English descriptions, publication dates, families, classification
codes, family-member substitution and claim-1 X/Y search report citations.

All numbers are in EPODOC format without kind code (e.g. EP2708815, WO2019052929)."""
import re

from . import ops
from .ops import as_list, failed, text_of


def description(no):
    """(language, description text) of the first description longer than 1,500 characters, or None."""
    r = ops.get(f"published-data/publication/epodoc/{no}/description")
    if failed(r):
        return None
    try:
        docs = r["ops:world-patent-data"]["ftxt:fulltext-documents"]["ftxt:fulltext-document"]
        for d in as_list(docs):
            for desc in as_list(d.get("description")):
                t = text_of(desc)
                if len(t) > 1500:
                    return desc.get("@lang", "?").lower(), t
    except Exception:
        return None
    return None


def _merge_claim_blocks(blocks):
    """OPS may split one claim into several claim-text blocks; a block not starting with the next claim number
    is appended to the previous claim."""
    out = []
    for b in blocks:
        m = re.match(r"\s*(\d+)\s*[.)]\s", b)
        if out and not (m and int(m.group(1)) == len(out) + 1):
            out[-1] += "\n" + b
        else:
            out.append(b)
    return out


def claims(no):
    """English claims of a publication as a list, or None."""
    r = ops.get(f"published-data/publication/epodoc/{no}/claims")
    if failed(r):
        return None
    try:
        docs = r["ops:world-patent-data"]["ftxt:fulltext-documents"]["ftxt:fulltext-document"]
        for d in as_list(docs):
            for cs in as_list(d.get("claims")):
                if cs.get("@lang", "").lower() == "en":
                    return _merge_claim_blocks([text_of(c) for c in as_list(cs.get("claim")) for c in as_list(c.get("claim-text"))])
    except Exception:
        return None
    return None


def biblio(no):
    r = ops.get(f"published-data/publication/epodoc/{no}/biblio")
    return None if failed(r) else as_list(r["ops:world-patent-data"]["exchange-documents"]["exchange-document"])


def publication_date_and_family(no):
    """(earliest publication date YYYYMMDD, DOCDB family id) or (None, None)."""
    docs = biblio(no)
    if not docs:
        return None, None
    dates, family = [], None
    for d in docs:
        if "bibliographic-data" not in d:
            continue
        for x in as_list(d["bibliographic-data"]["publication-reference"]["document-id"]):
            if x.get("date"):
                dates.append(x["date"]["$"])
        family = d.get("@family-id")
    return (min(dates), family) if dates else (None, None)


def family_members_ep_wo(no):
    """EP and WO publications in the family of a (non-EP/WO) cited document."""
    r = ops.get(f"family/publication/epodoc/{no}")
    if failed(r):
        return []
    out = []
    try:
        for m in as_list(r["ops:world-patent-data"]["ops:patent-family"]["ops:family-member"]):
            for pr in as_list(m.get("publication-reference")):
                for x in as_list(pr.get("document-id")):
                    if x.get("@document-id-type") == "epodoc" and x["doc-number"]["$"][:2] in ("EP", "WO"):
                        out.append(x["doc-number"]["$"])
    except Exception:
        pass
    return sorted(set(out))


def resolve_cited_document(no):
    """Map a cited publication to a document with English full text: the publication itself if it is EP/WO,
    otherwise the first of up to four EP/WO family members with an English description.
    Returns (used number, publication date, family id, text) or None."""
    for cand in ([no] if no[:2] in ("EP", "WO") else family_members_ep_wo(no))[:4]:
        d = description(cand)
        if d and d[0] == "en":
            date, family = publication_date_and_family(cand)
            return cand, date, family, d[1]
    return None


def _covers_claim_1(rel_claims):
    for part in re.split(r"[,;]", rel_claims or ""):
        part = part.strip()
        m = re.match(r"(\d+)\s*-\s*(\d+)$", part)
        if (m and int(m.group(1)) <= 1) or part == "1":
            return True
    return False


def claim1_xy_citations(no):
    """Numbers of examiner citations whose category is X or Y for a claim range including claim 1."""
    out = set()
    for d in biblio(no) or []:
        refs = (d.get("bibliographic-data", {}).get("references-cited") or {}).get("citation")
        for c in as_list(refs):
            if c.get("@cited-by") != "examiner" or "patcit" not in c:
                continue
            ids = {y.get("@document-id-type"): y for y in as_list(c["patcit"]["document-id"])}
            e = ids.get("epodoc") or ids.get("docdb")
            if not e:
                continue
            cats = [y["$"] for y in as_list(c.get("category"))]
            rels = [y["$"] for y in as_list(c.get("rel-claims"))]
            for j in range(max(len(cats), len(rels))):
                cat = cats[j] if j < len(cats) else (cats[-1] if cats else None)
                rel = rels[j] if j < len(rels) else (rels[-1] if rels else None)
                if cat and cat[0] in "XY" and _covers_claim_1(rel):
                    out.add(e["doc-number"]["$"])
    return out


def cpc_codes(no):
    """CPC symbols (e.g. F24C7/08) over all documents returned for the publication number."""
    out = set()
    for d in biblio(no) or []:
        pc = (d.get("bibliographic-data") or {}).get("patent-classifications")
        for c in as_list(pc["patent-classification"]) if pc else []:
            if c.get("classification-scheme", {}).get("@scheme", "").upper().startswith("CPC"):
                g = lambda k: (c.get(k) or {}).get("$", "")
                out.add(f"{g('section')}{g('class')}{g('subclass')}{g('main-group')}/{g('subgroup')}")
    return sorted(out)


def _ipc_symbol(t):
    m = re.match(r"\s*([A-H])\s*(\d{2})\s*([A-Z])\s*(\d+)\s*/\s*(\d+)", t or "")
    return f"{m[1]}{m[2]}{m[3]}{int(m[4])}/{m[5]}" if m else None


def ipc_codes_by_kind(no):
    """{publication kind: [IPC symbols]} from classifications-ipcr."""
    out = {}
    for d in biblio(no) or []:
        ic = (d.get("bibliographic-data") or {}).get("classifications-ipcr")
        s = {_ipc_symbol((c.get("text") or {}).get("$", "")) for c in (as_list(ic["classification-ipcr"]) if ic else [])} - {None}
        out[d.get("@kind", "?")] = sorted(s)
    return out


def search(cql, n=100):
    """CQL search; up to n (country, number, kind) results."""
    out, start = [], 1
    while start <= n:
        r = ops.get("published-data/search", params={"q": cql}, range_=f"{start}-{min(start + 99, n)}")
        if failed(r):
            break
        s = r["ops:world-patent-data"]["ops:biblio-search"]
        total = int(s["@total-result-count"])
        for x in as_list(s.get("ops:search-result", {}).get("ops:publication-reference")):
            d = x["document-id"]
            out.append((d["country"]["$"], d["doc-number"]["$"], d.get("kind", {}).get("$", "")))
        start += 100
        if start > total:
            break
    return out
