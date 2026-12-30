"""Minimal client for the EPO Open Patent Services (OPS) REST API v3.2 with an on-disk response cache.

Credentials are read from the environment variables OPS_KEY and OPS_SECRET (register at https://developers.epo.org).
Responses are cached under work/ops_cache so that repeated runs do not query OPS again. With
CLAIMRERANK_OPS_OFFLINE=1 nothing is requested from OPS and nothing is written to the cache: a request that is not
in the cache returns {"_error": "offline"}, as a request that failed on the server would, and is recorded in
`offline_misses`."""
import base64
import hashlib
import json
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request

from .paths import OPS_CACHE

BASE = "https://ops.epo.org/3.2"
_token = {"value": None, "time": 0.0}
OFFLINE = os.environ.get("CLAIMRERANK_OPS_OFFLINE", "") not in ("", "0")
offline_misses = []


def _access_token():
    if _token["value"] and time.time() - _token["time"] < 900:
        return _token["value"]
    key, secret = os.environ["OPS_KEY"], os.environ["OPS_SECRET"]
    req = urllib.request.Request(
        BASE + "/auth/accesstoken", data=b"grant_type=client_credentials",
        headers={"Authorization": "Basic " + base64.b64encode(f"{key}:{secret}".encode()).decode(),
                 "Content-Type": "application/x-www-form-urlencoded"})
    _token["value"] = json.load(urllib.request.urlopen(req, timeout=30))["access_token"]
    _token["time"] = time.time()
    return _token["value"]


def _request(path, params=None, range_=None):
    url = BASE + "/rest-services/" + path + ("?" + urllib.parse.urlencode(params) if params else "")
    headers = {"Authorization": "Bearer " + _access_token(), "Accept": "application/json"}
    if range_:
        headers["Range"] = range_
    for _ in range(5):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=60) as r:
                return json.loads(r.read().decode("utf-8", "replace"))
        except urllib.error.HTTPError as e:
            if e.code in (403, 429, 503):      # throttling: wait for the quota window
                time.sleep(65)
                continue
            if e.code in (500, 502, 504):
                time.sleep(30)
                continue
            raise
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            time.sleep(15)
    raise RuntimeError("OPS did not respond: " + path)


def get(path, params=None, range_=None):
    """Cached GET. Not-found responses are cached as {"_error": code}; server failures are not cached."""
    key = hashlib.sha1(json.dumps([path, params, range_], sort_keys=True).encode()).hexdigest()
    f = OPS_CACHE / (key + ".json")
    if f.exists():
        return json.load(open(f, encoding="utf-8"))
    if OFFLINE:
        offline_misses.append([path, params, range_])
        return {"_error": "offline"}
    try:
        r = _request(path, params, range_)
    except Exception as e:
        code = getattr(e, "code", None)
        r = {"_error": code or str(e)[:100]}
        if isinstance(e, RuntimeError) or (code and code >= 500):
            return r
        if code not in (400, 404):
            raise
    OPS_CACHE.mkdir(parents=True, exist_ok=True)
    json.dump(r, open(f, "w", encoding="utf-8"), ensure_ascii=False)
    time.sleep(7 if "search" in path else 0.7)
    return r


def failed(r):
    """True for a cached error marker (a single top-level key starting with an underscore)."""
    return any(k.startswith("_") for k in r)


def as_list(x):
    return [] if x is None else (x if isinstance(x, list) else [x])


def text_of(node):
    """Concatenate all '$' text values of an OPS JSON subtree in document order."""
    out = []

    def walk(x):
        if isinstance(x, dict):
            if "$" in x and isinstance(x["$"], str):
                out.append(x["$"])
            for k, v in x.items():
                if k != "$":
                    walk(v)
        elif isinstance(x, list):
            for v in x:
                walk(v)

    walk(node)
    return re.sub(r"[ \t]+", " ", "\n".join(out)).strip()
