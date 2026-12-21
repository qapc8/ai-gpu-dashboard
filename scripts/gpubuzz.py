"""GPU Buzz open price dataset, built daily into data["gpubuzz"].

GPU Buzz (https://gpu.buzz/prices) reads ~24 providers' public price pages once
a day and publishes every row as open data ("free to use with a link to
gpu.buzz"). Most of those providers are ones this dashboard does not scrape
(DeepInfra, Hyperstack, Koyeb, Modal, Baseten, JarvisLabs, ...), so it widens
the market view rather than duplicating it.

What is built, per GPU (our keys):

* market    -- on-demand low / median / high across GPU Buzz providers. One
               price per provider (its lowest on-demand row) before the
               median, which is how GPU Buzz builds its own weekly index.
* ours      -- this dashboard's median and provider count (from data.matrix),
               and the gap between the two medians.
* spot_low / reserved_low / shared_low -- cheapest non-on-demand rows.
* rows      -- every latest-day row, each flagged `tracked` if that provider
               is already in data.providers.
* history   -- daily market median, accumulated here (the source's own history
               starts 2026-12-19).

Disclosure kept in the payload: GPU Buzz is run by the CEO of hosted·ai, and
packet·ai (a hosted·ai product) is one of the indexed providers.

fetch_gpubuzz raises on failure; build_gpubuzz then keeps the previous section
and marks it stale rather than publishing a guess.
"""

import json
import urllib.request
from datetime import datetime, timezone

URL = "https://gpu.buzz/data/gpu-prices.json"
PAGE = "https://gpu.buzz/prices"
SOURCES = ["GPU Buzz"]
_UA = {"User-Agent": "ai-gpu-dashboard/1.0"}
HISTORY_DAYS = 365

# GPU Buzz model name -> our spec key. H100 rows are split by configuration.
_GPU_MAP = {
    "B300": "B300",
    "B200": "B200",
    "H200": "H200",
    "A100 80GB": "A100-80GB",
    "L40S": "L40S",
    "MI300X": "MI300X",
    "RTX 4090": "RTX-4090",
    "RTX 5090": "RTX-5090",
    "RTX PRO 6000": "RTX-PRO-6000",
}


def _our_gpu(row):
    g = row.get("gpu")
    if g == "H100":
        return "H100-PCIe" if "pcie" in (row.get("configuration") or "").lower() else "H100-SXM"
    return _GPU_MAP.get(g)


def _norm(name):
    """Provider name for matching ours against theirs ("Together AI" == "Together")."""
    n = (name or "").lower().replace("·", "").replace(".", "").replace(" ", "")
    for suf in ("ai", "cloud"):
        if n.endswith(suf) and len(n) > len(suf) + 2:
            n = n[: -len(suf)]
    return n


def _median(v):
    v = sorted(v)
    n = len(v)
    if not n:
        return None
    return v[n // 2] if n % 2 else (v[n // 2 - 1] + v[n // 2]) / 2


def fetch_gpubuzz(timeout=60):
    with urllib.request.urlopen(urllib.request.Request(URL, headers=_UA), timeout=timeout) as r:
        payload = json.loads(r.read().decode("utf-8"))
    rows = []
    for r in payload.get("prices") or []:
        try:
            price = float(r["usd_per_gpu_hour"])
        except (KeyError, TypeError, ValueError):
            continue
        # Same bounds GPU Buzz applies; anything outside is a parse error.
        if not (0.10 <= price <= 50) or not r.get("date") or not r.get("provider"):
            continue
        rows.append({
            "date": str(r["date"])[:10],
            "gpu": r.get("gpu"),
            "provider": r["provider"],
            "configuration": r.get("configuration") or "",
            "commitment": (r.get("commitment") or "on-demand").lower(),
            "price": round(price, 4),
            "source": r.get("source") or PAGE,
        })
    if not rows:
        raise RuntimeError("GPU Buzz: no usable price rows")
    return {"rows": rows, "terms": payload.get("terms"), "source": payload.get("source")}


def _market(rows):
    """Lowest on-demand price per provider, then low/median/high across providers."""
    best = {}
    for r in rows:
        if r["commitment"] != "on-demand":
            continue
        if r["provider"] not in best or r["price"] < best[r["provider"]]["price"]:
            best[r["provider"]] = r
    if not best:
        return None
    vals = sorted(best.values(), key=lambda r: r["price"])
    return {
        "low": vals[0]["price"], "low_provider": vals[0]["provider"],
        "median": round(_median([r["price"] for r in vals]), 3),
        "high": vals[-1]["price"], "high_provider": vals[-1]["provider"],
        "n_providers": len(vals),
    }


def _cheapest(rows, commitment):
    c = [r for r in rows if r["commitment"] == commitment]
    if not c:
        return None
    r = min(c, key=lambda r: r["price"])
    return {"price": r["price"], "provider": r["provider"], "configuration": r["configuration"]}


def build_gpubuzz(data, fetched, failed, log_ok=None):
    prev = data.get("gpubuzz") or {}
    if failed or not fetched:
        if prev:
            prev["stale"] = True
            data["gpubuzz"] = prev
        return data

    rows = fetched["rows"]
    latest = max(r["date"] for r in rows)
    ours_norm = {_norm(n): n for n in (data.get("providers") or {})}
    matrix = {m.get("gpu_id"): m for m in (data.get("matrix") or []) if isinstance(m, dict)}

    by_day_gpu = {}
    for r in rows:
        g = _our_gpu(r)
        if g:
            by_day_gpu.setdefault(r["date"], {}).setdefault(g, []).append(r)

    # Daily market-median history: previous run's series plus every day in the file.
    history = {g: dict(s) for g, s in (prev.get("history") or {}).items()}
    for day, gpus in by_day_gpu.items():
        for g, rs in gpus.items():
            m = _market(rs)
            if m:
                history.setdefault(g, {})[day] = m["median"]
    for g in history:
        history[g] = dict(sorted(history[g].items())[-HISTORY_DAYS:])

    gpus = {}
    for g, rs in sorted(by_day_gpu.get(latest, {}).items()):
        mk = _market(rs)
        mx = matrix.get(g) or {}
        our_med = mx.get("median_price")
        out_rows = []
        for r in sorted(rs, key=lambda r: (r["commitment"] != "on-demand", r["price"])):
            tracked_as = ours_norm.get(_norm(r["provider"]))
            out_rows.append({
                "provider": r["provider"], "configuration": r["configuration"],
                "commitment": r["commitment"], "price": r["price"], "source": r["source"],
                "tracked": bool(tracked_as), "tracked_as": tracked_as,
            })
        untracked = {x["provider"] for x in out_rows if not x["tracked"]}
        gpus[g] = {
            "market": mk,
            "ours": {"median": our_med, "n_providers": mx.get("num_providers"),
                     "low": mx.get("cheapest_price"), "low_provider": mx.get("cheapest_provider")},
            "gap_pct": (round((our_med / mk["median"] - 1) * 100, 1)
                        if mk and our_med and mk["median"] else None),
            "spot_low": _cheapest(rs, "spot"),
            "reserved_low": _cheapest(rs, "reserved"),
            "shared_low": _cheapest(rs, "shared"),
            "untracked_providers": sorted(untracked),
            "rows": out_rows,
        }

    all_latest = [r for r in rows if r["date"] == latest]
    providers = sorted({r["provider"] for r in all_latest})
    data["gpubuzz"] = {
        "as_of": latest,
        "fetched": datetime.now(timezone.utc).isoformat(),
        "stale": False,
        "source": PAGE,
        "data_url": URL,
        "terms": fetched.get("terms") or "Free to use with a link to gpu.buzz",
        "attribution": f"GPU Buzz, GPU prices per hour, gpu.buzz/prices, {latest}",
        "disclosure": ("GPU Buzz is run by the CEO of hosted·ai; packet·ai, a hosted·ai "
                       "product, is one of the providers it indexes."),
        "providers": providers,
        "untracked_providers": sorted(p for p in providers if _norm(p) not in ours_norm),
        "gpus": gpus,
        "history": history,
    }

    meta = data.setdefault("_meta", {}).setdefault("sections", {})
    meta["gpubuzz"] = {
        "basis": "measured",
        "detail": ("Third-party open data: GPU Buzz reads ~24 providers' public price pages daily "
                   "(gpu.buzz/prices, free to use with a link back). Market median = median across "
                   "providers of each provider's lowest on-demand price. Used to widen coverage and "
                   "cross-check this dashboard's medians; not merged into data.providers."),
    }
    if log_ok:
        log_ok("GPU Buzz", f"{len(all_latest)} rows, {len(providers)} providers, "
                           f"{len(data['gpubuzz']['untracked_providers'])} not tracked here, as of {latest}")
    return data
