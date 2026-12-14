#!/usr/bin/env python3
"""
GPU Market Data Updater
=======================
Fetches live GPU market data from free APIs and updates data.json and ai_analysis.json.

Usage:
    python scripts/update_data.py

Dependencies:
    pip install requests feedparser
"""

import json
import math
import os
import sys
import time
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone
from xml.etree import ElementTree

from extra_providers import PROVIDERS as EXTRA_PROVIDERS, html_table_by_header
import availability as _availability
import benchmarks as _benchmarks
import capex as _capex
import china_export as _china_export
import equities as _equities
import events as _events
import power as _power
import reserved_dynamics as _reserved_dynamics
import secondary_market as _secondary_market
import signals as _signals
import supply_signals as _supply_signals
from term_pricing import TERM_PROVIDERS
import reserved_market
from term_structure import (
    attach_terms,
    build_term_structure,
    fetch_aws_savings_plans,
    record_term_history,
)
from inference_market import refresh_inference_market
from model_fit import build_model_fit
from price_history import METHODOLOGY_CHANGES, SCRAPER_FAULTS, _fault_end, build_price_history
from sustainability import build_gpu_carbon
from prediction_markets import (
    build_prediction_markets,
    fetch_kalshi_gpu_markets,
    fetch_polymarket_gpu_markets,
)

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SCRIPT_DIR)
DATA_JSON = os.path.join(PROJECT_DIR, "data.json")
AI_ANALYSIS_JSON = os.path.join(PROJECT_DIR, "ai_analysis.json")
CONFIG_PY = os.path.join(PROJECT_DIR, "config.py")

# ---------------------------------------------------------------------------
# Logging helpers
# ---------------------------------------------------------------------------
_results = {"success": [], "failed": []}


def log_info(msg):
    print(f"  [INFO]  {msg}")


def log_ok(source, detail=""):
    msg = f"{source}: {detail}" if detail else source
    print(f"  [ OK ]  {msg}")
    _results["success"].append(source)


def log_fail(source, detail=""):
    msg = f"{source}: {detail}" if detail else source
    print(f"  [FAIL]  {msg}")
    _results["failed"].append(source)


# ---------------------------------------------------------------------------
# Load existing data (template)
# ---------------------------------------------------------------------------
def load_existing(path, fallback_path=None):
    """Load existing JSON file, falling back to embedded copy."""
    for p in [path, fallback_path]:
        if p and os.path.isfile(p):
            try:
                with open(p, "r") as f:
                    return json.load(f)
            except (json.JSONDecodeError, IOError) as exc:
                log_info(f"Warning: could not parse {p}: {exc}")
    return {}


def save_json(path, data):
    """Atomically write JSON file."""
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(data, f, indent=2, default=str)
    os.replace(tmp, path)
    log_info(f"Wrote {path} ({os.path.getsize(path):,} bytes)")


# ---------------------------------------------------------------------------
# HTTP helper (uses requests if available, falls back to urllib)
# ---------------------------------------------------------------------------
try:
    import requests as _req
    _HAS_REQUESTS = True
except ImportError:
    _HAS_REQUESTS = False


def http_get(url, headers=None, timeout=30, params=None):
    """GET request returning (status_code, response_body_str)."""
    if params:
        url = url + "?" + urllib.parse.urlencode(params, quote_via=urllib.parse.quote)
    if _HAS_REQUESTS:
        resp = _req.get(url, headers=headers or {}, timeout=timeout)
        return resp.status_code, resp.text
    else:
        import urllib.request as _ureq
        import ssl
        ctx = ssl.create_default_context()
        req = _ureq.Request(url, headers=headers or {})
        with _ureq.urlopen(req, timeout=timeout, context=ctx) as resp:
            body = resp.read().decode("utf-8", errors="replace")
            return resp.status, body


def http_post(url, json_body, headers=None, timeout=30):
    """POST request returning (status_code, response_body_str)."""
    if _HAS_REQUESTS:
        resp = _req.post(url, json=json_body, headers=headers or {}, timeout=timeout)
        return resp.status_code, resp.text
    else:
        import urllib.request as _ureq
        import ssl
        ctx = ssl.create_default_context()
        data = json.dumps(json_body).encode("utf-8")
        hdrs = {"Content-Type": "application/json"}
        if headers:
            hdrs.update(headers)
        req = _ureq.Request(url, data=data, headers=hdrs, method="POST")
        with _ureq.urlopen(req, timeout=timeout, context=ctx) as resp:
            body = resp.read().decode("utf-8", errors="replace")
            return resp.status, body


# ===================================================================
# 1. GPU CLOUD PRICING FETCHERS
# ===================================================================

def fetch_vastai_pricing():
    """Fetch on-demand GPU pricing from Vast.ai, one query per tracked model.

    Vast's search endpoint returns at most ~64 offers per query whatever
    `limit` says. The previous version ran three price-ascending queries across
    the whole catalogue and kept the single cheapest offer per `gpu_name`, which
    went wrong three ways:

    * the datacenter tier was crowded out of the 64-offer budget, so B200/B300
      were missing for days and their last price was silently carried forward;
    * `gpu_name` does not encode memory -- "A100 SXM4" and "A100 PCIE" cover
      both 40GB and 80GB cards -- so a 40GB offer was published as the 80GB
      price ($0.38 "A100 80GB", which then won best FLOPS/$ site-wide);
    * one offer is not a market price; a single mispriced host set the number.

    Now each tracked model is queried on its own, pinned by exact name *and* a
    per-GPU memory window, and we publish the 25th percentile of the returned
    offers only when there are at least VAST_MIN_OFFERS of them.
    """
    log_info("Fetching Vast.ai pricing (per-model)...")
    url = "https://cloud.vast.ai/api/v0/bundles/"
    base = {
        "verified": {"eq": True},
        "external": {"eq": False},
        "rentable": {"eq": True},
        "num_gpus": {"gte": 1},
        "type": "on-demand",
    }
    gpu_prices = {}
    total_offers = 0
    failures = 0
    for vast_name, internal, lo_gb, hi_gb in _VAST_MODELS:
        query = {
            **base,
            "gpu_name": {"eq": vast_name},
            "gpu_ram": {"gte": lo_gb * 1000, "lte": hi_gb * 1024},
            "order": [["dph_total", "asc"]],
            "limit": 64,
        }
        try:
            status, body = http_get(url, params={"q": json.dumps(query)}, timeout=60)
        except Exception:
            failures += 1
            continue
        if status != 200:
            failures += 1
            continue
        data = json.loads(body)
        offers = data if isinstance(data, list) else data.get("offers", [])
        per_gpu = []
        for offer in offers:
            price_hr = offer.get("dph_total")
            num_gpus = offer.get("num_gpus") or 0
            ram_gb = (offer.get("gpu_ram") or 0) / 1024
            if not price_hr or num_gpus < 1 or not (lo_gb <= ram_gb <= hi_gb):
                continue
            per_gpu.append(price_hr / num_gpus)
        total_offers += len(per_gpu)
        entry = gpu_prices.setdefault(internal, {"prices": []})
        entry["prices"].extend(per_gpu)

    if failures == len(_VAST_MODELS):
        raise RuntimeError("Vast.ai: every per-model query failed")

    result = {}
    for internal, entry in gpu_prices.items():
        prices = sorted(entry["prices"])
        n = len(prices)
        if n < VAST_MIN_OFFERS:
            # Queried successfully but too thin to call a market price.
            result[internal] = {"min_price": None, "num_offers": n}
            continue
        p25 = prices[max(0, int(round(0.25 * (n - 1))))]
        result[internal] = {
            "min_price": round(p25, 4),
            "low_price": round(prices[0], 4),
            "median_price": round(prices[n // 2], 4),
            "num_offers": n,
        }
    log_ok("Vast.ai", f"{sum(1 for v in result.values() if v['min_price'])} GPU models priced, "
                      f"{total_offers} offers")
    return result


# (Vast gpu_name, internal id, min GB, max GB per GPU). Exact-name match plus a
# memory window: the name alone does not distinguish 40GB from 80GB A100s, and
# substring matching mapped "GH200 SXM" onto H200 and "RTX 5090D" onto RTX 5090.
_VAST_MODELS = (
    ("RTX 4090", "RTX-4090", 23, 25),
    ("RTX 5090", "RTX-5090", 31, 33),
    ("L4", "L4", 22, 25),
    ("Tesla T4", "T4", 15, 17),
    ("L40S", "L40S", 44, 49),
    ("A100 SXM4", "A100-80GB", 78, 82),
    ("A100 SXM4", "A100-40GB", 38, 42),
    ("A100 PCIE", "A100-PCIe", 78, 82),
    ("H100 SXM", "H100-SXM", 78, 82),
    ("H100 PCIE", "H100-PCIe", 78, 82),
    ("H200", "H200", 138, 145),
    ("GH200 SXM", "GH200", 90, 100),
    ("B200", "B200", 175, 195),
    ("B300", "B300", 260, 300),
    ("GB200", "GB200", 180, 195),
    ("MI300X", "MI300X", 185, 195),
)
VAST_MIN_OFFERS = 3


def fetch_runpod_pricing():
    """Fetch GPU pricing from RunPod GraphQL API."""
    log_info("Fetching RunPod pricing...")
    url = "https://api.runpod.io/graphql"
    query = {
        "query": """
        {
            gpuTypes {
                id
                displayName
                memoryInGb
                secureCloud
                communityCloud
                securePrice
                communityPrice
                secureSpotPrice
                communitySpotPrice
                lowestPrice {
                    minimumBidPrice
                    uninterruptablePrice
                }
            }
        }
        """
    }
    headers = {"Content-Type": "application/json"}
    status, body = http_post(url, query, headers=headers, timeout=30)
    if status != 200:
        raise RuntimeError(f"RunPod returned HTTP {status}")

    data = json.loads(body)
    gpu_types = data.get("data", {}).get("gpuTypes", [])
    if not gpu_types:
        raise RuntimeError("RunPod returned empty gpuTypes")

    result = {}
    for gpu in gpu_types:
        name = gpu.get("displayName", gpu.get("id", "unknown"))
        lowest = gpu.get("lowestPrice", {}) or {}
        secure = gpu.get("securePrice")
        community = gpu.get("communityPrice")
        # RunPod sells two tiers: Secure Cloud (RunPod-operated datacenters, the
        # published on-demand rate) and Community Cloud (third-party hosts).
        # `lowestPrice.uninterruptablePrice` tracks whatever is cheapest and
        # available right now, which is usually a Community host -- so reading
        # it as "the on-demand price" quietly mixed tiers across GPUs (a Secure
        # H100 PCIe rate next to a Community B200 rate) and made RunPod
        # incomparable to the dedicated clouds beside it in the price grid.
        # Publish the Secure rate as on-demand and carry Community separately.
        tier = None
        on_demand = None
        if secure and secure > 0:
            on_demand, tier = secure, "secure"
        elif community and community > 0:
            on_demand, tier = community, "community"
        secure_spot = gpu.get("secureSpotPrice")
        community_spot = gpu.get("communitySpotPrice")
        spot = secure_spot if (tier == "secure" and secure_spot) else None
        if not spot:
            spot = lowest.get("minimumBidPrice") or community_spot
        # A Community or bid rate below ~35% of the Secure rate is a stale or
        # placeholder listing, not a bookable price (the API has reported a
        # $0.50 Community MI300X beside a $2.39 Secure one). Drop it.
        if on_demand and community and community < 0.35 * on_demand:
            community = None
        if on_demand and spot and spot < 0.35 * on_demand:
            spot = None
        result[name] = {
            "on_demand_price": on_demand,
            "tier": tier,
            "community_price": community if community and community > 0 else None,
            "spot_price": spot,
            "memory_gb": gpu.get("memoryInGb"),
            "secure_cloud": gpu.get("secureCloud"),
            "community_cloud": gpu.get("communityCloud"),
        }

    log_ok("RunPod", f"{len(result)} GPU types")
    return result


# ===================================================================
# 1b. ADDITIONAL LIVE PRICING FETCHERS (Azure API + HTML scrapers)
# ===================================================================

import re as _re
import html as _html


def _extract_prices_from_html(html, patterns):
    """Apply a list of (gpu_id, regex) pairs to html, return {gpu_id: price_float}.

    Each regex must capture the price as group 1 (dollar amount, float).
    """
    found = {}
    for gpu_id, pattern in patterns:
        m = _re.search(pattern, html, _re.IGNORECASE | _re.DOTALL)
        if not m:
            continue
        try:
            price = float(m.group(1))
            if 0.05 <= price <= 500:  # sanity bounds per GPU-hr
                found[gpu_id] = price
        except (ValueError, IndexError):
            continue
    return found


def fetch_azure_pricing():
    """Azure Retail Prices API, one exact VM size per GPU.

    The previous version matched skuName prefixes ("ND96" + "H100") in eastus
    and took the median of every row that matched. That pooled Linux with
    Windows rows and the InfiniBand ND96isr size with the non-IB ND96is/isf
    sizes, giving $11.61/GPU-hr for H100 -- a price Azure lists nowhere (Linux
    ND96isr_H100_v5 is $98.32/8 = $12.29). The same prefix match published the
    Windows price of the *40GB* ND96asr_A100_v4 as the A100 80GB rate, and H200
    / MI300X were missing because eastus does not offer them.

    Now: an exact armSkuName per GPU, Linux pay-as-you-go rows only, and the
    first region in _AZURE_REGIONS that offers the size.
    """
    log_info("Fetching Azure Retail Prices API...")
    base = "https://prices.azure.com/api/retail/prices"
    result = {}
    for arm_sku, gpu_id, gpus_per_vm in _AZURE_SKUS:
        for region in _AZURE_REGIONS:
            filt = f"armSkuName eq '{arm_sku}' and armRegionName eq '{region}'"
            body = None
            for attempt in range(3):
                try:
                    status, body = http_get(
                        base, params={"$filter": filt, "currencyCode": "USD"}, timeout=25
                    )
                except Exception:
                    status, body = None, None
                if status == 200:
                    break
                body = None
                time.sleep(1.5 * (attempt + 1))
            if body is None:
                continue
            try:
                items = json.loads(body).get("Items", [])
            except json.JSONDecodeError:
                continue
            on_demand, spot, res = [], [], {1: [], 3: []}
            for it in items:
                product = it.get("productName") or ""
                meter = (it.get("meterName") or "").lower()
                if "windows" in product.lower() or "dedicated host" in product.lower():
                    continue
                up = it.get("retailPrice") or it.get("unitPrice")
                if not up or up <= 0:
                    continue
                up = float(up)
                term = (it.get("reservationTerm") or "").strip()
                if term:
                    # Reservation rows carry the whole-term total.
                    years = {"1 Year": 1, "3 Years": 3}.get(term)
                    if years:
                        res[years].append(up / (years * 8760) / gpus_per_vm)
                    continue
                if (it.get("type") or it.get("priceType") or "") != "Consumption":
                    continue
                if "low priority" in meter:
                    continue
                if "spot" in meter:
                    spot.append(up / gpus_per_vm)
                    continue
                on_demand.append(up / gpus_per_vm)
            if not on_demand:
                continue  # size not offered here; try the next region
            rates = {
                "on_demand": round(min(on_demand), 4),
                "instance": f"{arm_sku.replace('Standard_', '')} ({region})",
            }
            cheap_spot = [s for s in spot if s < rates["on_demand"] * 0.95]
            if cheap_spot:
                rates["spot"] = round(min(cheap_spot), 4)
            for years, key in ((1, "reserved_1yr"), (3, "reserved_3yr")):
                if res[years]:
                    rates[key] = round(min(res[years]), 4)
            result[gpu_id] = rates
            break
    if not result:
        raise RuntimeError("Azure API returned no parseable pricing")
    log_ok("Azure", f"{len(result)} GPU types")
    return result


# (armSkuName, internal GPU id, GPUs per VM). Exact sizes, so a near-namesake
# (non-InfiniBand, 40GB, Windows) can never stand in for the one we mean.
_AZURE_SKUS = (
    ("Standard_ND96isr_H100_v5", "H100-SXM", 8),
    ("Standard_ND96isr_H200_v5", "H200", 8),
    ("Standard_ND128isr_NDR_GB200_v6", "GB200", 4),
    ("Standard_ND96amsr_A100_v4", "A100-80GB", 8),
    ("Standard_ND96asr_v4", "A100-40GB", 8),
    ("Standard_ND96isr_MI300X_v5", "MI300X", 8),
)
# Regions tried in order; the first that lists a size wins. eastus first for
# continuity with the published history, then the regions that carry H200 and
# MI300X.
_AZURE_REGIONS = ("eastus", "eastus2", "westus3")


def fetch_lambda_pricing():
    """Lambda on-demand prices, read from the structured pricing table.

    The page has one tab per cluster size (8x / 4x / 2x / 1x) and Lambda
    charges a different per-GPU rate for each. The old regex took the first
    dollar amount after each GPU name, so which size it got depended on page
    order: H100 SXM came out as the 4x rate ($4.69) while B200 was the 8x rate
    and GH200 / H100 PCIe the 1x rate. Now each tab is parsed with its size and
    every GPU is published at the largest size Lambda sells it in (8x where
    offered -- the size the other clouds in the grid are quoted at), with
    `cluster_size` recorded alongside.

    Lambda also posts price changes ahead of time ("These prices take effect
    November 16, 2026"); the effective date is recorded so the page can say so.
    """
    log_info("Fetching Lambda pricing...")
    url = "https://lambda.ai/service/gpu-cloud"
    status, body = http_get(url, headers={"User-Agent": "Mozilla/5.0 (pricing-bot)"}, timeout=20)
    if status != 200:
        raise RuntimeError(f"Lambda returned HTTP {status}")

    sizes = [int(m) for m in _re.findall(r'role="tab"[^>]*>\s*(\d+)x\s*</button>', body)]
    panels = _re.split(r'<div role="tabpanel"', body)[1:]
    if not sizes or len(panels) < len(sizes):
        raise RuntimeError("Lambda: pricing tabs not found -- page layout changed")

    effective = None
    m = _re.search(r"take effect\s+([A-Z][a-z]+ \d{1,2}, \d{4})", body)
    if m:
        try:
            effective = datetime.strptime(m.group(1), "%B %d, %Y").strftime("%Y-%m-%d")
        except ValueError:
            effective = None

    result = {}
    for size, panel in zip(sizes, panels):
        for row in _re.finditer(
            r'data-plan="([^"]+)".*?data-label="VRAM/GPU">\s*(\d+)\s*GB.*?'
            r'data-label="PRICE/GPU/HR\*?">\s*\$(\d+\.\d{2})',
            panel, _re.S,
        ):
            plan, vram, price = row.group(1), int(row.group(2)), float(row.group(3))
            gpu_id = _lambda_gpu_id(plan, vram)
            if not gpu_id:
                continue
            prev = result.get(gpu_id)
            if prev is None or size > prev["cluster_size"]:
                result[gpu_id] = {
                    "on_demand": price,
                    "instance": f"{size}x {_html.unescape(plan)}",
                    "cluster_size": size,
                    "effective_from": effective,
                }
    if not result:
        raise RuntimeError("Lambda: no prices parsed from pricing table")
    log_ok("Lambda", f"{len(result)} GPU types" + (f" (effective {effective})" if effective else ""))
    return result


def _lambda_gpu_id(plan, vram_gb):
    p = plan.upper()
    if "GH200" in p:
        return "GH200"
    if "B200" in p:
        return "B200"
    if "B300" in p:
        return "B300"
    if "H100" in p:
        return "H100-PCIe" if "PCIE" in p else "H100-SXM"
    if "A100" in p:
        if vram_gb >= 80:
            return "A100-PCIe" if "PCIE" in p else "A100-80GB"
        # 40GB PCIe has no spec entry of its own; only the SXM part maps.
        return None if "PCIE" in p else "A100-40GB"
    return None


def fetch_coreweave_pricing():
    """Scrape CoreWeave on-demand GPU prices.

    Page shows per-instance totals; we divide by GPU-count.
    """
    log_info("Fetching CoreWeave pricing...")
    url = "https://www.coreweave.com/pricing"
    status, body = http_get(url, headers={"User-Agent": "Mozilla/5.0 (pricing-bot)"}, timeout=20)
    if status != 200:
        raise RuntimeError(f"CoreWeave returned HTTP {status}")
    # (html_anchor, internal_gpu_id, gpus_per_instance)
    rows = [
        ("GB200 NVL72", "GB200", 4),
        ("HGX B300", "B300", 8),
        ("HGX B200", "B200", 8),
        ("HGX H200", "H200", 8),
        ("HGX H100", "H100-SXM", 8),
        ("A100", "A100-80GB", 8),
        ("L40S", "L40S", 8),
        ("GH200", "GH200", 1),
    ]
    result = {}
    for anchor, gpu_id, gpus in rows:
        m = _re.search(_re.escape(anchor), body)
        if not m:
            continue
        chunk = body[m.start():m.start() + 2500]
        price_m = _re.search(r"On-Demand Price:\s*\$(\d+\.\d{2})", chunk)
        if not price_m:
            # Fall back to any dollar amount within 500 chars
            price_m = _re.search(r"\$(\d+\.\d{2})", chunk[:500])
        if not price_m:
            continue
        try:
            per_gpu = float(price_m.group(1)) / gpus
            if 0.2 <= per_gpu <= 100:
                # keep lowest observed
                if gpu_id not in result or per_gpu < result[gpu_id]:
                    result[gpu_id] = per_gpu
        except ValueError:
            continue
    if not result:
        raise RuntimeError("CoreWeave: no prices parsed from HTML")
    log_ok("CoreWeave", f"{len(result)} GPU types")
    return result


def fetch_together_pricing():
    """Scrape Together.ai GPU-cluster on-demand prices.

    The pricing page carries tables that all mention `HGX <gpu>`:

      1. Dedicated Inference -- managed single-tenant endpoints (H100 $5.49,
         B200 $9.29). A different product; not a raw GPU rental. No header row.
      2. GPU Clusters, "Hardware | Preemptible | ON-Demand | Reserved" over a
         second header row "Pay as you go | Pay as you go | 3-30 days | ...".
      3. A one-row B200 promo table, no header.

    A plain `HGX <gpu> ... $x.xx` regex matches table 1 first, which is how the
    published H100 rate drifted to $5.49. Later "first dollar in the row" was
    used, which silently became the Preemptible rate ($1.99 vs $3.99 on-demand)
    once Together added that column ahead of On-Demand. So read the rate from
    the column whose header says on-demand, resolved through rowspan/colspan,
    and skip any table that has no such column.
    """
    log_info("Fetching Together.ai HGX cluster pricing...")
    url = "https://www.together.ai/pricing"
    status, body = http_get(url, headers={"User-Agent": "Mozilla/5.0 (pricing-bot)"}, timeout=20)
    if status != 200:
        raise RuntimeError(f"Together returned HTTP {status}")

    def preceding_text(upto, raw_window=30000, text_window=2000):
        # Window over *visible* text, not raw HTML: since 2026-12-02 an inline
        # embed script sits between the "GPU Clusters" heading and its table,
        # pushing the heading out of a 2000-char raw window and failing every
        # run. Strip scripts/styles first, then keep the last 2000 text chars.
        pre = body[max(0, upto - raw_window):upto]
        pre = _re.sub(r"<script.*?</script>", " ", pre, flags=_re.IGNORECASE | _re.DOTALL)
        pre = _re.sub(r"<style.*?</style>", " ", pre, flags=_re.IGNORECASE | _re.DOTALL)
        text = _re.sub(r"\s+", " ", _html.unescape(_re.sub(r"<[^>]+>", " ", pre))).lower()
        return text[-text_window:]

    anchors = [("B300", "HGX B300"), ("B200", "HGX B200"), ("H200", "HGX H200"),
               ("H100-SXM", "HGX H100")]
    result = {}
    for match in _re.finditer(r"<table[^>]*>.*?</table>", body, _re.IGNORECASE | _re.DOTALL):
        table = match.group(0)
        if "HGX" not in table:
            continue
        # Belt and braces: the table must also sit under "GPU Clusters", not
        # "Dedicated Inference", in case the latter ever grows a header row.
        pre = preceding_text(match.start())
        cluster_at = pre.rfind("gpu cluster")
        dedicated_at = pre.rfind("dedicated inference")
        if cluster_at < 0 or cluster_at < dedicated_at:
            continue
        labels, rows = html_table_by_header(table)
        od_col = next((l for l in labels
                       if _re.sub(r"[^a-z]", "", l.split("|")[0].lower()) == "ondemand"), None)
        if od_col is None or not labels:
            continue
        for row in rows:
            name = row.get(labels[0], "")
            for gpu_id, anchor in anchors:
                if anchor.lower() not in name.lower():
                    continue
                # The cell also holds a live "Checking..." availability badge;
                # the rate is the dollar amount in it ("—" = not offered).
                pm = _re.search(r"\$(\d+\.\d{2})", row.get(od_col, ""))
                if not pm:
                    break
                price = float(pm.group(1))
                if 0.05 <= price <= 500:
                    result[gpu_id] = price
                break

    if not result:
        raise RuntimeError("Together: no GPU-cluster on-demand prices parsed from HTML")
    log_ok("Together", f"{len(result)} GPU types")
    return result


def fetch_aws_pricing():
    """AWS pricing: EC2 on-demand prices via the public pricing JSON endpoint.

    The full offers file is huge, so we use a per-region bulk endpoint for US East.
    Falls back to hardcoded if the JSON layout changes.
    """
    log_info("Fetching AWS pricing (us-east-1 bulk)...")
    url = (
        "https://pricing.us-east-1.amazonaws.com/offers/v1.0/aws/AmazonEC2/"
        "current/us-east-1/index.json"
    )
    try:
        status, body = http_get(url, timeout=45)
    except Exception as exc:
        raise RuntimeError(f"AWS pricing fetch failed: {exc}")
    if status != 200:
        raise RuntimeError(f"AWS returned HTTP {status}")

    try:
        doc = json.loads(body)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"AWS JSON parse failed: {exc}")

    products = doc.get("products", {})
    terms = doc.get("terms", {}).get("OnDemand", {})
    reserved_terms = doc.get("terms", {}).get("Reserved", {})

    # instance_type -> (internal GPU id, GPUs per VM)
    instance_map = {
        "p5.48xlarge": ("H100-SXM", 8),
        "p5e.48xlarge": ("H200", 8),
        "p5en.48xlarge": ("H200", 8),
        "p6-b200.48xlarge": ("B200", 8),
        "p6-b300.48xlarge": ("B300", 8),
        "p4d.24xlarge": ("A100-40GB", 8),
        "p4de.24xlarge": ("A100-80GB", 8),
        "g5.48xlarge": ("A10G", 8),
        "g6.48xlarge": ("L4", 8),
        "g6e.48xlarge": ("L40S", 8),
        # T4 was only ever a hardcoded fallback here (g4dn.xlarge, frozen since
        # 2026-07-28). The 4-GPU g4dn.12xlarge is the multi-GPU size, matching
        # how every other row is quoted.
        "g4dn.12xlarge": ("T4", 4),
    }

    # Map sku -> instance_type for products with Linux/Shared tenancy/No pre-install
    sku_to_instance = {}
    for sku, p in products.items():
        attrs = p.get("attributes", {})
        if (
            attrs.get("tenancy") == "Shared"
            and attrs.get("operatingSystem") == "Linux"
            and attrs.get("preInstalledSw") == "NA"
            and attrs.get("capacitystatus") == "Used"
        ):
            it = attrs.get("instanceType")
            if it in instance_map:
                sku_to_instance[sku] = it

    def reserved_rate(sku, years):
        """Effective $/hr for a Standard RI over `years`, No Upfront preferred.

        Standard (not Convertible) No Upfront is the closest thing AWS has to a
        like-for-like committed rate: no capital outlay, so it compares
        directly against on-demand. Fall back to the other purchase options,
        amortising any upfront over the term.
        """
        want = f"{years}yr"
        best = None
        for _oid, term in (reserved_terms.get(sku) or {}).items():
            ta = term.get("termAttributes", {})
            if ta.get("LeaseContractLength") != want:
                continue
            if ta.get("OfferingClass") != "standard":
                continue
            upfront = hourly = 0.0
            for _pid, pd in (term.get("priceDimensions") or {}).items():
                try:
                    val = float(pd.get("pricePerUnit", {}).get("USD", 0))
                except (TypeError, ValueError):
                    continue
                if pd.get("unit") == "Quantity":
                    upfront = val
                elif pd.get("unit") == "Hrs":
                    hourly = val
            effective = hourly + upfront / (years * 8760)
            if effective <= 0:
                continue
            prefer = ta.get("PurchaseOption") == "No Upfront"
            if best is None or (prefer and not best[1]) or (prefer == best[1] and effective < best[0]):
                best = (effective, prefer)
        return best[0] if best else None

    result = {}
    for sku, inst_type in sku_to_instance.items():
        offer = terms.get(sku, {})
        for _oid, odata in offer.items():
            pds = odata.get("priceDimensions", {})
            for _pid, pd in pds.items():
                price = pd.get("pricePerUnit", {}).get("USD")
                if not price:
                    continue
                try:
                    p = float(price)
                except ValueError:
                    continue
                if p <= 0:
                    continue
                gpu_id, gpus = instance_map[inst_type]
                rates = {"on_demand": round(p / gpus, 4), "instance": inst_type}
                for years, key in ((1, "reserved_1yr"), (3, "reserved_3yr")):
                    rr = reserved_rate(sku, years)
                    # Newer instance families (p6-*) have no RI terms yet. No
                    # rate is the honest answer; a discount guess is not.
                    if rr:
                        rates[key] = round(rr / gpus, 4)
                prev = result.get(gpu_id)
                if not prev or rates["on_demand"] < prev["on_demand"]:
                    result[gpu_id] = rates

    if not result:
        raise RuntimeError("AWS: no prices parsed from index.json")
    log_ok("AWS", f"{len(result)} GPU types")
    return result


# machine type -> every per-GPU rate on GCP's table (on-demand, spot, CUDs,
# DWS Flex-start / Calendar), filled by fetch_gcp_pricing for reserved_market.
GCP_ALL_RATES = {}


def fetch_gcp_pricing():
    """GCP accelerator-optimized rates, parsed by column.

    The table carries several rates per machine type, and its columns are:

        Machine type | GPU | Components | Price | DWS Flex-start | DWS Calendar
        | Current Spot | Compute Resource CUDs - 1 Year | ... - 3 Year

    The old parser took the first dollar amount after the machine type. That
    silently read the wrong column whenever "Price" was N/A: a4-highgpu-8g has
    no published on-demand rate, so B200 was published at $8.055/GPU-hr, which
    is really the DWS Flex-start price. Match the header row, then read cells
    by index -- and leave a GPU out entirely when its on-demand cell is N/A
    rather than substituting the next number along.

    Returns {gpu_id: {"on_demand": x, "spot": y, "reserved_1yr": z,
    "reserved_3yr": w}} with missing rates omitted.
    """
    log_info("Fetching GCP accelerator-optimized pricing...")
    url = "https://cloud.google.com/products/compute/pricing/accelerator-optimized"
    status, body = http_get(url, headers={"User-Agent": "Mozilla/5.0 (pricing-bot)"}, timeout=30)
    if status != 200:
        raise RuntimeError(f"GCP returned HTTP {status}")

    # machine_type -> (gpu_id, gpus_per_vm)
    wanted = {
        "a3-highgpu-8g": ("H100-SXM", 8),
        "a3-ultragpu-8g": ("H200", 8),
        "a4-highgpu-8g": ("B200", 8),
        "a2-ultragpu-8g": ("A100-80GB", 8),
        "a2-highgpu-8g": ("A100-40GB", 8),
        "g2-standard-96": ("L4", 8),
    }
    # our key -> substring of the column header
    COLUMNS = {
        "on_demand": "price (usd)",
        "spot": "current spot",
        "reserved_1yr": "cuds - 1 year",
        "reserved_3yr": "cuds - 3 year",
        "dws_flex": "flex-start",
        "dws_calendar": "calendar",
    }

    def cells(row_html):
        raw = _re.findall(r"<t[dh][^>]*>(.*?)</t[dh]>", row_html, _re.IGNORECASE | _re.DOTALL)
        return [_re.sub(r"\s+", " ", _html.unescape(_re.sub(r"<[^>]+>", " ", c))).strip() for c in raw]

    def money(cell):
        if not cell or "n/a" in cell.lower():
            return None
        m = _re.search(r"\$\s*([\d,]+\.?\d*)", cell)
        return float(m.group(1).replace(",", "")) if m else None

    result = {}
    for table in _re.findall(r"<table[^>]*>.*?</table>", body, _re.IGNORECASE | _re.DOTALL):
        rows = _re.findall(r"<tr[^>]*>(.*?)</tr>", table, _re.IGNORECASE | _re.DOTALL)
        if not rows:
            continue
        header = [c.lower() for c in cells(rows[0])]
        idx = {}
        for key, needle in COLUMNS.items():
            for i, col in enumerate(header):
                if needle in col:
                    idx[key] = i
                    break
        if "on_demand" not in idx:
            continue
        for row in rows[1:]:
            cs = cells(row)
            if not cs:
                continue
            mt = cs[0].strip()
            if mt not in wanted:
                continue
            gpu_id, gpus = wanted[mt]
            rates = {"instance": mt}
            for key, i in idx.items():
                val = money(cs[i]) if i < len(cs) else None
                if val is None:
                    continue
                per_gpu = val / gpus
                if 0.01 <= per_gpu <= 200:
                    rates[key] = round(per_gpu, 4)
            # Every column, including the DWS modes, for the reserved-market
            # view -- kept even when on-demand is N/A (a4-highgpu-8g).
            GCP_ALL_RATES[mt] = dict(rates, gpu=gpu_id, gpus=gpus)
            # No published on-demand rate means no listing. The other columns
            # are different products (Flex-start, Calendar), not a substitute.
            if "on_demand" not in rates:
                log_info(f"GCP: {mt} has no on-demand rate published, skipping")
                continue
            prev = result.get(gpu_id)
            core = {k: v for k, v in rates.items() if not k.startswith("dws_")}
            if not prev or core["on_demand"] < prev["on_demand"]:
                result[gpu_id] = core

    if not result:
        raise RuntimeError("GCP: no prices parsed from HTML")
    log_ok("GCP", f"{len(result)} GPU types")
    return result


# GPU name normalization map: maps external names to internal IDs
_GPU_NAME_MAP = {
    "RTX 4090": "RTX-4090",
    "RTX 5090": "RTX-5090",
    "GeForce RTX 4090": "RTX-4090",
    "GeForce RTX 5090": "RTX-5090",
    "A100 80GB": "A100-80GB",
    "A100 40GB": "A100-40GB",
    "A100-80GB SXM": "A100-80GB",
    "A100 PCIE 80GB": "A100-PCIe",
    "A100 PCIE 40GB": "A100-40GB",
    "A100 SXM 80GB": "A100-80GB",
    "A100 SXM 40GB": "A100-40GB",
    "A100_80GB": "A100-80GB",
    "A100_PCIE_80GB": "A100-80GB",
    "H100 SXM": "H100-SXM",
    "H100 PCIe": "H100-PCIe",
    "H100 80GB SXM": "H100-SXM",
    "H100_SXM": "H100-SXM",
    "H100_PCIE": "H100-PCIe",
    # H100 NVL (94GB PCIe) and H200 NVL (143GB PCIe) are distinct, cheaper parts
    # than the SXM modules. Folding them into H100-SXM / H200 let an NVL quote
    # be published as an SXM price -- on RunPod that put H100 SXM at $2.59 when
    # the SXM rate was $3.29. They have no spec entry, so they are dropped
    # rather than mislabelled.
    "H200": "H200",
    "H200 SXM": "H200",
    "B200": "B200",
    "L40S": "L40S",
    "L4": "L4",
    "T4": "T4",
    "MI300X": "MI300X",
    "MI250X": "MI250X",
    "Tesla T4": "T4",
    # A100 PCIe is a separate, cheaper part (300W, PCIe 4.0) from the SXM one
    # (400W, NVLink 3.0). Both were mapped to A100-80GB, so wherever PCIe was
    # the cheaper of the two it was published as the SXM price -- RunPod showed
    # $1.39 when its A100 SXM rate was $1.59.
    "A100 PCIE": "A100-PCIe",
    "A100 PCIe": "A100-PCIe",
    "A100 SXM": "A100-80GB",
    "A100-SXM4-80GB": "A100-80GB",
    "A100-SXM4-40GB": "A100-40GB",
    "A100-PCIE-80GB": "A100-PCIe",
    "A100-PCIE-40GB": "A100-40GB",
    "H100 80GB HBM3": "H100-SXM",
    "H100-SXM5-80GB": "H100-SXM",
    "H100-PCIE-80GB": "H100-PCIe",
    "MI300X": "MI300X",
    "MI325X": "MI325X",
    "B200": "B200",
    "B300": "B300",
    "GB200": "GB200",
}


# Parts we deliberately do not track, because the substring fallback below would
# otherwise resolve them to a neighbour and publish the wrong card's price:
#   "H200 NVL" / "H100 NVL" -> cheaper PCIe parts, not the SXM modules
#   "L40"                   -> would fall through to "L4"
#   "... MIG ..."           -> a Multi-Instance GPU partition, not a GPU
#
# The MIG case is the third time a partial SKU has been published as a whole
# card, and the worst: "B300 MIG 34GB" is 34GB carved out of a 288GB board, and
# because the cheapest listing wins, its $0.50 was published as the price of a
# B300 whose real secure rate is $7.89. A fraction of a GPU is not a cheap GPU.
_GPU_NAME_UNTRACKED = ("NVL", "L40", "MIG")


def normalize_gpu_name(name):
    """Try to map an external GPU name to our internal ID."""
    if not name:
        return None
    # Direct lookup
    if name in _GPU_NAME_MAP:
        return _GPU_NAME_MAP[name]
    # Case-insensitive
    name_upper = name.upper().strip()
    for ext, internal in _GPU_NAME_MAP.items():
        if ext.upper() == name_upper:
            return internal
    if any(_re.search(rf"\b{tok}\b", name_upper) for tok in _GPU_NAME_UNTRACKED):
        return None
    # Substring matching, longest key first -- "A100 SXM 40GB" must not resolve
    # via the shorter "A100 SXM" key, and "RTX 4090 Ti" must not beat "RTX 4090".
    for ext, internal in sorted(_GPU_NAME_MAP.items(), key=lambda kv: -len(kv[0])):
        if ext.upper() in name_upper:
            return internal
    return None


def get_hardcoded_fallback_prices():
    """Last-known-good prices for provider/GPU pairs with no usable live feed.

    Every figure here was verified against the provider's own published pricing
    on VERIFIED_ON. This table is a *floor*, not a source of truth: it is only
    written when an entry has no live-sourced price at all (see the guard in
    merge_live_pricing_into_data), and it must never contain a price nobody
    publishes. The previous table carried invented entries -- FluidStack B200/
    B300, Azure H200/B200/B300/MI300X, CoreWeave B300 -- for hardware those
    providers do not sell, and its cloud prices ran 24-69% below list, which is
    how a single failed scrape could understate a whole provider.
    """
    # Bump this whenever a price below is re-checked against the provider.
    VERIFIED_ON = "2026-07-28"
    return {
        # AWS EC2 on-demand, us-east-1 (per-GPU = instance price / GPU count).
        # Cross-checked against the AWS bulk pricing API and instances.vantage.sh.
        "AWS": {
            "last_verified": VERIFIED_ON,
            "source": "hardcoded_fallback",
            "gpus": {
                "B300": {"price_per_gpu_hr": 17.802},      # p6-b300.48xlarge $142.416/8
                "B200": {"price_per_gpu_hr": 14.242},      # p6-b200.48xlarge $113.934/8
                "H200": {"price_per_gpu_hr": 7.912},       # p5en.48xlarge
                "H100-SXM": {"price_per_gpu_hr": 6.880},   # p5.48xlarge $55.04/8
                "A100-80GB": {"price_per_gpu_hr": 3.431},  # p4de.24xlarge
                "A100-40GB": {"price_per_gpu_hr": 2.745},  # p4d.24xlarge
                "L40S": {"price_per_gpu_hr": 3.766},       # g6e
                "L4": {"price_per_gpu_hr": 1.669},         # g6
                "T4": {"price_per_gpu_hr": 0.526},         # g4dn.xlarge
            },
        },
        # Google Cloud on-demand, us-central1.
        "GCP": {
            "last_verified": VERIFIED_ON,
            "source": "hardcoded_fallback",
            "gpus": {
                # No B200: Google publishes no on-demand rate for a4-highgpu-8g.
                # The 8.055 that used to sit here was $64.44/8 -- the DWS
                # Flex-start price, a different product, picked up by a parser
                # that took the first dollar amount in the row. It survived the
                # parser fix because this table put it straight back.
                "H200": {"price_per_gpu_hr": 10.601},      # a3-ultragpu-8g
                "H100-SXM": {"price_per_gpu_hr": 11.061},  # a3-highgpu-8g
                "A100-80GB": {"price_per_gpu_hr": 5.069},  # a2-ultragpu-1g
                "A100-40GB": {"price_per_gpu_hr": 3.673},  # a2-highgpu-1g
                "L4": {"price_per_gpu_hr": 1.000},         # g2-standard
                # No T4. $0.35 was the bare GPU attach price for an N1 VM, while
                # every other GCP figure is a whole machine / GPU count, and the
                # accelerator-optimized page the scraper reads has no T4 row --
                # so the constant could never be refreshed and only ever showed
                # up stale. The orphan prune below withdraws the old entry.
            },
        },
        # Azure Retail Prices API, eastus. Azure does not publish retail pricing
        # for H200 / B200 / B300 / MI300X / MI325X / L40S in this region, so
        # they are deliberately absent rather than guessed.
        "Azure": {
            "last_verified": "2026-11-09",
            "source": "hardcoded_fallback",
            "gpus": {
                "GB200": {"price_per_gpu_hr": 27.040},     # ND128isr_NDR_GB200_v6 $108.16/4 (Linux)
                "H100-SXM": {"price_per_gpu_hr": 12.290},  # ND96isr_H100_v5 $98.32/8 (Linux)
                "A100-80GB": {"price_per_gpu_hr": 4.096},  # ND96amsr_A100_v4 $32.77/8 (Linux)
                "H200": {"price_per_gpu_hr": 10.600},      # ND96isr_H200_v5 $84.80/8, eastus2
                "MI300X": {"price_per_gpu_hr": 6.000},     # ND96isr_MI300X_v5 $48.00/8, eastus2
            },
        },
        # Lambda public on-demand list, largest cluster size sold (8x where offered).
        "Lambda": {
            "last_verified": "2026-11-09",
            "source": "hardcoded_fallback",
            "gpus": {
                "B200": {"price_per_gpu_hr": 7.690},       # 8x
                "H100-SXM": {"price_per_gpu_hr": 4.590},   # 8x
                "A100-80GB": {"price_per_gpu_hr": 3.190},  # 8x
                "H100-PCIe": {"price_per_gpu_hr": 3.790},  # 1x only
                "GH200": {"price_per_gpu_hr": 2.590},      # 1x only
            },
        },
        # CoreWeave public on-demand rates.
        "CoreWeave": {
            "last_verified": VERIFIED_ON,
            "source": "hardcoded_fallback",
            "gpus": {
                "GB200": {"price_per_gpu_hr": 10.500},
                "B200": {"price_per_gpu_hr": 8.600},
                "GH200": {"price_per_gpu_hr": 6.500},
                "H200": {"price_per_gpu_hr": 6.305},
                "H100-SXM": {"price_per_gpu_hr": 6.155},
                "A100-80GB": {"price_per_gpu_hr": 2.700},
                "L40S": {"price_per_gpu_hr": 2.250},
            },
        },
        # Together.ai GPU-cluster on-demand rates, read from its published price
        # list (the HTML scraper is unreliable). It does not publish A100 or
        # GB200/GB300 rates -- those are quote-only, so they are absent here.
        "Together": {
            "last_verified": VERIFIED_ON,
            "source": "hardcoded_fallback",
            "gpus": {
                "B200": {"price_per_gpu_hr": 8.19},
                "H200": {"price_per_gpu_hr": 5.99},
                "H100-SXM": {"price_per_gpu_hr": 3.99},
            },
        },
        # FluidStack was here. It no longer publishes a self-serve price list,
        # so there is nothing to fall back to -- see the retired-provider note
        # in merge_live_pricing_into_data.
    }


# Committed / interruptible rates a fetcher may return alongside on-demand.
# Absent means the provider does not publish one, which is a fact worth
# showing; it is never filled in with a modelled discount.
_RATE_KEYS = (("spot", "spot_hr"), ("reserved_1yr", "reserved_1yr_hr"),
              ("reserved_3yr", "reserved_3yr_hr"))


def _apply_scraped_prices(providers, provider_key, prices, source_tag, tracked_specs, now):
    """Merge scraped prices into providers[provider_key].gpus.

    `prices` maps gpu_id to either a bare on-demand float (older fetchers) or a
    {"on_demand": x, "spot": y, "reserved_1yr": z, "reserved_3yr": w} dict.
    """
    if not prices:
        return
    if provider_key not in providers:
        providers[provider_key] = {
            "provider_name": provider_key,
            "type": "cloud",
            "gpus": {},
        }
    prov = providers[provider_key]
    prov_gpus = prov.setdefault("gpus", {})

    # A successful fetch that omits a GPU is evidence the provider no longer
    # lists it -- not a fetch failure. Without this the entry sat there forever
    # marked `stale: true` and kept being published: GCP's B200 stayed on the
    # grid at $8.055 after we established that Google publishes no on-demand
    # price for a4-highgpu-8g and that $8.055 was the DWS Flex-start rate read
    # from the wrong column. Only prune what this same source put there;
    # fallbacks and other sources are not ours to withdraw.
    withdrawn = [
        gpu_id for gpu_id, entry in prov_gpus.items()
        if entry.get("source") == source_tag and gpu_id not in prices
    ]
    for gpu_id in withdrawn:
        prov_gpus.pop(gpu_id, None)
    if withdrawn:
        log_info(f"{provider_key}: no longer listed, removed {', '.join(sorted(withdrawn))}")

    for gpu_id, value in prices.items():
        if gpu_id not in tracked_specs:
            continue
        rates = value if isinstance(value, dict) else {"on_demand": value}
        if rates.get("on_demand") is None:
            continue
        if gpu_id not in prov_gpus:
            prov_gpus[gpu_id] = {}
        entry = prov_gpus[gpu_id]
        entry["price_per_gpu_hr"] = round(float(rates["on_demand"]), 3)
        if rates.get("instance"):
            entry["instance"] = rates["instance"]
        for extra in ("cluster_size", "effective_from", "gpus_per_instance"):
            if rates.get(extra) is not None:
                entry[extra] = rates[extra]
            else:
                entry.pop(extra, None)
        for src_key, out_key in _RATE_KEYS:
            val = rates.get(src_key)
            if val is not None:
                entry[out_key] = round(float(val), 3)
            else:
                # Stop publishing last run's rate if the provider withdrew it.
                entry.pop(out_key, None)
        entry["source"] = source_tag
        entry["last_updated"] = now
        entry["last_verified"] = now
        entry.pop("stale", None)
        entry.pop("stale_since", None)
    prov["last_updated"] = now


def merge_live_pricing_into_data(
    data,
    vastai_prices,
    runpod_prices,
    azure_prices=None,
    lambda_prices=None,
    coreweave_prices=None,
    together_prices=None,
    aws_prices=None,
    gcp_prices=None,
    extra_prices=None,
):
    """Merge live pricing data into the providers section of data.json.

    `extra_prices` maps provider key -> (provider_name, source_tag, prices)
    for the fetchers in extra_providers.py.
    """
    now = datetime.now(timezone.utc).isoformat()
    providers = data.get("providers", {})

    # Drop providers we no longer track.
    #
    # FluidStack retired 2026-08-20: it has taken down its public price list
    # (fluidstack.io/pricing 404s) and now sells contracted capacity rather
    # than self-serve instances. Its last figures were constants copied from
    # third-party aggregators, and because they were the lowest numbers in the
    # set they were being published as the cheapest listed H100 ($2.10) and
    # H200 ($2.30) on the dashboard -- a price nobody could actually book, in
    # the one column readers trust most. No public rate, no listing.
    # Oracle was retired here when its figures were hand-copied constants; it
    # is back as a live source (OCI's public price-list API, extra_providers).
    for retired in ("FluidStack",):
        providers.pop(retired, None)

    # -- Vast.ai --
    if vastai_prices:
        vast_prov = None
        for pk, pv in providers.items():
            if "vast" in pk.lower() or "vast" in pv.get("provider_name", "").lower():
                vast_prov = pv
                break
        if vast_prov is None:
            providers["Vast.ai"] = {"provider_name": "Vast.ai", "type": "marketplace", "gpus": {}}
            vast_prov = providers["Vast.ai"]
        vast_gpus = vast_prov.setdefault("gpus", {})
        tracked = set(data.get("specs", {}).keys())
        withdrawn = []
        for internal, info in vastai_prices.items():
            if internal not in tracked:
                continue
            if not info.get("min_price"):
                # The query worked but returned too few offers to call a price.
                # Withdraw rather than carry last week's number forward.
                if vast_gpus.pop(internal, None) is not None:
                    withdrawn.append(f"{internal} ({info.get('num_offers', 0)} offers)")
                continue
            gpu_entry = vast_gpus.setdefault(internal, {})
            gpu_entry["price_per_gpu_hr"] = info["min_price"]
            gpu_entry["low_price"] = info.get("low_price")
            gpu_entry["median_price"] = info.get("median_price")
            gpu_entry["num_offers"] = info["num_offers"]
            gpu_entry["price_basis"] = (
                f"25th percentile of {info['num_offers']} cheapest verified "
                f"on-demand offers"
            )
            gpu_entry["source"] = "vastai_api"
            gpu_entry["last_updated"] = now
            gpu_entry["last_verified"] = now
            gpu_entry.pop("stale", None)
            gpu_entry.pop("stale_since", None)
        if withdrawn:
            log_info(f"Vast.ai: too few offers, withdrawn {', '.join(withdrawn)}")
        vast_prov["last_updated"] = now

    # -- RunPod --
    if runpod_prices:
        rp_prov = None
        for pk, pv in providers.items():
            if "runpod" in pk.lower() or "runpod" in pv.get("provider_name", "").lower():
                rp_prov = pv
                break
        if rp_prov is None:
            providers["RunPod"] = {"provider_name": "RunPod", "type": "marketplace", "gpus": {}}
            rp_prov = providers["RunPod"]
        rp_gpus = rp_prov.setdefault("gpus", {})
        tracked = set(data.get("specs", {}).keys())
        for ext_name, info in runpod_prices.items():
            internal = normalize_gpu_name(ext_name)
            if not internal or internal not in tracked:
                continue
            if info.get("on_demand_price") is None:
                continue
            if internal not in rp_gpus:
                rp_gpus[internal] = {}
            gpu_entry = rp_gpus[internal]
            # Several RunPod SKUs collapse to one internal id (A100 PCIe and
            # A100 SXM both land on A100-80GB). Dict order decided the winner
            # before; take the cheapest published rate so the result is stable.
            already = gpu_entry.get("price_per_gpu_hr")
            if (
                already is not None
                and gpu_entry.get("last_updated") == now
                and already <= info["on_demand_price"]
            ):
                continue
            gpu_entry["price_per_gpu_hr"] = info["on_demand_price"]
            gpu_entry["source"] = "runpod_api"
            gpu_entry["last_updated"] = now
            gpu_entry["last_verified"] = now
            gpu_entry.pop("stale", None)
            gpu_entry.pop("stale_since", None)
            if info.get("tier"):
                gpu_entry["tier"] = info["tier"]
            if info.get("community_price") is not None:
                gpu_entry["community_price"] = info["community_price"]
            else:
                gpu_entry.pop("community_price", None)
            if info.get("spot_price") is not None:
                gpu_entry["spot_price"] = info["spot_price"]
            else:
                gpu_entry.pop("spot_price", None)
            if info.get("memory_gb"):
                gpu_entry["memory_gb"] = info["memory_gb"]
        rp_prov["last_updated"] = now

    # -- Scraped/API-fetched providers --
    tracked = set(data.get("specs", {}).keys())
    _apply_scraped_prices(providers, "Azure", azure_prices, "azure_retail_api", tracked, now)
    _apply_scraped_prices(providers, "Lambda", lambda_prices, "lambda_scrape", tracked, now)
    _apply_scraped_prices(providers, "CoreWeave", coreweave_prices, "coreweave_scrape", tracked, now)
    _apply_scraped_prices(providers, "Together", together_prices, "together_scrape", tracked, now)
    _apply_scraped_prices(providers, "AWS", aws_prices, "aws_pricing_api", tracked, now)
    _apply_scraped_prices(providers, "GCP", gcp_prices, "gcp_scrape", tracked, now)
    for prov_key, (prov_name, source_tag, prices) in (extra_prices or {}).items():
        if not prices:
            continue
        _apply_scraped_prices(providers, prov_key, prices, source_tag, tracked, now)
        providers[prov_key]["provider_name"] = prov_name
        providers[prov_key]["type"] = "cloud"

    # -- Hardcoded fallbacks for providers without free APIs --
    # Only fill in GPUs that no live source has already populated this run.
    live_sources = {
        "vastai_api", "runpod_api", "azure_retail_api", "lambda_scrape",
        "coreweave_scrape", "together_scrape", "aws_pricing_api", "gcp_scrape",
    } | {tag for _fn, _name, tag in EXTRA_PROVIDERS.values()}
    fallbacks = get_hardcoded_fallback_prices()
    for provider_key, fb_data in fallbacks.items():
        if provider_key not in providers:
            providers[provider_key] = {
                "provider_name": provider_key,
                "type": "cloud",
                "gpus": {},
            }
        prov = providers[provider_key]
        existing_gpus = prov.setdefault("gpus", {})
        for gpu_id, gpu_info in fb_data["gpus"].items():
            if gpu_id not in existing_gpus:
                existing_gpus[gpu_id] = {}
            existing_entry = existing_gpus[gpu_id]
            # Never downgrade a real, provider-sourced price to a constant. The
            # old guard only protected a scrape from *this* run, so any transient
            # scraper failure replaced a verified API price with a hardcoded one
            # -- and those constants run 24-69% below real list prices, so a
            # single failed fetch silently understated a whole provider. Keep the
            # last real price and mark it stale instead.
            if existing_entry.get("source") in live_sources and existing_entry.get("price_per_gpu_hr"):
                continue  # staleness is decided once, below, for every provider
            existing_entry["price_per_gpu_hr"] = gpu_info["price_per_gpu_hr"]
            existing_entry["source"] = "hardcoded_fallback"
            existing_entry["last_verified"] = fb_data["last_verified"]
            existing_entry.pop("stale", None)

        # Mirror of the prune in _apply_scraped_prices. Dropping a bad constant
        # from the table above is not enough on its own: the entry it wrote on
        # an earlier run is still sitting in data.json under the
        # hardcoded_fallback source, which also shields it from the live-fetch
        # prune. GCP's B200 survived two separate fixes that way. If we no
        # longer stand behind a constant, withdraw the price it produced.
        orphaned = [
            gpu_id for gpu_id, entry in existing_gpus.items()
            if entry.get("source") == "hardcoded_fallback" and gpu_id not in fb_data["gpus"]
        ]
        for gpu_id in orphaned:
            existing_gpus.pop(gpu_id, None)
        if orphaned:
            log_info(f"{provider_key}: withdrawn from fallback table, removed {', '.join(sorted(orphaned))}")

    _mark_stale_prices(providers, live_sources, now)
    data["providers"] = providers
    _mark_scraper_faults(data)

    # Every provider carries a last_updated so the Data tab can report its
    # freshness. Fallback-only providers (e.g. FluidStack) had none at all.
    for prov in providers.values():
        prov.setdefault("last_updated", now)
        # Retire the discount constants. reserved_1yr_discount /
        # reserved_3yr_discount / spot_discount were seeded once and never
        # fetched -- grep showed them being read in four places and written in
        # none -- yet they priced every reserved and spot figure on the site,
        # including the TCO break-even a buyer commits real money against.
        # Committed and interruptible rates now come from the provider's own
        # price list, per GPU, and are simply absent where none is published.
        for stale_key in ("reserved_1yr_discount", "reserved_3yr_discount", "spot_discount"):
            prov.pop(stale_key, None)

    # Record which providers actually publish term pricing, so the UI can say
    # "3 of 8" rather than implying the whole market offers a commitment.
    publishes = {"reserved_1yr_hr": [], "reserved_3yr_hr": [], "spot_hr": []}
    for prov_key, prov in providers.items():
        for key, names in publishes.items():
            if any(g.get(key) for g in (prov.get("gpus") or {}).values()):
                names.append(prov_key)
    data["rate_coverage"] = {
        "providers_total": len(providers),
        "reserved_1yr": sorted(publishes["reserved_1yr_hr"]),
        "reserved_3yr": sorted(publishes["reserved_3yr_hr"]),
        "spot": sorted(publishes["spot_hr"]),
        "note": (
            "Committed and spot rates are read from each provider's published "
            "price list. Providers absent from a list do not publish that rate "
            "publicly -- it is not shown as a discount off on-demand."
        ),
    }

    data["providers"] = providers
    return data


# ===================================================================
# 1b. RECALCULATE MATRIX, HISTORICAL, SPOT from provider prices
# ===================================================================

# A live price not re-confirmed this run is carried forward and flagged; past
# STALE_DROP_DAYS it is withdrawn. A fallback constant is flagged once its
# verification is older than FALLBACK_STALE_DAYS. Flagged prices stay visible
# in the provider table (with the flag) but are excluded from every derived
# figure -- matrix, spot, TCO, rankings.
STALE_DROP_DAYS = 14
FALLBACK_STALE_DAYS = 30


def _mark_stale_prices(providers, live_sources, now):
    now_dt = datetime.fromisoformat(now)
    dropped = []
    for prov_key, prov in providers.items():
        gpus = prov.get("gpus") or {}
        for gpu_id in list(gpus):
            entry = gpus[gpu_id]
            src = entry.get("source")
            if src in live_sources:
                seen = entry.get("last_updated")
                if seen == now:
                    entry.pop("stale", None)
                    entry.pop("stale_since", None)
                    continue
                try:
                    age = (now_dt - datetime.fromisoformat(seen)).days if seen else 999
                except ValueError:
                    age = 999
                if age > STALE_DROP_DAYS:
                    gpus.pop(gpu_id)
                    dropped.append(f"{prov_key}/{gpu_id}")
                    continue
                entry["stale"] = True
                entry["stale_since"] = (seen or "")[:10] or None
            elif src == "hardcoded_fallback":
                verified = entry.get("last_verified") or ""
                try:
                    v_dt = datetime.fromisoformat(verified[:10]).replace(tzinfo=timezone.utc)
                    age = (now_dt - v_dt).days
                except ValueError:
                    age = 999
                if age > FALLBACK_STALE_DAYS:
                    entry["stale"] = True
                    entry["stale_since"] = verified[:10] or None
                else:
                    entry.pop("stale", None)
                    entry.pop("stale_since", None)
    if dropped:
        log_info(f"Withdrawn after {STALE_DROP_DAYS} days unconfirmed: {', '.join(sorted(dropped))}")


def scraper_fault_state(data, since=None):
    """(open_pairs, closing_pairs) of (provider, gpu) under price_history.SCRAPER_FAULTS.

    Judged on the recorded daily history plus this run's provider prices, so
    a fix landing today closes its fault today (before build_price_history has
    recorded the day). `open_pairs` are listings whose current price is still
    the faulty reading; `closing_pairs` are those whose fault closed after
    `since` (the previous run's date) -- their move this run is the reader
    being repaired, not the market.
    """
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    days = dict(((data.get("price_history") or {}).get("days") or {}))
    snap = {}
    for prov_key, prov in (data.get("providers") or {}).items():
        for gpu_id, info in (prov.get("gpus") or {}).items():
            if info.get("price_per_gpu_hr") and info.get("source") != "hardcoded_fallback":
                snap.setdefault(prov_key, {})[gpu_id] = info["price_per_gpu_hr"]
    days[today] = snap
    open_pairs, closing_pairs = set(), set()
    for fault in SCRAPER_FAULTS:
        if fault["from"] > today:
            continue
        end = _fault_end(days, fault)
        pairs = {(fault["provider"], g) for g in fault["gpus"]}
        if not end or end > today:
            open_pairs |= pairs
        elif since is None or end > since:
            closing_pairs |= pairs
    return open_pairs, closing_pairs


def _mark_scraper_faults(data):
    """Flag listings inside an open scraper fault stale, so every derived
    figure (matrix, spot, TCO, term_structure, reserved_market) drops them the
    way it already drops stale prices. Without this Together's misread $1.99
    H100 fed the medians for as long as the fault stayed open."""
    open_pairs, _ = scraper_fault_state(data)
    providers = data.get("providers") or {}
    for prov_key, gpu_id in sorted(open_pairs):
        entry = ((providers.get(prov_key) or {}).get("gpus") or {}).get(gpu_id)
        if entry and entry.get("price_per_gpu_hr"):
            entry["stale"] = True
            entry["stale_reason"] = "scraper_fault"
    # A listing that left the fault drops the reason. Its `stale` flag needs
    # no undoing: _mark_stale_prices ran just before this and already decided
    # it from this run's fetch (cleared if re-confirmed, set if not).
    for prov_key, prov in providers.items():
        for gpu_id, entry in (prov.get("gpus") or {}).items():
            if entry.get("stale_reason") == "scraper_fault" and (prov_key, gpu_id) not in open_pairs:
                entry.pop("stale_reason", None)
    if open_pairs:
        log_info(f"Scraper fault open, excluded from derived figures: "
                 f"{', '.join(f'{p}/{g}' for p, g in sorted(open_pairs))}")
    return data


def _usable(entry):
    """A price that may feed derived figures: present, positive, not flagged."""
    price = entry.get("price_per_gpu_hr")
    return bool(price and price > 0 and not entry.get("stale"))


def recalculate_matrix(data):
    """Rebuild the matrix array from current providers + specs data.

    Value metrics (TFLOPS/$, VRAM/$) used to divide by the single cheapest
    listing anywhere, usually one marketplace offer -- so one mislabelled Vast
    host ($0.38 "A100 80GB") became the site-wide best value. They are now
    computed on the median across providers, and the cheapest dedicated-cloud
    and cheapest marketplace prices are reported separately. Stale and
    out-of-date fallback prices are excluded.
    """
    providers = data.get("providers", {})
    specs = data.get("specs", {})

    gpu_prices = {}  # gpu_id -> [{price, provider, type}]
    stale_counts = {}
    for prov_key, prov in providers.items():
        prov_type = prov.get("type", "cloud")
        prov_name = prov.get("provider_name", prov_key)
        for gpu_id, gpu_info in (prov.get("gpus") or {}).items():
            if not gpu_info.get("price_per_gpu_hr"):
                continue
            if not _usable(gpu_info):
                stale_counts[gpu_id] = stale_counts.get(gpu_id, 0) + 1
                continue
            gpu_prices.setdefault(gpu_id, []).append({
                "price": gpu_info["price_per_gpu_hr"], "provider": prov_name, "type": prov_type,
            })

    def _median(vals):
        vals = sorted(vals)
        n = len(vals)
        return vals[n // 2] if n % 2 else (vals[n // 2 - 1] + vals[n // 2]) / 2

    matrix = []
    for gpu_id, price_list in gpu_prices.items():
        spec = specs.get(gpu_id, {})
        prices_sorted = sorted(price_list, key=lambda x: x["price"])
        cheapest = prices_sorted[0]
        most_expensive = prices_sorted[-1]
        avg_price = round(sum(p["price"] for p in prices_sorted) / len(prices_sorted), 2)
        median_price = round(_median([p["price"] for p in prices_sorted]), 3)
        cloud = [p for p in prices_sorted if p["type"] != "marketplace"]
        market = [p for p in prices_sorted if p["type"] == "marketplace"]
        spread = round((most_expensive["price"] - cheapest["price"]) / cheapest["price"] * 100, 1) if cheapest["price"] > 0 else 0

        fp16 = spec.get("fp16_tflops", 0)
        vram = spec.get("vram_gb", 0)
        flops_per_dollar = round(fp16 / median_price, 1) if median_price > 0 and fp16 else 0
        vram_per_dollar = round(vram / median_price, 1) if median_price > 0 and vram else 0

        matrix.append({
            "gpu_id": gpu_id,
            "name": spec.get("name", gpu_id),
            "vendor": spec.get("vendor", "Unknown"),
            "vram_gb": spec.get("vram_gb"),
            "arch": spec.get("arch", ""),
            "tier": spec.get("tier", ""),
            "cheapest_price": cheapest["price"],
            "cheapest_provider": cheapest["provider"],
            "cheapest_provider_type": cheapest["type"],
            "cloud_low_price": cloud[0]["price"] if cloud else None,
            "cloud_low_provider": cloud[0]["provider"] if cloud else None,
            "marketplace_low_price": market[0]["price"] if market else None,
            "marketplace_low_provider": market[0]["provider"] if market else None,
            "most_expensive": most_expensive["price"],
            "avg_price": avg_price,
            "median_price": median_price,
            "num_providers": len(prices_sorted),
            "stale_excluded": stale_counts.get(gpu_id, 0),
            "price_spread_pct": spread,
            # Filled by apply_matrix_monthly_change once this run's
            # `historical` has been rebuilt.
            "monthly_change_pct": None,
            "flops_per_dollar": flops_per_dollar,
            "vram_per_dollar": vram_per_dollar,
            "value_basis": "median price across providers",
        })

    matrix.sort(key=lambda x: x["flops_per_dollar"], reverse=True)
    data["matrix"] = matrix
    log_ok("Matrix", f"{len(matrix)} GPUs recalculated from {len(providers)} providers")
    return data


def apply_matrix_monthly_change(data):
    """Set matrix[].monthly_change_pct from this run's rebuilt `historical`.

    Kept apart from recalculate_matrix because the matrix is built before
    price_history.rebuild_historical runs; computing it there read the
    previous run's monthly series. Call after build_price_history.
    """
    historical = data.get("historical") or {}
    for row in data.get("matrix") or []:
        hist = historical.get(row.get("gpu_id")) or {}
        periods = sorted(hist.keys())
        # price_history computes change_pct over the providers that priced the
        # GPU in both months (no provider-mix effect, no methodology breaks).
        # A ratio of the two `avg`s moved whenever a provider joined or left,
        # so it is not used as a fallback: null means "not comparable".
        latest = (hist[periods[-1]] or {}) if periods else {}
        row["monthly_change_pct"] = latest.get("change_pct")
    return data


def update_spot(data):
    """Refresh spot data from current provider prices and discounts."""
    providers = data.get("providers", {})
    spot = data.get("spot", {})

    # Collect per-GPU rates. Committed and spot rates come from the provider's
    # own price list where it publishes one -- see _RATE_KEYS. They used to be
    # derived by applying a per-provider discount constant to on-demand, but
    # those constants were carried forward from the original seed file and
    # nothing ever verified them: they were only ever read, never fetched. The
    # real spread is wider and less uniform than any constant (Azure spot runs
    # ~80% below on-demand, not the 40% that was assumed), and newer parts have
    # no committed rate at all.
    gpu_prices = {}
    for prov_key, prov in providers.items():
        for gpu_id, gpu_info in (prov.get("gpus") or {}).items():
            price = gpu_info.get("price_per_gpu_hr")
            if _usable(gpu_info):
                gpu_prices.setdefault(gpu_id, []).append({
                    "price": price,
                    "spot": gpu_info.get("spot_hr"),
                    "res1": gpu_info.get("reserved_1yr_hr"),
                    "res3": gpu_info.get("reserved_3yr_hr"),
                })

    for gpu_id, entries in gpu_prices.items():
        on_demand = [e["price"] for e in entries]
        # Only providers that publish a committed rate contribute one. A GPU
        # nobody publishes a term price for reports none, rather than a number
        # implying a discount that is not on offer anywhere.
        reserved_1yr = [e["res1"] for e in entries if e["res1"]]
        reserved_3yr = [e["res3"] for e in entries if e["res3"]]
        spot_rates = [e["spot"] for e in entries if e["spot"]]

        existing = spot.get(gpu_id, {})
        avg_od = round(sum(on_demand) / len(on_demand), 2)

        # quarterly_trend used to append on *every* run, so the "last 4
        # quarters" were really the last 4 runs -- a few updates in one day
        # flattened it and the header ticker's change-since read 0%. Track the
        # quarter each point belongs to and overwrite within the same quarter.
        trend = list(existing.get("quarterly_trend") or [])
        now = datetime.now(timezone.utc)
        quarter = f"{now.year}Q{(now.month - 1) // 3 + 1}"
        if existing.get("trend_quarter") == quarter and trend:
            trend[-1] = avg_od
        else:
            trend.append(avg_od)
        trend = trend[-4:]

        # Retired: bid / ask / spread_pct. Nothing trades against a provider
        # list price, so those three were a fixed percentage band painted
        # around the average and dressed up as an order book. Real quotes now
        # live in the prediction_markets section, which is an actual venue.
        # on_demand_low/avg/high already say what the listings do.

        def band(key):
            """Low / avg / high for a rate, plus the saving against the SAME
            providers' on-demand prices.

            Comparing a committed average taken over three providers against an
            on-demand average taken over eight measures basket composition, not
            the discount. Match them.
            """
            pairs = [(e[key], e["price"]) for e in entries if e[key]]
            if not pairs:
                return None
            rates = [r for r, _ in pairs]
            base = sum(od for _, od in pairs)
            return {
                "low": round(min(rates), 2),
                "avg": round(sum(rates) / len(rates), 2),
                "high": round(max(rates), 2),
                "savings_pct": round((1 - sum(rates) / base) * 100) if base else None,
                # On-demand over the SAME providers. Without it the committed
                # average looks dearer than on-demand whenever the cheap
                # marketplaces (which publish no term rate) drag the all-provider
                # on-demand average down -- H100-SXM reads $7.38 committed
                # against a $6.16 blended on-demand, which is a basket artefact,
                # not a price. Anything comparing levels must use this.
                "vs_ondemand": round(base / len(pairs), 2),
                "providers": len(pairs),
            }

        res1, res3, sp = band("res1"), band("res3"), band("spot")
        record = {
            "on_demand_low": round(min(on_demand), 2),
            "on_demand_avg": avg_od,
            "on_demand_high": round(max(on_demand), 2),
            "num_providers": len(entries),
            "quarterly_trend": trend,
            "trend_quarter": quarter,
        }
        # Absent means nobody publishes that rate for this GPU. Previously these
        # fell back to `existing`, which quietly resurrected the old modelled
        # numbers run after run.
        for prefix, vals in (("reserved_1yr", res1), ("reserved_3yr", res3), ("spot", sp)):
            if not vals:
                continue
            record[f"{prefix}_low"] = vals["low"]
            record[f"{prefix}_avg"] = vals["avg"]
            record[f"{prefix}_high"] = vals["high"]
            record[f"{prefix}_savings_pct"] = vals["savings_pct"]
            record[f"{prefix}_vs_ondemand"] = vals["vs_ondemand"]
            record[f"{prefix}_providers"] = vals["providers"]
        spot[gpu_id] = record

    # Drop GPUs no tracked provider prices any more, rather than leaving the
    # last known quote sitting there looking current.
    dropped = [g for g in list(spot) if g not in gpu_prices]
    for gpu_id in dropped:
        spot.pop(gpu_id, None)
        (data.get("forecasts") or {}).pop(gpu_id, None)
    if dropped:
        log_info(f"Spot: dropped {', '.join(dropped)} (no provider lists them)")

    data["spot"] = spot
    # Written here so it cannot drift from the code again: the stored text
    # still described bid/ask as a modelled spread months after those fields
    # were retired.
    data.setdefault("_meta", {}).setdefault("sections", {})["spot"] = {
        "basis": "derived",
        "detail": (
            "Aggregated from this run's usable provider list prices (stale and "
            "out-of-date fallback prices excluded). on_demand_low/avg/high span "
            "the providers listing each GPU. Spot and 1-/3-year committed bands "
            "appear only where a provider publishes that rate, and each saving "
            "is measured against on-demand over the SAME providers "
            "(*_vs_ondemand). No bid/ask: nothing trades against a list price; "
            "traded quotes are in prediction_markets."
        ),
    }
    log_ok("Spot", f"{len(gpu_prices)} GPUs refreshed")
    return data


def refresh_tco(data):
    """Point the TCO profiles at live cloud prices and rebuild commitment maths.

    Two bugs lived here. The commitment block sat in a second loop that read
    res1 / res3 / od / spot_rate left over from the *last* GPU of the first
    loop, so every profile's break-even came from another GPU's prices. And it
    divided the committed average (three hyperscalers) by the all-provider
    on-demand average (marketplaces included), which put H100's 1-year
    break-even at 121% utilisation and its saving at -203%. Each rate is now
    compared with on-demand over the same providers (spot.*_vs_ondemand), and
    a GPU nobody publishes a committed rate for gets none -- not a modelled one.
    """
    spot = data.get("spot") or {}
    specs = data.get("specs") or {}
    carbon_all = (data.get("sustainability") or {}).get("gpu_carbon") or {}
    synced = 0
    for gpu_id, tco in (data.get("tco") or {}).items():
        s = spot.get(gpu_id) or {}
        od = s.get("on_demand_avg")
        tco["cloud_on_demand_hr"] = od
        res1, res3, sp = s.get("reserved_1yr_avg"), s.get("reserved_3yr_avg"), s.get("spot_avg")
        tco["cloud_reserved_1yr_hr"] = res1
        tco["cloud_reserved_3yr_hr"] = res3
        tco["cloud_spot_hr"] = sp

        def _commit(rate, base):
            if not rate or not base:
                return None
            return {
                "rate": rate,
                "on_demand_same_providers": base,
                "breakeven_utilization_pct": round(rate / base * 100),
                "savings_at_utilization": {
                    f"{int(u * 100)}_pct": round((1 - (rate / u) / base) * 100)
                    for u in (0.4, 0.6, 0.8, 1.0)
                },
            }

        c1 = _commit(res1, s.get("reserved_1yr_vs_ondemand"))
        c3 = _commit(res3, s.get("reserved_3yr_vs_ondemand"))
        if c1 or c3 or sp:
            tco["commitment_basis"] = "published"
            tco["commitment"] = {
                "spot_rate": sp,
                "spot_savings_pct": s.get("spot_savings_pct"),
                "reserved_1yr": c1,
                "reserved_3yr": c3,
                # Kept for older readers of the flat fields.
                "reserved_1yr_rate": res1,
                "reserved_3yr_rate": res3,
                "breakeven_utilization_1yr_pct": c1["breakeven_utilization_pct"] if c1 else None,
                "breakeven_utilization_3yr_pct": c3["breakeven_utilization_pct"] if c3 else None,
            }
        else:
            tco["commitment_basis"] = "none"
            tco["commitment"] = None

        # Self-hosted side reads the single source of truth for each fact.
        spec = specs.get(gpu_id) or {}
        carbon = carbon_all.get(gpu_id) or {}
        sh = tco.get("self_hosted")
        if sh and carbon.get("kwh_per_hour"):
            sh["power_kwh"] = carbon["kwh_per_hour"]
        if spec.get("msrp_usd"):
            tco["gpu_price_usd"] = spec["msrp_usd"]
        if spec.get("fp16_tflops"):
            tco["perf_fp16_tflops"] = spec["fp16_tflops"]
        if spec.get("vram_gb"):
            tco["vram_gb"] = spec["vram_gb"]
        synced += 1

    data.pop("reservations", None)
    log_ok("TCO", f"{synced} profiles synced to live cloud rates")
    return data


def refresh_lead_times(data):
    """Make the three places that report lead times agree with each other.

    indicators.gpu_lead_times is the maintained per-GPU source. The flagship
    lead-time series and the per-vendor supply-chain figures were separate
    hand-written numbers, so the dashboard simultaneously claimed the flagship
    lead time was 36 weeks (series), 8 weeks (per-GPU) and 1 week (vendor).
    Both derived views are now computed from the per-GPU table.
    """
    indicators = data.get("indicators") or {}

    # Retired here as well as in the seed, so an existing data.json drops them.
    # No free source publishes datacenter GPU unit shipments or vendor unit
    # share, so both were hand-set and could not refresh with anything else:
    # shipments sat at 2026-Q1 and vendor share at 2026-01 while the page
    # header said the data was updated this morning.
    for retired in ("data_center_gpu_shipments_k", "amd_gpu_market_share_pct"):
        indicators.pop(retired, None)

    # Same reasoning, two more datasets nothing could keep true:
    #
    #   competitive        vendor share of AI accelerator revenue. Hand-set
    #                      analyst estimates summing to exactly 100%, plotted
    #                      against an axis labelled "T-4" to "T-0" -- points
    #                      with no dates attached. Nobody publishes this free.
    #   supply_risk_score  an invented 0-100 per vendor with no method behind
    #                      it, and not rendered anywhere.
    #
    # The rest of supplychain stays: export_controls is public record with
    # dates and citations, and the lead times are recomputed each run.
    data.pop("competitive", None)
    for vendor in (data.get("supplychain") or {}).get("vendors", {}).values():
        vendor.pop("supply_risk_score", None)
    for gone in ("competitive",):
        (data.get("_meta") or {}).get("sections", {}).pop(gone, None)

    gpu_lead = indicators.get("gpu_lead_times") or {}
    specs = data.get("specs") or {}
    if not gpu_lead or not specs:
        return data

    def has_weeks(gid):
        w = (gpu_lead.get(gid) or {}).get("weeks")
        return isinstance(w, (int, float)) and not isinstance(w, bool)

    def newest_flagship(vendor=None):
        # Only parts with a numeric lead time qualify. Announced parts (Rubin,
        # MI355X) sit in specs and the lead-time table with weeks: null, and
        # being newest they won the pick, so the flagship figure went blank.
        candidates = [
            gid for gid, spec in specs.items()
            if spec.get("tier") == "flagship"
            and has_weeks(gid)
            and (vendor is None or spec.get("vendor") == vendor)
        ]
        if not candidates:
            return None
        # Ties on release year go to the larger-memory part (B300 over B200).
        return max(candidates, key=lambda g: (specs[g].get("release_year") or 0,
                                              specs[g].get("vram_gb") or 0))

    flagship = newest_flagship()
    if flagship:
        src = gpu_lead[flagship]
        weeks = src["weeks"]
        month = datetime.now(timezone.utc).strftime("%Y-%m")
        series = indicators.setdefault("flagship_lead_time_weeks", {})
        series[month] = weeks
        # The series is {month: weeks} and the page plots every key, so the
        # provenance lives beside it, not in it. Carried from the per-GPU
        # entry so an editorial estimate is not presented as measured.
        indicators["flagship_lead_time"] = {
            "gpu": flagship,
            "weeks": weeks,
            "month": month,
            "status": src.get("status"),
            "basis": src.get("basis") or "unspecified",
            "as_of": src.get("as_of"),
            "source": src.get("source"),
        }
        log_ok("Lead Times", f"flagship = {flagship} @ {weeks} wk ({src.get('basis') or 'basis unspecified'})")
    else:
        indicators.pop("flagship_lead_time", None)

    for vendor_key, vendor in (data.get("supplychain", {}).get("vendors") or {}).items():
        gid = newest_flagship(vendor_key)
        if not gid:
            continue
        weeks = gpu_lead[gid]["weeks"]
        vendor["lead_time_weeks"] = weeks
        vendor["lead_time_gpu"] = gid
        vendor["lead_time_basis"] = gpu_lead[gid].get("basis")
        vendor["lead_time_as_of"] = gpu_lead[gid].get("as_of")
        trend = vendor.get("lead_time_trend")
        if isinstance(trend, list) and trend:
            trend[-1] = weeks

    return data


CAPEX_GUIDANCE_JSON = os.path.join(SCRIPT_DIR, "curated", "capex_guidance.json")

# "<year> ... capex/capital expenditures ... $X[-$Y] B/billion" in a guidance
# quote. The year must not be a quarter label ("Q3 2026"), the gap must name
# capex, and the first dollar figure after it is the one taken, so "prior
# $130-145B" or "Q2 FY27 ... over $50B" are never read as an annual figure.
_GUIDANCE_RE = _re.compile(
    r"(?<!Q\d )(?<![\w-])(?:calendar-)?(20\d\d)\b([^$]{0,140}?)"
    r"\$(\d+(?:\.\d+)?)\s*(?:B|billion)?"
    r"(?:\s*(?:-|–|to)\s*\$?(\d+(?:\.\d+)?))?\s*(?:B\b|billion)",
    _re.IGNORECASE)


def _parse_capex_guidance(text):
    """{year: (low_bn, high_bn)} for each calendar year a guidance quote prices."""
    out = {}
    for m in _GUIDANCE_RE.finditer(text or ""):
        if not _re.search(r"cap(?:ex|ital expenditure)", m.group(2), _re.IGNORECASE):
            continue
        lo = float(m.group(3))
        hi = float(m.group(4)) if m.group(4) else lo
        if hi < lo:
            continue
        out.setdefault(m.group(1), (lo, hi))  # first statement for a year wins
    return out


def refresh_market_indicators(data):
    """Derive indicators.ai_capex_bn; label indicators.gpu_market_size_bn honestly.

    Both used to be static seeds nobody wrote, while _meta claimed they were
    "derived from reported company revenue and guidance". ai_capex_bn is now
    the sum of the latest management capex guidance per company for each
    calendar year, read from the curated, cited guidance file. There is no
    measured source for GPU market size, so it is kept as what it is -- an
    editorial estimate, dated -- rather than dressed up as derived.
    """
    indicators = data.setdefault("indicators", {})

    capex = None
    try:
        with open(CAPEX_GUIDANCE_JSON) as f:
            guidance = json.load(f)
        by_year, used, excluded = {}, {}, {}
        for tk, entry in (guidance.get("guidance") or {}).items():
            years = _parse_capex_guidance(entry.get("text"))
            if not years:
                # e.g. Oracle guides by fiscal year (Jun-May); adding it to a
                # calendar-year sum would mix bases.
                excluded[tk] = "no calendar-year capex figure in the guidance quote"
                continue
            used[tk] = entry.get("as_of")
            for year, (lo, hi) in years.items():
                row = by_year.setdefault(year, {"companies": {}})
                row["companies"][tk] = {"low_bn": lo, "high_bn": hi, "as_of": entry.get("as_of")}
        for year, row in by_year.items():
            cs = row["companies"].values()
            row["low_bn"] = round(sum(c["low_bn"] for c in cs), 1)
            row["high_bn"] = round(sum(c["high_bn"] for c in cs), 1)
            # Range guidance counts at its midpoint.
            row["total_bn"] = round((row["low_bn"] + row["high_bn"]) / 2, 1)
        if by_year:
            capex = {
                "basis": "derived",
                "by_year": dict(sorted(by_year.items())),
                "companies": sorted(used),
                "excluded": excluded,
                # Newest and oldest guidance date in the sum: one stale quote
                # (a company not yet re-verified after its call) shows here.
                "as_of": max(d for d in used.values() if d) if any(used.values()) else None,
                "oldest_as_of": min(d for d in used.values() if d) if any(used.values()) else None,
                "verified_on": guidance.get("verified_on"),
                "source": "scripts/curated/capex_guidance.json",
                "method": ("Sum of each company's latest stated capex guidance for the "
                           "calendar year (range midpoint; low/high also summed). Only "
                           "companies whose quote names that year are included, so "
                           "years are not like-for-like across company sets. Company "
                           "definitions differ (e.g. Meta includes finance-lease "
                           "principal)."),
            }
    except Exception as exc:
        log_fail("AI Capex Guidance", str(exc))
    if capex:
        indicators["ai_capex_bn"] = capex
        log_ok("AI Capex Guidance", ", ".join(
            f"{y}: ${r['total_bn']:.0f}B ({len(r['companies'])} cos)" for y, r in capex["by_year"].items()))
    elif not (indicators.get("ai_capex_bn") or {}).get("by_year"):
        # Never derived: drop the unsourced seed rather than publish it.
        indicators.pop("ai_capex_bn", None)

    size = indicators.get("gpu_market_size_bn")
    if isinstance(size, dict) and size:
        values = size.get("values") if "values" in size else size
        indicators["gpu_market_size_bn"] = {
            "values": values,
            "basis": "editorial_estimate",
            # Last set by hand in e3bb264 ("rebased on reported revenue over
            # share"); nothing in the pipeline refreshes it.
            "as_of": size.get("as_of") or "2026-07-28",
            "note": ("Editorial estimate, not measured or derived each run: vendor "
                     "data-center revenue grossed up by estimated share, set by "
                     "hand. *_est years are projections."),
        }

    ms = indicators.get("gpu_market_size_bn") or {}
    cap = indicators.get("ai_capex_bn") or {}
    detail = "NVDA/AMD prices, 52-week range and YTD (vs the prior year-end close) are live from Yahoo Finance. "
    if cap.get("by_year"):
        detail += (f"AI capex (ai_capex_bn) is derived each run as the sum of the latest "
                   f"management capex guidance for {', '.join(cap['companies'])} "
                   f"(guidance as of {cap.get('as_of')}; curated with citations). ")
    if ms:
        detail += (f"GPU market size (gpu_market_size_bn) is an editorial estimate, "
                   f"last set {ms.get('as_of')}, not refreshed by the pipeline. ")
    detail += "Lead times are curated."
    data.setdefault("_meta", {}).setdefault("sections", {})["indicators"] = {
        "basis": "mixed", "detail": detail,
    }
    return data


def refresh_summary(data):
    """Rebuild the summary block from the live data it is supposed to summarize.

    Everything here used to be a hand-written snapshot that was never
    recalculated, so the Overview tab reported a March timestamp, GPU/provider
    counts that no longer matched the dataset, and stock prices months out of
    date.
    """
    summary = data.setdefault("summary", {})
    specs = data.get("specs") or {}
    providers = data.get("providers") or {}
    matrix = data.get("matrix") or []
    indicators = data.get("indicators") or {}

    summary["timestamp"] = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    # "Tracked" = has at least one usable price this run, i.e. a matrix row.
    # len(specs) counted spec-only GPUs (MI250X with no live listing, and
    # announced parts like Rubin / MI355X / GB300 whose specs land before any
    # provider lists them), so the headline said 18 while the matrix had 17.
    # The spec count is published separately under its own name.
    summary["total_gpus_tracked"] = len({r.get("gpu_id") for r in matrix if r.get("gpu_id")})
    summary["total_gpus_specified"] = len(specs)
    summary["total_providers_tracked"] = len(providers)

    if matrix:
        summary["comparison_matrix"] = matrix

        best_flops = max(
            (r for r in matrix if r.get("flops_per_dollar")),
            key=lambda r: r["flops_per_dollar"],
            default=None,
        )
        if best_flops:
            summary["best_flops_per_dollar"] = {
                "gpu": best_flops.get("name"),
                "value": round(best_flops["flops_per_dollar"], 1),
                # The value metric is on the median price, so quote that -- not
                # the single cheapest listing, which is how one mislabelled
                # marketplace offer became the headline.
                "at_price": best_flops.get("median_price"),
                "price_basis": f"median of {best_flops.get('num_providers')} providers",
                "provider": None,
            }

        best_vram = max(
            (r for r in matrix if r.get("vram_per_dollar")),
            key=lambda r: r["vram_per_dollar"],
            default=None,
        )
        if best_vram:
            summary["best_vram_per_dollar"] = {
                "gpu": best_vram.get("name"),
                "value": round(best_vram["vram_per_dollar"], 1),
                # The value metric is on the median price, so quote that -- not
                # the single cheapest listing, which is how one mislabelled
                # marketplace offer became the headline.
                "at_price": best_vram.get("median_price"),
                "price_basis": f"median of {best_vram.get('num_providers')} providers",
                "provider": None,
            }

        # 30-day change on the fixed-basket volatility series. monthly_change_pct
        # compares a part-month with a full month over whichever providers were
        # listed in each, so a provider joining could read as a "price drop".
        vol = data.get("volatility") or {}
        names = {r["gpu_id"]: r.get("name") for r in matrix}
        # A GPU without enough clean history has no volatility entry at all
        # (T4), so nothing here may assume one exists.
        moves = [(g, v["change_30d_pct"]) for g, v in vol.items()
                 if isinstance(v, dict) and v.get("change_30d_pct") is not None and g in names]
        moves = [m for m in moves if m[1] < 0]
        if moves:
            g, chg = min(moves, key=lambda m: m[1])
            summary["biggest_price_drop"] = {
                "gpu": names[g], "change_pct": round(chg, 1), "basis": "30-day change, fixed provider basket",
            }
        else:
            summary.pop("biggest_price_drop", None)

        competitive = max(
            (r for r in matrix if r.get("num_providers")),
            key=lambda r: (r["num_providers"], r.get("price_spread_pct") or 0),
            default=None,
        )
        if competitive:
            summary["most_competitive_market"] = {
                "gpu": competitive.get("name"),
                "num_providers": competitive["num_providers"],
                "price_spread_pct": round(competitive.get("price_spread_pct") or 0, 1),
            }

    # Keep the summary's copy of the market indicators in step with the live
    # ones rather than letting it sit at whatever it was seeded with.
    # Rebuilt, not merged: merging kept series the pipeline had retired
    # (shipment counts, AMD share) alive in the summary indefinitely.
    summary["market_indicators"] = {k: v for k, v in indicators.items() if isinstance(v, dict)}

    if data.get("sentiment"):
        summary["market_sentiment"] = data["sentiment"]

    log_ok("Summary", f"{summary['total_gpus_tracked']} GPUs / {summary['total_providers_tracked']} providers")
    return data


# ===================================================================
# 1c. REAL REGIONAL PRICING, VOLATILITY, MODEL FIT, CHANGE FEED
# ===================================================================

# Azure publishes the same VM SKU in every region through one API, which makes
# it the only provider here that can give a like-for-like regional comparison
# cheaply. The old Regional tab applied invented multipliers (eu = us x 1.10)
# to invented base prices; this measures the real spread instead.
AZURE_REGIONS = [
    ("eastus", "US East", "North America"),
    ("westus2", "US West", "North America"),
    ("northeurope", "Ireland", "Europe"),
    ("westeurope", "Netherlands", "Europe"),
    ("uksouth", "UK South", "Europe"),
    ("uaenorth", "UAE North", "Middle East"),
    ("japaneast", "Japan East", "Asia Pacific"),
    ("southeastasia", "Singapore", "Asia Pacific"),
    ("australiaeast", "Australia East", "Asia Pacific"),
]

# (exact armSkuName, internal GPU id, GPUs per VM)
_AZURE_REGION_SKUS = (
    ("Standard_ND96isr_H100_v5", "H100-SXM", 8),
    ("Standard_ND96amsr_A100_v4", "A100-80GB", 8),
    ("Standard_ND128isr_NDR_GB200_v6", "GB200", 4),
)


def fetch_regional_pricing():
    """Same SKU priced across regions, straight from the Azure Retail API."""
    log_info("Fetching regional pricing (Azure, %d regions)..." % len(AZURE_REGIONS))
    base = "https://prices.azure.com/api/retail/prices"
    regions = {}

    for arm, label, continent in AZURE_REGIONS:
        prices = {}
        for arm_sku, gpu_id, per_vm in _AZURE_REGION_SKUS:
            # Exact VM size, Linux pay-as-you-go only. The prefix match this
            # replaced pooled Windows rows and neighbouring sizes into one
            # median -- the same fault that put Azure H100 at $11.61.
            filt = (
                f"armSkuName eq '{arm_sku}' and armRegionName eq '{arm}' "
                f"and priceType eq 'Consumption'"
            )
            try:
                status, body = http_get(
                    base, params={"$filter": filt, "currencyCode": "USD"}, timeout=25
                )
                if status != 200:
                    continue
                found = []
                for it in json.loads(body).get("Items", []):
                    meter = (it.get("meterName") or "").lower()
                    product = (it.get("productName") or "").lower()
                    if "spot" in meter or "low priority" in meter:
                        continue
                    if "windows" in product or "dedicated host" in product:
                        continue
                    up = it.get("retailPrice") or it.get("unitPrice")
                    if up and up > 0:
                        found.append(float(up) / per_vm)
                if found:
                    prices[gpu_id] = round(min(found), 3)
            except Exception:
                continue
        if prices:
            regions[label] = {
                "arm_region": arm,
                "continent": continent,
                "gpu_pricing": prices,
            }

    if not regions:
        raise RuntimeError("no regional pricing returned")

    # Premium vs the cheapest region, per GPU and overall.
    for gpu_id in {g for r in regions.values() for g in r["gpu_pricing"]}:
        quotes = [(r["gpu_pricing"][gpu_id], name) for name, r in regions.items()
                  if gpu_id in r["gpu_pricing"]]
        cheapest = min(quotes)[0]
        for name, r in regions.items():
            if gpu_id in r["gpu_pricing"]:
                r.setdefault("premium_pct", {})[gpu_id] = round(
                    (r["gpu_pricing"][gpu_id] / cheapest - 1) * 100, 1
                )

    for r in regions.values():
        prem = list((r.get("premium_pct") or {}).values())
        r["avg_premium_pct"] = round(sum(prem) / len(prem), 1) if prem else 0.0

    log_ok("Regional Pricing", f"{len(regions)} regions, {len(_AZURE_REGION_SKUS)} SKUs")
    return regions


def build_regional(data):
    """Replace the modelled regional block with measured cross-region pricing."""
    try:
        regions = fetch_regional_pricing()
    except Exception as exc:
        log_fail("Regional Pricing", str(exc))
        return data

    existing = data.get("regional") or {}
    out = {}
    for name, r in regions.items():
        # Carry across the two curated fields worth keeping: the published
        # industrial electricity rate (feeds TCO) and the hub list.
        prior = next((v for k, v in existing.items() if k.startswith(r["continent"][:6])), {})
        out[name] = {
            **r,
            "energy_cost_kwh": prior.get("energy_cost_kwh"),
            "key_hubs": prior.get("key_hubs", []),
            "source": "azure_retail_api",
            "last_verified": datetime.now(timezone.utc).isoformat(),
        }
    data["regional"] = out
    data.pop("regional_summary", None)
    return data


# Which pipeline step feeds which section. A section whose step failed this run
# is serving carried-forward data, and the point of stamping is that the Data
# tab can say so instead of the staleness being invisible.
_SECTION_SOURCES = {
    "providers": ["AWS", "GCP", "Azure", "Lambda", "CoreWeave", "Together", "RunPod", "Vast.ai",
                  *EXTRA_PROVIDERS],
    "matrix": ["Matrix"],
    "spot": ["Spot"],
    "historical": ["Historical"],
    "tco": ["TCO"],
    "inference": ["OpenRouter Rankings", "OpenRouter Endpoints", "Inference Market"],
    "modelfit": ["Model Fit"],
    "prediction_markets": ["Kalshi", "Polymarket"],
    "price_history": ["Price History"],
    "regional": ["Regional Pricing"],
    "volatility": ["Volatility"],
    "sentiment": ["Reddit Sentiment", "HuggingFace", "GitHub Compat", "Sentiment Merge"],
    "news": ["Google News RSS"],
    "stocks": ["Stock/NVDA", "Stock/AMD"],
    "indicators": ["Stock/NVDA", "Stock/AMD", "AI Capex Guidance"],
    "sustainability": ["Sustainability"],
    "summary": ["Summary"],
    "term_structure": ["Term Structure"],
    "reserved_market": ["Reserved Market"],
    "changelog": ["Changelog"],
    # Market-intelligence sections. Each module names the sources it logs.
    "availability": _availability.SOURCES,
    "secondary_market": _secondary_market.SOURCES,
    "benchmarks": _benchmarks.SOURCES,
    "events": _events.SOURCES,
    "china_export": _china_export.SOURCES,
    "supply_signals": _supply_signals.SOURCES,
    "capex": _capex.SOURCES,
    "power": _power.SOURCES,
    "equities": _equities.SOURCES,
    "reserved_dynamics": _reserved_dynamics.SOURCES,
    "signals": _signals.SOURCES,
    "alerts": _signals.SOURCES,
    "anomalies": _signals.SOURCES,
}


def _content_as_of(section):
    """Oldest `as_of` date on the quotes a section is currently showing.

    The section's own top-level `as_of` is the run time, which says nothing
    about how old its content is: secondary_market refreshed today while every
    used-GPU quote it showed (and the rent-vs-buy built on them) dated from
    April 2026 or earlier. Walk the section for nested `as_of` stamps, skipping
    time series (history / points / series points), which are old by design.
    Returns "YYYY-MM-DD" or None.
    """
    found = []

    def walk(node, depth):
        if isinstance(node, dict):
            for k, v in node.items():
                if k in ("history", "points", "_aws_regional_raw", "_azure_regional_raw"):
                    continue
                if k == "as_of" and depth > 0 and isinstance(v, str) and _re.match(r"\d{4}-\d{2}-\d{2}", v):
                    found.append(v[:10])
                elif isinstance(v, (dict, list)):
                    walk(v, depth + 1)
        elif isinstance(node, list):
            for v in node:
                walk(v, depth + 1)

    walk(section, 0)
    return min(found) if found else None


def stamp_freshness(data, results):
    """Record, per section, when it last actually refreshed.

    Sections used to carry no refresh stamp at all, so a dataset frozen since
    March looked identical to one fetched minutes ago. Every section now says
    when it last came back from its source and whether that was this run.

    _meta.freshness.<section> fields (stable; the UI reads them):
      auto            bool  section is refreshed by this pipeline
      refreshed       date  last run in which at least one source succeeded
      sources_ok      int   sources that succeeded this run
      sources_total   int   sources the section depends on
      failed_sources  list  names of the sources that did not succeed this
                            run (absent when all succeeded)
      partial_runs    int   consecutive runs with 0 < sources_ok < total
                            (absent when the last run was complete)
      stale_runs      int   consecutive runs with sources_ok == 0 (absent
                            once any source succeeds)
      content_as_of   date  oldest as_of on the quotes the section shows,
                            when it carries per-quote dates (see
                            _content_as_of); absent otherwise
    Partial failures used to leave no trace beyond the two counts: a section
    with 1/3 sources live looked fresh.
    """
    now = datetime.now(timezone.utc)
    today = now.strftime("%Y-%m-%d")
    succeeded = set(results.get("success") or [])

    # No recorded successes means this was not a real pipeline run (a partial
    # or standalone invocation), not that every source failed. Marking all 17
    # sections stale on that basis would be a lie in the opposite direction.
    if not succeeded:
        log_info("Freshness: no source results recorded, leaving stamps unchanged")
        return data

    meta = data.setdefault("_meta", {}).setdefault("sections", {})
    freshness = data.setdefault("_meta", {}).setdefault("freshness", {})

    for section in list(meta) + list(_SECTION_SOURCES):
        key = section.split(".")[0]
        if key not in data:
            continue
        entry = freshness.setdefault(key, {})
        sources = _SECTION_SOURCES.get(key)
        if sources is None:
            # Curated reference data (specs, competitive, supplychain,
            # sustainability). No fetcher owns it, so it keeps whatever
            # last_reviewed it already had rather than claiming a refresh.
            entry.setdefault("refreshed", None)
            entry["auto"] = False
            continue
        entry["auto"] = True
        got = [s for s in sources if s in succeeded]
        missing = [s for s in sources if s not in succeeded]
        entry["sources_ok"] = len(got)
        entry["sources_total"] = len(sources)
        if missing:
            entry["failed_sources"] = missing
        else:
            entry.pop("failed_sources", None)
        if got:
            entry["refreshed"] = today
            entry.pop("stale_runs", None)
            if missing:
                entry["partial_runs"] = entry.get("partial_runs", 0) + 1
            else:
                entry.pop("partial_runs", None)
        else:
            entry["stale_runs"] = entry.get("stale_runs", 0) + 1
            entry.pop("partial_runs", None)
        content = _content_as_of(data.get(key))
        if content:
            entry["content_as_of"] = content
        else:
            entry.pop("content_as_of", None)

    data["_meta"]["last_run"] = now.isoformat()
    fresh_n = sum(1 for v in freshness.values() if v.get("refreshed") == today)
    auto_n = sum(1 for v in freshness.values() if v.get("auto"))
    log_ok("Freshness", f"{fresh_n}/{auto_n} auto sections refreshed today")
    return data


def build_changelog(data, previous):
    """Record what moved since the last run so the console has a change feed."""
    if not previous:
        return data

    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    prev_run = (previous.get("last_updated") or "")[:10]
    events = []

    # Listings in an open scraper fault, or whose fault closed since the last
    # run, are not diffed: Together's restoration 1.99 -> 3.99 is our reader
    # being fixed, and reporting it as +100% would be the same mistake twice.
    fault_open, fault_closing = scraper_fault_state(data, since=prev_run or None)
    fault_skip = fault_open | fault_closing

    old_p, new_p = previous.get("providers") or {}, data.get("providers") or {}
    for prov, pdata in new_p.items():
        old_gpus = (old_p.get(prov) or {}).get("gpus") or {}
        new_gpus = pdata.get("gpus") or {}
        for gpu_id, info in new_gpus.items():
            if (prov, gpu_id) in fault_skip:
                continue
            new_price = info.get("price_per_gpu_hr")
            old_price = (old_gpus.get(gpu_id) or {}).get("price_per_gpu_hr")
            if old_price and new_price:
                delta = (new_price / old_price - 1) * 100
                if abs(delta) >= 3:
                    ev = {
                        "date": stamp, "type": "price", "provider": prov, "gpu": gpu_id,
                        "from": old_price, "to": new_price, "change_pct": round(delta, 1),
                    }
                    # A doubling or halving run-on-run in list pricing is almost
                    # always a scraper artefact (wrong column, wrong table), not
                    # the market. Flag rather than silently publish it as a price
                    # signal. Measured as |log ratio| >= log 2 so drops count the
                    # same as rises: a ">100%" test could never fire on a fall,
                    # and a -62.5% Together misparse went through unflagged.
                    # A move on a day we changed how this provider is read is
                    # our change, not the market's. Say so on the event.
                    change = next((c for c in METHODOLOGY_CHANGES
                                   if prev_run < c["date"] <= stamp and prov in c["providers"]
                                   and (not c.get("gpus") or gpu_id in c["gpus"])), None)
                    if change:
                        ev["methodology_change"] = True
                        ev["note"] = "Measurement change, not a market move: " + change["reason"]
                    elif abs(math.log(new_price / old_price)) >= math.log(2):
                        ev["needs_review"] = True
                    events.append(ev)
            elif not old_price:
                events.append({"date": stamp, "type": "listed", "provider": prov,
                               "gpu": gpu_id, "to": new_price})
        for gpu_id in old_gpus:
            if gpu_id not in new_gpus and (prov, gpu_id) not in fault_skip:
                events.append({"date": stamp, "type": "delisted", "provider": prov,
                               "gpu": gpu_id, "from": old_gpus[gpu_id].get("price_per_gpu_hr")})

    # Market moves first; re-measurements after them.
    events.sort(key=lambda e: (bool(e.get("methodology_change")), -abs(e.get("change_pct") or 0)))
    log = [e for e in (data.get("changelog") or []) if e.get("date") != stamp]
    data["changelog"] = (events + log)[:200]
    log_ok("Changelog", f"{len(events)} changes recorded for {stamp}")
    return data


# ===================================================================
# 2. STOCK PRICE FETCHERS
# ===================================================================

def fetch_stock_price(ticker):
    """Fetch stock data from Yahoo Finance v8 chart API."""
    log_info(f"Fetching stock price for {ticker}...")
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{ticker}"
    params = {"range": "1y", "interval": "1d"}
    headers = {
        "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7)"
    }
    status, body = http_get(url, headers=headers, params=params, timeout=20)
    if status != 200:
        raise RuntimeError(f"Yahoo Finance returned HTTP {status} for {ticker}")

    data = json.loads(body)
    chart = data.get("chart", {})
    result = chart.get("result", [])
    if not result:
        raise RuntimeError(f"No chart data for {ticker}")

    r = result[0]
    meta = r.get("meta", {})
    current_price = meta.get("regularMarketPrice")

    # Extract 52-week range from indicators
    indicators = r.get("indicators", {})
    quotes = indicators.get("quote", [{}])[0]
    highs = [h for h in (quotes.get("high") or []) if h is not None]
    lows = [l for l in (quotes.get("low") or []) if l is not None]

    week52_high = meta.get("fiftyTwoWeekHigh") or (max(highs) if highs else None)
    week52_low = meta.get("fiftyTwoWeekLow") or (min(lows) if lows else None)

    # Calculate YTD change (approximate from first trading day data)
    timestamps = r.get("timestamp", [])
    closes = quotes.get("close") or []

    # Prior trading day's close. NOTE: meta.chartPreviousClose is the close
    # immediately *before the requested range* (i.e. ~1 year ago here), not the
    # prior session -- using it made previous_close wildly wrong. meta.previousClose
    # is absent on range=1y responses, so derive it from the daily close series.
    prior_closes = [c for c in closes if c is not None]
    prev_close = prior_closes[-2] if len(prior_closes) >= 2 else meta.get("previousClose")

    # YTD base: the last close of the previous year (the standard convention,
    # and the one equities.py uses). The first close of this year was used
    # before, so the two YTD figures on the page disagreed. Falls back to the
    # first close of this year only if the series has no prior-year bar.
    # Yahoo stamps daily bars at the session open (14:30 UTC), so the UTC date
    # is the trading date.
    # Dividend-adjusted closes when present, again as equities.py does, so the
    # two pages' YTD figures match to the basis point.
    adj = (indicators.get("adjclose") or [{}])[0].get("adjclose") or []
    base_series = adj if len(adj) == len(timestamps) else closes
    current_year = datetime.now(timezone.utc).year
    ytd_start_price = None
    first_this_year = None
    for i, ts in enumerate(timestamps):
        if i >= len(base_series) or base_series[i] is None:
            continue
        year = datetime.fromtimestamp(ts, timezone.utc).year
        if year < current_year:
            ytd_start_price = base_series[i]
        elif first_this_year is None:
            first_this_year = base_series[i]
    if ytd_start_price is None:
        ytd_start_price = first_this_year

    ytd_change = None
    if ytd_start_price and current_price:
        ytd_change = round(((current_price - ytd_start_price) / ytd_start_price) * 100, 2)

    stock_data = {
        "ticker": ticker,
        "current_price": round(current_price, 2) if current_price else None,
        "previous_close": round(prev_close, 2) if prev_close else None,
        "52_week_high": round(week52_high, 2) if week52_high else None,
        "52_week_low": round(week52_low, 2) if week52_low else None,
        "ytd_change_pct": ytd_change,
        "last_updated": datetime.now(timezone.utc).isoformat(),
    }
    log_ok(f"Stock/{ticker}", f"${current_price:.2f}" if current_price else "price unavailable")
    return stock_data


def merge_stocks_into_data(data, stocks):
    """Merge stock data into the indicators section, matching existing structure.

    The stock_data dict uses keys '52_week_high', '52_week_low', 'ytd_change_pct';
    we populate all dashboard-consumed fields (current, ytd_change, ytd_pct, 52w_*).
    """
    if not stocks:
        return data
    data["stocks"] = {s["ticker"]: s for s in stocks}
    indicators = data.get("indicators", {})

    def _apply(entry, s):
        if s.get("current_price") is not None:
            entry["current"] = s["current_price"]
        if s.get("ytd_change_pct") is not None:
            entry["ytd_change"] = s["ytd_change_pct"]
            entry["ytd_pct"] = s["ytd_change_pct"]
        hi, lo = s.get("52_week_high"), s.get("52_week_low")
        if hi is not None:
            entry["52w_high"] = hi
        if lo is not None:
            entry["52w_low"] = lo
        if hi is not None and lo is not None:
            entry["52w_range"] = f"${lo:.2f}-${hi:.2f}"
        entry["last_updated"] = s.get("last_updated")
        # 1m_change/3m_change were hand-seeded in an early commit and never
        # refreshed: on 2026-12-10 they read NVDA +4.2%/+12.8% against a live
        # -25.6%/-42.5%. Nothing computes or displays them, so drop them.
        entry.pop("1m_change", None)
        entry.pop("3m_change", None)

    for s in stocks:
        tk = s["ticker"]
        if tk == "NVDA":
            entry = indicators.setdefault("nvidia_stock", {"ticker": "NVDA"})
            _apply(entry, s)
            indicators["nvda_price"] = s.get("current_price")
            indicators["nvda_ytd_change"] = s.get("ytd_change_pct")
        elif tk == "AMD":
            entry = indicators.setdefault("amd_stock", {"ticker": "AMD"})
            _apply(entry, s)
            indicators["amd_price"] = s.get("current_price")
            indicators["amd_ytd_change"] = s.get("ytd_change_pct")

    data["indicators"] = indicators
    return data


# ===================================================================
# 3. NEWS FETCHER (Google News RSS)
# ===================================================================

def fetch_news_rss():
    """Fetch GPU/AI news headlines from Google News RSS."""
    log_info("Fetching news from Google News RSS...")
    # "when:30d" asks Google News for recent items only; the default ranking is
    # by relevance and surfaced months-old stories.
    query = "nvidia gpu ai datacenter when:30d"
    url = "https://news.google.com/rss/search"
    params = {"q": query, "hl": "en-US", "gl": "US", "ceid": "US:en"}
    full_url = url + "?" + urllib.parse.urlencode(params)
    headers = {
        "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7)"
    }
    status, body = http_get(full_url, headers=headers, timeout=20)
    if status != 200:
        raise RuntimeError(f"Google News RSS returned HTTP {status}")

    # Try feedparser first, fall back to stdlib XML
    articles = []
    try:
        import feedparser
        feed = feedparser.parse(body)
        for entry in feed.entries[:20]:
            pub_date = None
            if hasattr(entry, "published_parsed") and entry.published_parsed:
                pub_date = time.strftime("%Y-%m-%d", entry.published_parsed)
            source = ""
            if hasattr(entry, "source") and hasattr(entry.source, "title"):
                source = entry.source.title
            articles.append({
                "headline": entry.get("title", ""),
                "source": source or _extract_source_from_title(entry.get("title", "")),
                "url": entry.get("link", ""),
                "date": pub_date or datetime.now().strftime("%Y-%m-%d"),
                "category": "news",
                "sentiment": "neutral",
                "impact": "medium",
            })
    except ImportError:
        # Fallback: stdlib XML parsing
        root = ElementTree.fromstring(body)
        for item in root.findall(".//item")[:20]:
            title_el = item.find("title")
            link_el = item.find("link")
            pub_el = item.find("pubDate")
            source_el = item.find("source")
            headline = title_el.text if title_el is not None else ""
            articles.append({
                "headline": headline,
                "source": (source_el.text if source_el is not None
                           else _extract_source_from_title(headline)),
                "url": link_el.text if link_el is not None else "",
                "date": _parse_rss_date(pub_el.text) if pub_el is not None else datetime.now().strftime("%Y-%m-%d"),
                "category": "news",
                "sentiment": _guess_sentiment(headline),
                "impact": "medium",
            })

    log_ok("Google News RSS", f"{len(articles)} articles")
    return articles


def _extract_source_from_title(title):
    """Google News often appends ' - Source Name' to titles."""
    if " - " in title:
        return title.rsplit(" - ", 1)[-1].strip()
    return "Unknown"


def _parse_rss_date(date_str):
    """Parse RSS date string to YYYY-MM-DD."""
    if not date_str:
        return datetime.now().strftime("%Y-%m-%d")
    try:
        # RFC 822 format: "Mon, 10 Mar 2026 12:00:00 GMT"
        from email.utils import parsedate_to_datetime
        dt = parsedate_to_datetime(date_str)
        return dt.strftime("%Y-%m-%d")
    except Exception:
        return datetime.now().strftime("%Y-%m-%d")


def _guess_sentiment(headline):
    """Simple keyword-based sentiment guess."""
    hl = headline.lower()
    bullish = ["surge", "soar", "record", "beat", "boost", "growth", "rally", "strong", "gain"]
    bearish = ["crash", "drop", "fall", "decline", "loss", "weak", "risk", "warning", "shortage"]
    if any(w in hl for w in bullish):
        return "bullish"
    if any(w in hl for w in bearish):
        return "bearish"
    return "neutral"


def merge_news_into_data(data, articles):
    """Replace news with fresh articles from the last NEWS_MAX_AGE_DAYS, newest first.

    Google News RSS returns "relevant" results, not recent ones: the feed that
    filled the panel on 2026-11-08 had ten of its twenty items older than two
    months (one from February) under a "latest news" heading.
    """
    if not articles:
        return data
    cutoff = (datetime.now(timezone.utc) - timedelta(days=NEWS_MAX_AGE_DAYS)).strftime("%Y-%m-%d")
    recent = [a for a in articles if (a.get("date") or "") >= cutoff]
    recent.sort(key=lambda a: a.get("date") or "", reverse=True)
    if recent:
        data["news"] = recent
    else:
        log_info(f"News: no articles newer than {cutoff}; keeping previous list")
    return data


NEWS_MAX_AGE_DAYS = 45
PM_STALE_HOURS = 36


# ===================================================================
# 3b. LIVE SENTIMENT — Reddit + HuggingFace
# ===================================================================

# GPU search terms for Reddit/HF queries
_GPU_SEARCH_TERMS = {
    "H100-SXM": ["H100", "H100 SXM"],
    "B300": ["B300", "Blackwell Ultra"],
    "B200": ["B200", "Blackwell B200"],
    "H200": ["H200"],
    "A100-80GB": ["A100", "A100 80GB"],
    "MI300X": ["MI300X", "MI300"],
    "L40S": ["L40S", "L40"],
    "RTX-4090": ["RTX 4090", "4090"],
}

_REDDIT_SUBREDDITS = ["MachineLearning", "LocalLLaMA", "deeplearning", "nvidia", "mlops"]


def _get_reddit_token():
    """Get an OAuth access token via client_credentials. Returns None if no creds.

    Reads REDDIT_CLIENT_ID and REDDIT_CLIENT_SECRET from environment (or .env)
    or from config.py. Register an app at https://www.reddit.com/prefs/apps
    (type: "script") to get these.
    """
    client_id = os.environ.get("REDDIT_CLIENT_ID")
    client_secret = os.environ.get("REDDIT_CLIENT_SECRET")
    if not (client_id and client_secret):
        try:
            cfg_globals = {}
            with open(CONFIG_PY) as f:
                exec(f.read(), cfg_globals)
            client_id = client_id or cfg_globals.get("REDDIT_CLIENT_ID")
            client_secret = client_secret or cfg_globals.get("REDDIT_CLIENT_SECRET")
        except Exception:
            pass
    if not (client_id and client_secret):
        return None

    if not _HAS_REQUESTS:
        return None  # urllib basic-auth path not implemented; requests required for OAuth
    try:
        resp = _req.post(
            "https://www.reddit.com/api/v1/access_token",
            auth=(client_id, client_secret),
            data={"grant_type": "client_credentials"},
            headers={"User-Agent": "GPUDashboard/1.0 (market research)"},
            timeout=15,
        )
        if resp.status_code != 200:
            log_info(f"Reddit OAuth returned HTTP {resp.status_code}: {resp.text[:120]}")
            return None
        return resp.json().get("access_token")
    except Exception as exc:
        log_info(f"Reddit OAuth error: {exc}")
        return None


def fetch_reddit_sentiment():
    """Fetch GPU mention counts and sentiment from Reddit OAuth API.

    Reddit blocks unauthenticated traffic site-wide as of 2024+, so OAuth is
    required. Without credentials, this returns {} (no data) and the merge
    step preserves existing values.
    """
    log_info("Fetching Reddit sentiment...")
    token = _get_reddit_token()
    if not token:
        # A failure, not an info line: without it the sentiment merge quietly
        # republished the last Reddit figures run after run, and every
        # composite score sat unchanged for 8 days looking current.
        log_fail("Reddit Sentiment", "no OAuth token (set REDDIT_CLIENT_ID + REDDIT_CLIENT_SECRET); "
                 "Reddit inputs kept from last fetch and flagged stale")
        return {}

    results = {}
    headers = {
        "Authorization": f"Bearer {token}",
        "User-Agent": "GPUDashboard/1.0 (market research)",
    }
    base = "https://oauth.reddit.com"

    for gpu_id, terms in _GPU_SEARCH_TERMS.items():
        total_mentions = 0
        total_score = 0
        total_upvote_ratio = 0.0
        post_count = 0
        hot_topics = []

        for term in terms:
            for sub in _REDDIT_SUBREDDITS:
                try:
                    url = f"{base}/r/{sub}/search"
                    params = {
                        "q": term,
                        "restrict_sr": "on",
                        "sort": "new",
                        "t": "month",
                        "limit": "25",
                    }
                    status, body = http_get(url, headers=headers, params=params, timeout=15)
                    if status != 200:
                        continue
                    data = json.loads(body)
                    posts = data.get("data", {}).get("children", [])
                    for post in posts:
                        pd = post.get("data", {})
                        total_mentions += 1
                        total_score += pd.get("score", 0)
                        total_upvote_ratio += pd.get("upvote_ratio", 0.5)
                        post_count += 1
                        # Capture top posts as hot topics
                        if pd.get("score", 0) > 10 and len(hot_topics) < 5:
                            hot_topics.append({
                                "title": pd.get("title", "")[:100],
                                "score": pd.get("score", 0),
                                "subreddit": sub,
                            })
                    time.sleep(1.1)  # OAuth limit: 60 req/min = 1 req per 1.1s
                except Exception:
                    continue

        avg_upvote = total_upvote_ratio / post_count if post_count > 0 else 0.5
        # Sort hot topics by score
        hot_topics.sort(key=lambda x: x["score"], reverse=True)

        results[gpu_id] = {
            "mentions_30d": total_mentions,
            "total_score": total_score,
            "avg_upvote_ratio": round(avg_upvote, 3),
            "reddit_sentiment": round(avg_upvote, 2),  # upvote ratio as sentiment proxy
            "hot_topics": hot_topics[:3],
        }

    log_ok("Reddit Sentiment", f"{len(results)} GPUs, {sum(r['mentions_30d'] for r in results.values())} total mentions")
    return results


HF_PAGE_LIMIT = 1000   # the models API's largest page
HF_MAX_PAGES = 30      # 30k models per search term before we call it a floor


def fetch_huggingface_models():
    """Count HuggingFace models matching each GPU's search term.

    The API returns no total, and this used to fetch a single page of 200 and
    report its length -- so every popular GPU read exactly 200 for good. Page
    through with the `Link: rel="next"` cursor instead and count every row.
    A GPU whose query fails is left out (the merge keeps its last count and
    flags it stale) rather than reported as 0.
    """
    log_info("Fetching HuggingFace model counts...")
    results = {}
    hf_gpu_tags = {
        "H100-SXM": "h100",
        "B300": "b300",
        "B200": "b200",
        "H200": "h200",
        "A100-80GB": "a100",
        "MI300X": "mi300",
        "L40S": "l40s",
        "RTX-4090": "4090",
    }
    headers = {"User-Agent": "GPUDashboard/1.0"}
    failed = []
    for gpu_id, tag in hf_gpu_tags.items():
        url = ("https://huggingface.co/api/models?"
               + urllib.parse.urlencode({"search": tag, "limit": HF_PAGE_LIMIT}))
        count, pages = 0, 0
        try:
            while url and pages < HF_MAX_PAGES:
                req = urllib.request.Request(url, headers=headers)
                with urllib.request.urlopen(req, timeout=30) as resp:
                    rows = json.loads(resp.read().decode("utf-8", "replace"))
                    link = resp.headers.get("Link") or ""
                if not isinstance(rows, list):
                    raise RuntimeError("unexpected response shape")
                count += len(rows)
                pages += 1
                nxt = _re.search(r'<([^>]+)>;\s*rel="next"', link)
                url = nxt.group(1) if nxt else None
                time.sleep(0.3)
        except Exception as exc:
            failed.append(f"{gpu_id} ({exc})")
            continue
        results[gpu_id] = {
            "model_count": count,
            # True only if we stopped at HF_MAX_PAGES with more to read.
            "estimated": url is not None,
        }

    if not results:
        raise RuntimeError("HuggingFace: every model-count query failed: " + "; ".join(failed[:3]))
    if failed:
        log_info(f"HuggingFace: no count for {', '.join(failed)}")
    log_ok("HuggingFace", f"{len(results)}/{len(hf_gpu_tags)} GPUs counted")
    return results


def fetch_github_compat():
    """Fetch GitHub repository/issue counts mentioning each GPU."""
    log_info("Fetching GitHub compatibility scores...")
    results = {}
    headers = {
        "User-Agent": "GPUDashboard/1.0",
        "Accept": "application/vnd.github.v3+json",
    }
    # The workflow's GITHUB_TOKEN lifts search from 10 to 30 requests/min.
    if os.environ.get("GITHUB_TOKEN"):
        headers["Authorization"] = f"Bearer {os.environ['GITHUB_TOKEN']}"

    failed = []
    for gpu_id, terms in _GPU_SEARCH_TERMS.items():
        total_repos = None
        for term in terms[:1]:  # Use first term only to stay within rate limits
            try:
                url = "https://api.github.com/search/repositories"
                params = {
                    "q": f"{term} GPU language:python",
                    "sort": "updated",
                    "per_page": "1",
                }
                status, body = http_get(url, headers=headers, params=params, timeout=15)
                if status == 200:
                    data = json.loads(body)
                    total_repos = data.get("total_count")
                else:
                    failed.append(f"{gpu_id} (HTTP {status})")
                time.sleep(2)  # GitHub rate limit: 10 req/min unauthenticated
            except Exception as exc:
                failed.append(f"{gpu_id} ({exc})")
                continue
        # A rate-limited query used to score as 0 repos and was then skipped
        # by the merge, silently keeping the old score. Leave it out instead;
        # the merge marks the input stale.
        if total_repos is None:
            continue

        # Normalize to a 0-100 score (H100 ~95, newer GPUs lower)
        # Scale: 1000+ repos = 95+, 100 = ~70, 10 = ~40, 0 = 20
        if total_repos >= 1000:
            score = min(98, 85 + int((total_repos - 1000) / 500))
        elif total_repos >= 100:
            score = 60 + int((total_repos - 100) / 30)
        elif total_repos >= 10:
            score = 30 + int((total_repos - 10) / 3)
        else:
            score = max(15, total_repos * 3)

        results[gpu_id] = {
            "repo_count": total_repos,
            "github_compat_score": min(score, 99),
        }

    if not results:
        raise RuntimeError("GitHub: every search failed: " + "; ".join(failed[:3]))
    if failed:
        log_info(f"GitHub Compat: no result for {', '.join(failed)}")
    log_ok("GitHub Compat", f"{len(results)}/{len(_GPU_SEARCH_TERMS)} GPUs scored")
    return results


def merge_sentiment_into_data(data, reddit, hf, github):
    """Merge live sentiment data into the existing sentiment section."""
    sentiment = data.get("sentiment", {})
    now = datetime.now(timezone.utc).isoformat()

    for gpu_id in _GPU_SEARCH_TERMS:
        if gpu_id not in sentiment:
            sentiment[gpu_id] = {
                "score": 50, "ecosystem": "early", "adoption": "stable",
                "community_pick": False, "pros": [], "cons": [],
                "top_use_case": "",
            }
        s = sentiment[gpu_id]

        # Store previous score for trend tracking
        prev_score = s.get("score", 50)
        history = s.get("score_history", [])

        # Each input records the date it was last actually fetched. An input
        # not fetched this run keeps its previous value (one bad run should
        # not zero a score) but is listed in `stale_inputs`, so a score built
        # on carried-forward numbers says so instead of passing for live.
        as_of = s.setdefault("inputs_as_of", {})
        today = now[:10]

        # Reddit data. A fetched result with 0 mentions is a real reading.
        rd = reddit.get(gpu_id)
        if rd is not None:
            s["mentions_30d"] = rd["mentions_30d"]
            s["hot_topics"] = rd.get("hot_topics", [])
            if rd["mentions_30d"] > 0:
                s["reddit_sentiment"] = rd["reddit_sentiment"]
            as_of["reddit"] = today

        # HuggingFace data
        hfd = hf.get(gpu_id)
        if hfd is not None:
            s["hf_models_trained"] = hfd["model_count"]
            if hfd.get("estimated"):
                s["hf_models_estimated"] = True
            else:
                s.pop("hf_models_estimated", None)
            as_of["huggingface"] = today

        # GitHub data
        ghd = github.get(gpu_id)
        if ghd is not None:
            s["github_compat_score"] = ghd["github_compat_score"]
            s["github_repos"] = ghd["repo_count"]
            as_of["github"] = today

        stale_inputs = [k for k in ("reddit", "huggingface", "github") if as_of.get(k) != today]
        if stale_inputs:
            s["stale"] = True
            s["stale_inputs"] = stale_inputs
        else:
            s.pop("stale", None)
            s.pop("stale_inputs", None)

        # Recalculate composite score:
        # 35% reddit sentiment + 30% github compat + 20% HF activity + 15% mentions volume
        reddit_score = s.get("reddit_sentiment", 0.5) * 100
        github_score = s.get("github_compat_score", 50)
        mentions = s.get("mentions_30d", 0)
        mention_score = min(100, mentions / 300 * 100)  # 300+ mentions = 100
        hf_count = s.get("hf_models_trained", 0)
        hf_score = min(100, hf_count / 400 * 100)  # 400+ models = 100

        new_score = int(reddit_score * 0.35 + github_score * 0.30 + hf_score * 0.20 + mention_score * 0.15)
        s["score"] = max(10, min(99, new_score))

        # Update adoption trend based on score change
        score_delta = s["score"] - prev_score
        if score_delta > 3:
            s["adoption"] = "rising"
        elif score_delta < -3:
            s["adoption"] = "declining"
        else:
            s["adoption"] = "stable"

        # Score history: one point per day, and only when at least one input
        # was actually re-read. Appending the same carried-forward score every
        # run is how a frozen series came to look like a stable one.
        if len(stale_inputs) < 3:
            if history and history[-1].get("date") == today:
                history[-1] = {"date": today, "score": s["score"]}
            else:
                history.append({"date": today, "score": s["score"]})
            s["last_updated"] = now
        s["score_history"] = history[-8:]

        # Update community_pick: top 2 scores get the badge
        sentiment[gpu_id] = s

    # Set community_pick for top 2
    sorted_gpus = sorted(sentiment.items(), key=lambda x: x[1].get("score", 0), reverse=True)
    for i, (gid, gs) in enumerate(sorted_gpus):
        gs["community_pick"] = i < 2

    data["sentiment"] = sentiment
    log_ok("Sentiment Merge", f"{len(sentiment)} GPUs updated")
    return data


# ===================================================================
# 4. AI ANALYSIS UPDATER
# ===================================================================

def load_config():
    """LLM config, from the environment first and config.py second.

    config.py is gitignored, so in CI it does not exist and this returned None
    -- update_ai_analysis then logged "No LLM config found" and left
    ai_analysis.json untouched. The AI sections were therefore only ever
    refreshed by a human running the pipeline locally, which is exactly the
    kind of silent staleness this dashboard is supposed to avoid. Reading the
    environment lets the workflow supply the same values as secrets.
    """
    api_base = os.environ.get("LLM_API_BASE")
    api_key = os.environ.get("LLM_API_KEY")
    model = os.environ.get("LLM_MODEL")
    if api_base and api_key and model:
        return {"base": api_base, "key": api_key, "model": model}

    try:
        # Use direct file reading to avoid import issues
        config = {}
        config_path = CONFIG_PY
        if not os.path.isfile(config_path):
            return None
        with open(config_path) as f:
            exec(f.read(), config)
        api_base = config.get("LLM_API_BASE")
        api_key = config.get("LLM_API_KEY")
        model = config.get("LLM_MODEL")
        if api_base and api_key and model:
            return {"base": api_base, "key": api_key, "model": model}
    except Exception as exc:
        log_info(f"Could not load config.py: {exc}")
    return None


def _stock_figures(data):
    """Per-ticker stock figures for the LLM, every one labelled and pre-computed.

    Handing the model raw current / 52_week_high / 52_week_low / ytd_change_pct
    let it do the arithmetic and pair the wrong numbers: the commentary said
    "NVDA 33% below its 52-week high near $124.50" -- $124.50 was the 52-week
    LOW, 33% was the YTD move, and the price was 48% below the high. Every
    relationship it might quote is spelled out here instead.
    """
    out = {}
    for tk, st in (data.get("stocks") or {}).items():
        px, hi, lo = st.get("current_price"), st.get("52_week_high"), st.get("52_week_low")
        prev = st.get("previous_close")
        out[tk] = {
            "price_usd": px,
            "previous_close_usd": prev,
            "change_1d_pct": round((px / prev - 1) * 100, 1) if px and prev else None,
            "week52_high_usd": hi,
            "week52_low_usd": lo,
            "pct_below_52w_high": round((1 - px / hi) * 100, 1) if px and hi else None,
            "pct_above_52w_low": round((px / lo - 1) * 100, 1) if px and lo else None,
            "ytd_pct_vs_prior_year_end_close": st.get("ytd_change_pct"),
        }
    return out


_STOCK_GUARD = (
    " Stock figures: quote ONLY the labelled values in stock_figures, verbatim. "
    "week52_high_usd is the 52-week HIGH and week52_low_usd the 52-week LOW; "
    "'X% below the 52-week high' is pct_below_52w_high, 'X% above the 52-week low' is "
    "pct_above_52w_low, and year-to-date is ytd_pct_vs_prior_year_end_close. Never "
    "compute or combine these yourself."
    " Where a value in the data is null or missing, write 'n/a' -- never null, None or NaN."
)

# The snapshot carries JSON nulls for figures that are deliberately unmeasured
# (e.g. volatility for a GPU with no clean provider basket). The model copied
# them verbatim into tables, so the page showed "null" cells. Normalise any
# that still slip through, in table cells and as bare words in prose.
_NULL_CELL = _re.compile(r"(?<=\|)[ \t]*(?:null|None|NaN|undefined)[ \t]*(?=\|)")
# "None" is ordinary English ("None of the providers..."), so outside a table
# cell only the programming spellings are replaced.
_NULL_WORD = _re.compile(r"(?<![\w.$-])(?:null|NaN|undefined)(?![\w-]|\.\w)")


def _scrub_nulls(text):
    if not isinstance(text, str):
        return text
    return _NULL_WORD.sub("n/a", _NULL_CELL.sub(" n/a ", text))

_TICKER_ALIASES = {"NVDA": ("NVDA", "NVIDIA", "Nvidia"), "AMD": ("AMD",)}


def _check_stock_claims(text, figures, tol_pct=1.0, tol_pp=1.5):
    """Problems with any 52-week figure the text quotes; [] when it is clean.

    Cheap and deliberately narrow: only phrases that tie a number to "52-week
    high/low" are checked, against the ticker named most recently before them.
    """
    problems = []
    if not text or not figures:
        return problems

    def ticker_at(pos):
        best, best_at = None, -1
        window = text[max(0, pos - 300):pos]
        for tk, names in _TICKER_ALIASES.items():
            for n in names:
                i = window.rfind(n)
                if i > best_at:
                    best, best_at = tk, i
        return best if best in figures else None

    def candidates(pos):
        tk = ticker_at(pos)
        return [figures[tk]] if tk else list(figures.values())

    def close(val, ref, tol, relative):
        if ref is None:
            return False
        return abs(val - ref) <= (abs(ref) * tol / 100 if relative else tol)

    hl = r"52[- ]week\s+(high|low)"
    # "$X ... 52-week high" is too loose to pair; only "<52-week high/low>
    # (of|near|at|around|:|,|() $X" is checked for dollars.
    for m in _re.finditer(hl + r"[^$\d%.;]{0,25}\$\s?(\d[\d,]*(?:\.\d+)?)", text, _re.IGNORECASE):
        kind, val = m.group(1).lower(), float(m.group(2).replace(",", ""))
        key = "week52_high_usd" if kind == "high" else "week52_low_usd"
        if not any(close(val, f.get(key), tol_pct, True) for f in candidates(m.start())):
            problems.append(f"'{m.group(0).strip()}' does not match {key}")
    for m in _re.finditer(r"(\d+(?:\.\d+)?)%\s+(below|under|off|beneath|above|over)\s+"
                          r"(?:its\s+|the\s+|a\s+)?" + hl, text, _re.IGNORECASE):
        val, kind = float(m.group(1)), m.group(3).lower()
        key = "pct_below_52w_high" if kind == "high" else "pct_above_52w_low"
        if not any(close(val, f.get(key), tol_pp, False) for f in candidates(m.start())):
            problems.append(f"'{m.group(0).strip()}' does not match {key}")
    return problems


def _generate_checked(config, system, user, figures, label):
    """LLM call plus the stock-figure check; one corrective retry, then give up.

    Returns the text, or raises so the caller keeps the previous block rather
    than publishing a misquote.
    """
    content = _call_llm(config, system + _STOCK_GUARD, user)
    content = _scrub_nulls(content)
    problems = _check_stock_claims(content, figures)
    if not problems:
        return content
    log_info(f"AI/{label}: stock figures misquoted ({'; '.join(problems[:3])}); regenerating")
    retry_user = (user + "\n\nA previous draft misquoted stock figures: " + "; ".join(problems)
                  + ". Use the stock_figures values exactly as labelled.")
    content = _scrub_nulls(_call_llm(config, system + _STOCK_GUARD, retry_user))
    problems = _check_stock_claims(content, figures)
    if problems:
        raise RuntimeError("stock figures still misquoted after retry: " + "; ".join(problems[:3]))
    return content


def _build_market_snapshot(data):
    """Build a compact market snapshot dict for LLM prompts."""
    providers = data.get("providers", {})
    price_summary = {}
    for prov_name, prov in providers.items():
        gpus = prov.get("gpus", {})
        for gpu_id, gpu_info in gpus.items():
            price = gpu_info.get("price_per_gpu_hr")
            if price is not None and _usable(gpu_info):
                if gpu_id not in price_summary:
                    price_summary[gpu_id] = []
                price_summary[gpu_id].append({"provider": prov_name, "price": price})

    for gpu_id in price_summary:
        price_summary[gpu_id].sort(key=lambda x: x["price"])

    return {
        "gpu_pricing": {k: v[:5] for k, v in price_summary.items()},
        # Labelled, pre-computed figures only -- see _stock_figures. The raw
        # stocks block is not passed, so there is nothing to mis-pair.
        "stock_figures": _stock_figures(data),
        "recent_headlines": [a.get("headline", "") for a in data.get("news", [])[:10]],
        "historical": {k: dict(list(v.items())[-6:]) for k, v in data.get("historical", {}).items()},
        "sentiment": {k: {"score": v.get("score"), "adoption": v.get("adoption"), "mentions_30d": v.get("mentions_30d")} for k, v in data.get("sentiment", {}).items()},
        "forecasts": {k: {"trend": v.get("trend"), "next_month": v.get("next_month")} for k, v in data.get("forecasts", {}).items()} if data.get("forecasts") else {},
        "matrix": [{"gpu_id": m["gpu_id"], "cheapest_price": m.get("cheapest_price"), "cheapest_provider": m.get("cheapest_provider"), "monthly_change_pct": m.get("monthly_change_pct"), "flops_per_dollar": m.get("flops_per_dollar")} for m in data.get("matrix", [])[:15]],
        # The outlook prompt points at "the volatility block"; it was never in
        # the snapshot. Only GPUs that have an entry are listed.
        "volatility": {k: {"change_30d_pct": v.get("change_30d_pct"), "change_90d_pct": v.get("change_90d_pct"),
                           "regime": v.get("regime")}
                       for k, v in (data.get("volatility") or {}).items() if isinstance(v, dict)},
        "spot": {k: {"on_demand_avg": v.get("on_demand_avg"), "quarterly_trend": v.get("quarterly_trend")} for k, v in data.get("spot", {}).items()},
        "specs": {k: {"vram_gb": v.get("vram_gb"), "fp16_tflops": v.get("fp16_tflops"), "tdp_watts": v.get("tdp_watts")} for k, v in data.get("specs", {}).items()},
        # Traded forward prices from Kalshi/Polymarket. The forecast section is
        # told to anchor on these rather than invent a target range.
        "prediction_markets": {
            g.get("label", g.get("gpu")): {
                "market_implied_curve": [
                    {"month": p.get("horizon_label"), "implied_usd_per_gpu_hr": p.get("implied_price")}
                    for p in (g.get("curve") or [])
                ],
                "cheapest_listed_now": g.get("listed_cheapest"),
            }
            for g in ((data.get("prediction_markets") or {}).get("gpus") or [])
        },
        "date": datetime.now().strftime("%Y-%m-%d"),
    }


def _call_llm(config, system_prompt, user_prompt, max_tokens=3000, max_attempts=3):
    """Call the LLM API and return the response content string.

    The configured model is a reasoning model, so its output budget is shared
    between the hidden reasoning trace and the answer. A section whose reasoning
    ran long used to come back with `content: null` and `finish_reason: length`,
    which surfaced as a hard "LLM returned empty content" failure and left that
    section frozen at whatever it last said. Retry with a bigger budget instead.
    """
    url = f"{config['base']}/chat/completions"
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {config['key']}",
    }

    budget = max_tokens
    for attempt in range(1, max_attempts + 1):
        payload = {
            "model": config["model"],
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "max_tokens": budget,
            "temperature": 0.3,
        }
        status, body = http_post(url, payload, headers=headers, timeout=180)
        if status != 200:
            raise RuntimeError(f"LLM API returned HTTP {status}: {body[:200]}")

        choice = (json.loads(body).get("choices") or [{}])[0]
        content = (choice.get("message") or {}).get("content") or ""
        if content.strip():
            return content

        if choice.get("finish_reason") != "length" or attempt == max_attempts:
            raise RuntimeError(
                f"LLM returned empty content (finish_reason={choice.get('finish_reason')}, "
                f"max_tokens={budget})"
            )

        budget *= 2
        log_info(f"LLM spent its budget on reasoning; retrying with max_tokens={budget}")

    raise RuntimeError("LLM returned empty content")


# Section definitions: key -> (type, system_prompt, user_prompt_template)
# The user_prompt_template receives the snapshot JSON string as {snapshot}.
_AI_SECTIONS = {
    "summary": {
        "type": "quick_summary",
        "system": (
            "You are a GPU compute market analyst. Provide a concise market brief "
            "(300-500 words) covering: current GPU pricing trends, key stock movements, "
            "notable news, and actionable insights for organizations planning GPU procurement. "
            "Use markdown formatting. Be specific with numbers and prices."
        ),
        "user": "Generate a market brief based on this data:\n\n{snapshot}",
    },
    "trends": {
        "type": "market_trends",
        "system": (
            "You are a GPU compute market analyst specializing in pricing trends. "
            "Analyze GPU pricing trends using the historical data, monthly changes, and spot market data. "
            "Include a table of price changes, identify key dynamics (supply loosening, new GPU adoption, "
            "AMD competition, regional premiums), and list what to watch. Use markdown. Be specific with numbers."
        ),
        "user": "Analyze GPU pricing trends from this market data:\n\n{snapshot}",
    },
    "regional": {
        "type": "regional_analysis",
        "system": (
            "You are a GPU compute market analyst specializing in regional pricing. "
            "Provide a regional GPU pricing guide covering price premiums by region, "
            "fastest growing markets, and regional recommendations for cost-sensitive, "
            "compliance-required, and global inference workloads. Use markdown tables."
        ),
        "user": "Generate a regional pricing analysis from this data:\n\n{snapshot}",
    },
    "investment": {
        "type": "investment_outlook",
        "system": (
            "You are a GPU procurement advisor. Provide a GPU procurement guide covering: "
            "when to commit to reserved instances vs spot/on-demand, best deals right now with "
            "specific providers and prices, migration timing recommendations (e.g. A100->H100, H100->B200), "
            "and a provider comparison table. Use markdown. Be specific with prices and provider names."
        ),
        "user": "Generate a GPU procurement guide from this data:\n\n{snapshot}",
    },
    "notes": {
        "type": "market_notes",
        "system": (
            "You are a GPU market analyst writing a weekly market snapshot. Cover: "
            "prices moving this week with specific numbers and MoM changes, what changed in the market, "
            "quick buy/wait/sell recommendations, and 90-day price targets in a table. "
            "Use markdown. Keep it concise and actionable."
        ),
        "user": "Generate a market snapshot from this data:\n\n{snapshot}",
    },
    "efficiency": {
        "type": "efficiency_optimization",
        "system": (
            "You are a GPU compute optimization expert. Provide an optimization checklist covering: "
            "right-sizing guide (common mistakes and workload-to-GPU matching table), "
            "reducing idle time strategies, provider efficiency comparison, and quick wins "
            "with specific dollar savings. Use markdown tables. Be specific with prices."
        ),
        "user": "Generate GPU efficiency optimization advice from this data:\n\n{snapshot}",
    },
    "forecast": {
        # Kept under the "forecast" key for the page, but it no longer asks the
        # model to invent targets with "Confidence: High". The only forward
        # prices this dashboard has are the traded prediction-market quotes.
        "type": "price_outlook",
        "system": (
            "You are a GPU market analyst writing a short price outlook. Do NOT invent price "
            "targets, confidence levels or forecast tables. Structure: (1) what the "
            "prediction_markets block says -- traded implied prices from Kalshi and Polymarket, "
            "quoting them as given (an implied price marked as a floor or ceiling is a bound, "
            "write it as '>= $X' or '<= $X'); note they settle on the Ornn neocloud index, a "
            "different basket from the provider list prices, so compare direction not level; "
            "(2) recent realised moves from the volatility block (30d/90d change); (3) factors "
            "that could push prices up or down, stated qualitatively. If there is no market "
            "quote for a GPU, say there is none. Use the prices in the snapshot only."
        ),
        "user": "Write the outlook from this data:\n\n{snapshot}",
    },
    "sustainability": {
        "type": "sustainability_risk",
        "system": (
            "You are a GPU supply chain and sustainability analyst. Cover: "
            "GPU availability status table (lead times, status, trend), key supply chain risks "
            "(TSMC, HBM memory, CoWoS packaging), regulatory risks (export controls, EU AI Act), "
            "geopolitical risks, and green compute provider comparison. Use markdown tables."
        ),
        "user": "Generate a supply chain and sustainability analysis from this data:\n\n{snapshot}",
    },
    # The two inline commentary boxes -- price dynamics on Trends, community
    # sentiment on Overview. They used to be generated in the browser, which
    # meant a live LLM call from the page and therefore a reachable credential:
    # on GitHub Pages that was the embedded key, and once that was removed they
    # simply failed. Generated here, they behave like every other AI section --
    # written once per run into ai_analysis.json and served as static text.
    "price_commentary": {
        "type": "price_commentary",
        "system": (
            "You are a GPU compute market analyst. Write a brief, insightful commentary "
            "(150 words max) on GPU price dynamics based on the data below. For each GPU, "
            "explain the month-over-month price trend and the likely reasons (supply/demand, "
            "new chip launches, contract shifts, AI training demand). Use **bold** for GPU "
            "names. Be specific with numbers. No greetings or introductions -- start directly "
            "with the analysis. A short flowing paragraph, not bullet points. The monthly "
            "history is short by design: it only covers the period measured on one consistent "
            "basis, so do not infer year-on-year trends from it."
        ),
        "user": "Analyse the price dynamics and the reasons behind them:\n\n{snapshot}",
    },
    "sentiment_commentary": {
        "type": "sentiment_commentary",
        "system": (
            "You are analysing developer and MLOps community sentiment for GPU hardware. "
            "Write a brief insightful commentary (120 words max) on sentiment trends. Compare "
            "GPU popularity and highlight which are gaining or losing developer mindshare and "
            "why (framework support, price changes, new releases, ecosystem maturity). Use "
            "**bold** for GPU names. Start directly with the analysis -- no intro. A flowing "
            "paragraph, not bullet points."
        ),
        "user": "Analyse the community sentiment dynamics:\n\n{snapshot}",
    },
}


def _gpu_sections_to_build(data, existing_ai):
    """Which per-GPU deep dives to generate.

    This used to return only the gpu_* keys already present in
    ai_analysis.json, so it regenerated what existed and never created
    anything new. Only gpu_H100-SXM was ever seeded, so the GPU Deep Dive
    panel worked for one of seventeen GPUs and every other selection fell
    through to a server endpoint that no longer exists.

    Build one for every GPU that has a live price, which is exactly the set a
    reader can act on.
    """
    priced = [m["gpu_id"] for m in (data.get("matrix") or []) if m.get("cheapest_price")]
    existing = [k.replace("gpu_", "", 1) for k in existing_ai if k.startswith("gpu_")]
    seen, out = set(), []
    for gpu_id in priced + existing:
        if gpu_id not in seen:
            seen.add(gpu_id)
            out.append(gpu_id)
    return out


def _build_gpu_section_prompt(gpu_id, snapshot_str):
    """Build system/user prompts for a per-GPU deep dive."""
    system = (
        f"You are a GPU market analyst. Provide a detailed market report for the {gpu_id} GPU. "
        "Include: specs at a glance table, price trend analysis, best providers table with prices, "
        "who should use it, and a buy/wait/sell recommendation. Use markdown. Be specific with numbers."
    )
    user = f"Generate a detailed market report for {gpu_id} based on this data:\n\n{snapshot_str}"
    return system, user


def stamp_ai_freshness(data, ai):
    """Record how old the AI commentary is, alongside the other sections.

    ai_analysis.json lives in its own file, so stamp_freshness never saw it:
    every section stayed dated 2026-08-31 for ten weeks while the Data tab
    showed all-green and the text quoted prices that no longer existed.
    """
    stamps = sorted(
        v.get("timestamp") for v in (ai or {}).values()
        if isinstance(v, dict) and v.get("timestamp")
    )
    fresh = data.setdefault("_meta", {}).setdefault("freshness", {})
    entry = fresh.setdefault("ai_analysis", {})
    entry["auto"] = True
    if not stamps:
        entry["refreshed"] = None
        return
    newest, oldest = stamps[-1][:10], stamps[0][:10]
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    if entry.get("refreshed") == newest and newest != today:
        entry["stale_runs"] = entry.get("stale_runs", 0) + 1
    elif newest == today:
        entry.pop("stale_runs", None)
    entry["refreshed"] = newest
    entry["oldest_section"] = oldest
    sections = data["_meta"].setdefault("sections", {})
    sections.setdefault("ai_analysis", {
        "basis": "modeled",
        "detail": ("Language-model commentary over the snapshot of this data. Not a "
                   "forecast. Each block carries its generation date; blocks older "
                   "than 7 days are flagged on the page."),
    })


def update_ai_analysis(data, existing_ai):
    """Update ai_analysis.json, regenerating ALL sections via LLM."""
    now = datetime.now(timezone.utc).isoformat()
    config = load_config()

    if not config:
        log_info("No LLM config found -- keeping existing ai_analysis.json unchanged")
        if os.environ.get("GITHUB_ACTIONS"):
            # Surface it on the run page; it went unnoticed for ten weeks.
            print("::warning::AI analysis not refreshed: LLM_API_BASE / LLM_API_KEY / "
                  "LLM_MODEL secrets are not set")
        return existing_ai

    snapshot = _build_market_snapshot(data)
    snapshot_str = json.dumps(snapshot, indent=2, default=str)

    # Regenerate each standard section
    for section_key, section_def in _AI_SECTIONS.items():
        try:
            log_info(f"Regenerating AI section: {section_key}...")
            user_prompt = section_def["user"].format(snapshot=snapshot_str)
            content = _generate_checked(config, section_def["system"], user_prompt,
                                        snapshot["stock_figures"], section_key)
            existing_ai[section_key] = {
                "analysis": content,
                "type": section_def["type"],
                "timestamp": now,
            }
            log_ok(f"AI/{section_key}", f"{len(content)} chars")
        except Exception as exc:
            log_fail(f"AI/{section_key}", str(exc))

    # Regenerate per-GPU sections (e.g. gpu_H100-SXM)
    for gpu_id in _gpu_sections_to_build(data, existing_ai):
        gk = f"gpu_{gpu_id}"
        try:
            log_info(f"Regenerating AI section: {gk}...")
            sys_prompt, usr_prompt = _build_gpu_section_prompt(gpu_id, snapshot_str)
            content = _generate_checked(config, sys_prompt, usr_prompt,
                                        snapshot["stock_figures"], gk)
            existing_ai[gk] = {
                "analysis": content,
                "gpu_id": gpu_id,
                "timestamp": now,
            }
            log_ok(f"AI/{gk}", f"{len(content)} chars")
        except Exception as exc:
            log_fail(f"AI/{gk}", str(exc))

    return existing_ai


# ===================================================================
# MAIN
# ===================================================================

def main():
    print("=" * 60)
    print("  GPU Market Data Updater")
    print(f"  {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 60)
    print()

    # Load existing data as template
    data = load_existing(DATA_JSON)
    if not data:
        log_info("No existing data.json or embedded_data.json found. Starting fresh.")
        data = {}

    _snapshot_before = json.loads(json.dumps(data)) if data else None

    existing_ai = load_existing(AI_ANALYSIS_JSON)
    if not existing_ai:
        existing_ai = {}

    # Track update timestamp
    data["last_updated"] = datetime.now(timezone.utc).isoformat()

    # ---- 1. GPU Cloud Pricing ----
    print("[1/10] GPU Cloud Pricing")
    print("-" * 40)

    vastai_prices = None
    try:
        vastai_prices = fetch_vastai_pricing()
    except Exception as exc:
        log_fail("Vast.ai", str(exc))

    runpod_prices = None
    try:
        runpod_prices = fetch_runpod_pricing()
    except Exception as exc:
        log_fail("RunPod", str(exc))

    azure_prices = None
    try:
        azure_prices = fetch_azure_pricing()
    except Exception as exc:
        log_fail("Azure", str(exc))

    lambda_prices = None
    try:
        lambda_prices = fetch_lambda_pricing()
    except Exception as exc:
        log_fail("Lambda", str(exc))

    coreweave_prices = None
    try:
        coreweave_prices = fetch_coreweave_pricing()
    except Exception as exc:
        log_fail("CoreWeave", str(exc))

    together_prices = None
    try:
        together_prices = fetch_together_pricing()
    except Exception as exc:
        log_fail("Together", str(exc))

    aws_prices = None
    try:
        aws_prices = fetch_aws_pricing()
    except Exception as exc:
        log_fail("AWS", str(exc))

    gcp_prices = None
    try:
        gcp_prices = fetch_gcp_pricing()
    except Exception as exc:
        log_fail("GCP", str(exc))

    extra_prices = {}
    for prov_key, (fetch_fn, prov_name, source_tag) in EXTRA_PROVIDERS.items():
        try:
            prices = fetch_fn()
            log_ok(prov_key, f"{len(prices)} GPU types")
            extra_prices[prov_key] = (prov_name, source_tag, prices)
        except Exception as exc:
            log_fail(prov_key, str(exc))

    data = merge_live_pricing_into_data(
        data,
        vastai_prices,
        runpod_prices,
        azure_prices=azure_prices,
        lambda_prices=lambda_prices,
        coreweave_prices=coreweave_prices,
        together_prices=together_prices,
        aws_prices=aws_prices,
        gcp_prices=gcp_prices,
        extra_prices=extra_prices,
    )
    print()

    # ---- 2. Recalculate derived data (matrix, historical, spot) ----
    # Historical used to be step 2, appending one month at a time onto a
    # hand-seeded series -- which is how the 2026-03/2026-04 basis cliff got
    # there. rebuild_historical (in price_history, step 8) now recomputes every
    # month from the daily per-provider record instead.
    # ---- 1b. Committed-term prices (top-tier GPUs) ----
    # Before spot/TCO: attach_terms sets the headline reserved_1yr_hr /
    # reserved_3yr_hr those read (AWS's now come from its Savings Plans).
    term_fetched, term_failed = {}, set()
    for prov_key, fn in [("AWS", fetch_aws_savings_plans), *TERM_PROVIDERS.items()]:
        try:
            term_fetched[prov_key] = fn()
            log_ok(f"Terms/{prov_key}", f"{sum(len(v) for v in term_fetched[prov_key].values())} committed rates")
        except Exception as exc:
            term_failed.add(prov_key)
            log_fail(f"Terms/{prov_key}", str(exc))
    try:
        data = attach_terms(data, term_fetched, term_failed, data["last_updated"])
    except Exception as exc:
        log_fail("Terms", str(exc))
    print()

    print("[2/10] Recalculate Spot")
    print("-" * 40)
    try:
        data = update_spot(data)
    except Exception as exc:
        log_fail("Spot", str(exc))
    print()

    print("[3/10] Recalculate Matrix")
    print("-" * 40)
    try:
        data = recalculate_matrix(data)
    except Exception as exc:
        log_fail("Matrix", str(exc))

    # Before TCO: TCO's self-hosted power line is derived from this.
    try:
        data = build_gpu_carbon(data, log_ok=log_ok)
    except Exception as exc:
        log_fail("Sustainability", str(exc))

    try:
        data = refresh_tco(data)
    except Exception as exc:
        log_fail("TCO", str(exc))

    try:
        data = refresh_lead_times(data)
    except Exception as exc:
        log_fail("Lead Times", str(exc))

    try:
        data = refresh_inference_market(data, log_info=log_info, log_ok=log_ok)
    except Exception as exc:
        log_fail("Inference Market", str(exc))
    print()

    # ---- 5. Stock Prices ----
    print("[4/10] Stock Prices")
    print("-" * 40)

    stocks = []
    for ticker in ["NVDA", "AMD"]:
        try:
            stock = fetch_stock_price(ticker)
            stocks.append(stock)
        except Exception as exc:
            log_fail(f"Stock/{ticker}", str(exc))

    data = merge_stocks_into_data(data, stocks)
    print()

    # ---- 6. News ----
    print("[5/10] News Headlines")
    print("-" * 40)

    try:
        articles = fetch_news_rss()
        data = merge_news_into_data(data, articles)
    except Exception as exc:
        log_fail("Google News RSS", str(exc))
    print()

    # ---- 7. Community Sentiment (Reddit + HuggingFace + GitHub) ----
    print("[6/10] Reddit Sentiment")
    print("-" * 40)

    reddit_data = {}
    try:
        reddit_data = fetch_reddit_sentiment()
    except Exception as exc:
        log_fail("Reddit Sentiment", str(exc))
    print()

    print("[7/10] HuggingFace + GitHub")
    print("-" * 40)

    hf_data = {}
    github_data = {}
    try:
        hf_data = fetch_huggingface_models()
    except Exception as exc:
        log_fail("HuggingFace", str(exc))

    try:
        github_data = fetch_github_compat()
    except Exception as exc:
        log_fail("GitHub Compat", str(exc))

    # Always merged, even with nothing fetched: the merge is what marks the
    # carried-forward inputs stale. Skipping it republished last run's scores
    # unflagged.
    try:
        data = merge_sentiment_into_data(data, reddit_data, hf_data, github_data)
    except Exception as exc:
        log_fail("Sentiment Merge", str(exc))
    print()

    # ---- 9. Derived analytics: regional, volatility, model fit ----
    print("[8/10] Regional / Volatility / Model Fit")
    print("-" * 40)

    try:
        data = build_regional(data)
    except Exception as exc:
        log_fail("Regional", str(exc))

    # Price history rebuilds `historical` from the daily per-provider record,
    # and volatility is computed off `historical` -- so it has to run first.
    # The other way round, volatility measured the old spliced series.
    try:
        data = build_price_history(data, PROJECT_DIR, log_info=log_info, log_ok=log_ok)
    except Exception as exc:
        log_fail("Price History", str(exc))
    # The matrix's month-on-month figure reads `historical`, so it is set only
    # now that this run's rebuild is in place.
    data = apply_matrix_monthly_change(data)

    try:
        data = record_term_history(data, PROJECT_DIR, log_info=log_info)
        data = build_term_structure(data, log_ok=log_ok)
    except Exception as exc:
        log_fail("Term Structure", str(exc))

    # Reserved market: short-term capacity, discount schedules, regional
    # prices and market indexes. Runs after term_structure (its takeaways
    # read it). A failed source keeps its previous section.
    rm_fetched, rm_failed = {}, set()
    for key, label, fn in (
        ("cb", "Capacity Blocks", reserved_market.fetch_aws_capacity_blocks),
        ("aws_regional", "AWS Regional", reserved_market.fetch_aws_regional_on_demand),
        ("azure_regional", "Azure Regional Commit", reserved_market.fetch_azure_regional),
        ("ornn", "Ornn Index", reserved_market.fetch_ornn),
        ("getdeploying", "GetDeploying", reserved_market.fetch_getdeploying),
    ):
        try:
            rm_fetched[key] = fn()
            log_ok(label)
        except Exception as exc:
            rm_failed.add(key)
            log_fail(label, str(exc))
    try:
        data = reserved_market.build_reserved_market(data, rm_fetched, rm_failed, GCP_ALL_RATES, log_ok=log_ok)
    except Exception as exc:
        log_fail("Reserved Market", str(exc))

    # Volatility is computed inside build_price_history now, from the daily
    # record rather than four monthly points.

    try:
        data = build_model_fit(data, log_info=log_info, log_ok=log_ok)
    except Exception as exc:
        log_fail("Model Fit", str(exc))


    # Retired: per-provider utilization was unsourceable, and a 6-month point
    # forecast off ~12 monthly observations was not defensible. compute_volatility
    # above describes what the history actually supports.
    data.pop("utilization", None)
    print()

    # ---- 10. Prediction markets (Kalshi + Polymarket) ----
    print("[9/10] Prediction Markets")
    print("-" * 40)

    kalshi_curves, poly_markets = [], []
    # The fetchers swallow per-request network errors and return an empty
    # list, so "0 results" usually means the venue was unreachable, not that
    # every GPU market closed overnight. Logging that as OK and dropping the
    # section is how a run from a network that blocks both venues published a
    # dashboard with no prediction markets at all (2026-11-10).
    try:
        log_info("Fetching Kalshi GPU compute ladders...")
        kalshi_curves = fetch_kalshi_gpu_markets()
        if kalshi_curves:
            log_ok("Kalshi", f"{len(kalshi_curves)} GPU curves")
        else:
            log_fail("Kalshi", "no GPU curves returned (venue unreachable or no open markets)")
    except Exception as exc:
        log_fail("Kalshi", str(exc))

    try:
        log_info("Fetching Polymarket GPU rental brackets...")
        poly_markets = fetch_polymarket_gpu_markets()
        if poly_markets:
            log_ok("Polymarket", f"{len(poly_markets)} open markets")
        else:
            log_fail("Polymarket", "no open GPU markets returned (venue unreachable or none listed)")
    except Exception as exc:
        log_fail("Polymarket", str(exc))

    if kalshi_curves or poly_markets:
        try:
            data = build_prediction_markets(data, kalshi_curves, poly_markets)
        except Exception as exc:
            log_fail("Prediction Markets", str(exc))
    else:
        # Keep the last quotes for a short while, flagged, rather than blanking
        # the tab over one unreachable run; past PM_STALE_HOURS they go, because
        # a stale order book must not pass for a live one.
        prev = data.get("prediction_markets") or {}
        try:
            age_h = (datetime.now(timezone.utc)
                     - datetime.fromisoformat(prev.get("last_updated"))).total_seconds() / 3600
        except (TypeError, ValueError):
            age_h = None
        if prev and age_h is not None and age_h <= PM_STALE_HOURS:
            prev["stale"] = True
            log_info(f"Prediction markets: keeping quotes from {prev['last_updated'][:16]} (flagged stale)")
        else:
            data.pop("prediction_markets", None)
    print()

    # ---- 10b. Market intelligence: supply, demand, markets, events ----
    # Each build fetches its own sources, logs per-source success/failure and
    # never raises; a source that fails keeps its previous values, marked stale.
    # China/export runs before events, which folds its rules into the calendar.
    print("[MI] Market Intelligence")
    print("-" * 40)
    for build in (_availability.build_availability, _secondary_market.build_secondary_market,
                  _benchmarks.build_benchmarks, _china_export.build_china_export,
                  _events.build_events, _supply_signals.build_supply_signals,
                  _capex.build_capex, _power.build_power, _equities.build_equities,
                  _reserved_dynamics.build_reserved_dynamics):
        try:
            data = build(data, log_info, log_ok, log_fail)
        except Exception as exc:  # belt and braces: builders are meant not to raise
            log_fail(build.__name__, str(exc))
    print()

    # ---- 11. AI Analysis ----
    print("[10/10] AI Analysis")
    print("-" * 40)

    existing_ai = update_ai_analysis(data, existing_ai)
    stamp_ai_freshness(data, existing_ai)
    print()

    try:
        data = refresh_market_indicators(data)
    except Exception as exc:
        log_fail("Market Indicators", str(exc))

    # ---- Rebuild the summary block last, from everything above ----
    try:
        data = refresh_summary(data)
    except Exception as exc:
        log_fail("Summary", str(exc))
    print()

    try:
        data = build_changelog(data, _snapshot_before)
    except Exception as exc:
        log_fail("Changelog", str(exc))

    # Signals, alerts and anomalies read this run's changelog, availability and
    # price history, so they are derived after everything else.
    data = _signals.build_signals(data, log_info, log_ok, log_fail)

    try:
        data = stamp_freshness(data, _results)
    except Exception as exc:
        log_fail("Freshness", str(exc))

    # ---- Save ----
    print("Saving files...")
    print("-" * 40)
    save_json(DATA_JSON, data)
    if existing_ai:
        save_json(AI_ANALYSIS_JSON, existing_ai)

    # ---- Summary ----
    print()
    print("=" * 60)
    print("  SUMMARY")
    print("=" * 60)
    if _results["success"]:
        print(f"  Updated ({len(_results['success'])}):")
        for s in _results["success"]:
            print(f"    + {s}")
    if _results["failed"]:
        print(f"  Failed ({len(_results['failed'])}):")
        for f in _results["failed"]:
            print(f"    - {f}")
    if not _results["failed"]:
        print("  All data sources fetched successfully.")
    print()
    print(f"  data.json:        {DATA_JSON}")
    print(f"  ai_analysis.json: {AI_ANALYSIS_JSON}")
    print("=" * 60)

    return 0 if not _results["failed"] else 1


if __name__ == "__main__":
    sys.exit(main())
