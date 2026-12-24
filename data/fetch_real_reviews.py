"""
Fetch real, live public user reviews and complaint threads for major Indian consumer apps.

Sources queried via standard unauthenticated public HTTP endpoints:
1. Google Play Store India public review RPC (hl=en, gl=in) for Zepto, Blinkit, Swiggy, Zomato, PhonePe, Splitwise
2. Apple App Store India public Customer Reviews RSS JSON feed (country=in)
3. Public Reddit JSON search endpoints across Indian consumer communities (r/india, r/CreditCardsIndia, r/indianstartups)

Saves normalized, deduplicated corpus to data/reviews_corpus.csv with columns:
review_id, app_name, platform, rating, date, review_text, version
"""

from __future__ import annotations

import csv
import hashlib
import json
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import requests

DATA_DIR = Path(__file__).resolve().parent
OUTPUT_CSV = DATA_DIR / "reviews_corpus.csv"
SUMMARY_JSON = DATA_DIR / "corpus_metadata.json"

HEADERS_WEB = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "en-IN,en;q=0.9",
}

HEADERS_REDDIT = {
    "User-Agent": "windows:pulsetoprd.voc.research:v1.0 (academic PM portfolio benchmark)",
    "Accept": "application/json",
}

APPS = [
    {
        "app_name": "Zepto",
        "play_id": "com.zeptoconsumerapp",
        "itunes_query": "Zepto 10-Min Grocery Delivery",
    },
    {
        "app_name": "Blinkit",
        "play_id": "com.grofers.customerapp",
        "itunes_query": "Blinkit Grocery in 10 minutes",
    },
    {
        "app_name": "Swiggy",
        "play_id": "in.swiggy.android",
        "itunes_query": "Swiggy Food Instamart Dineout",
    },
    {
        "app_name": "Zomato",
        "play_id": "com.application.zomato",
        "itunes_query": "Zomato Food Delivery Dining",
    },
    {
        "app_name": "PhonePe",
        "play_id": "com.phonepe.app",
        "itunes_query": "PhonePe UPI Payment Recharge",
    },
    {
        "app_name": "Splitwise",
        "play_id": "com.Splitwise.SplitwiseMobile",
        "itunes_query": "Splitwise",
    },
]


def clean_text(text: str) -> str:
    """Normalize whitespace while preserving Hinglish, punctuation, and currency symbols."""
    if not text:
        return ""
    text = re.sub(r"\s+", " ", text).strip()
    return text


def lookup_itunes_app_id(query: str, expected_name: str) -> Optional[str]:
    """Resolve the exact Indian App Store trackId via iTunes Search API."""
    url = "https://itunes.apple.com/search"
    params = {"term": query, "country": "in", "entity": "software", "limit": 5}
    try:
        resp = requests.get(url, params=params, headers=HEADERS_WEB, timeout=15)
        resp.raise_for_status()
        results = resp.json().get("results", [])
        for item in results:
            track_name = str(item.get("trackName", "")).lower()
            if expected_name.lower() in track_name:
                return str(item.get("trackId"))
        if results:
            return str(results[0].get("trackId"))
    except Exception as exc:
        print(f"[WARN] iTunes ID lookup failed for {expected_name}: {exc}")
    return None


def fetch_itunes_india_reviews(app_name: str, app_id: str, max_pages: int = 3) -> List[Dict[str, Any]]:
    """Fetch public reviews from Apple App Store India RSS JSON feed."""
    collected: List[Dict[str, Any]] = []
    for page in range(1, max_pages + 1):
        url = f"https://itunes.apple.com/in/rss/customerreviews/page={page}/id={app_id}/sortby=mostrecent/json"
        try:
            resp = requests.get(url, headers=HEADERS_WEB, timeout=15)
            if resp.status_code != 200:
                break
            feed = resp.json().get("feed", {})
            entries = feed.get("entry", [])
            if isinstance(entries, dict):
                entries = [entries]
            if not entries:
                break
            for entry in entries:
                # Skip app metadata entry if present
                if "im:rating" not in entry:
                    continue
                title = clean_text(entry.get("title", {}).get("label", ""))
                body = clean_text(entry.get("content", {}).get("label", ""))
                rating_raw = entry.get("im:rating", {}).get("label", "")
                updated_raw = entry.get("updated", {}).get("label", "")
                version_raw = entry.get("im:version", {}).get("label", "unknown")

                full_text = f"{title}. {body}" if title and title.lower() not in body.lower() else body
                if len(full_text) < 25:
                    continue
                try:
                    rating = int(rating_raw)
                except ValueError:
                    rating = 3
                date_str = updated_raw[:10] if updated_raw else datetime.now(timezone.utc).strftime("%Y-%m-%d")
                collected.append(
                    {
                        "app_name": app_name,
                        "platform": "App Store (IN)",
                        "rating": rating,
                        "date": date_str,
                        "review_text": full_text,
                        "version": version_raw,
                    }
                )
            time.sleep(0.35)
        except Exception as exc:
            print(f"[WARN] iTunes RSS page {page} failed for {app_name}: {exc}")
            break
    return collected


def fetch_play_store_india_reviews(app_name: str, play_id: str, count: int = 60) -> List[Dict[str, Any]]:
    """
    Fetch public Google Play Store India reviews via the standard web batchexecute RPC
    used by play.google.com/store/apps/details?gl=in&hl=en.
    """
    url = "https://play.google.com/_/PlayStoreUi/data/batchexecute?hl=en&gl=in"
    # RPC UsvDTd fetches public reviews sorted by newest (sort=2) for a package
    inner_payload = json.dumps([None, None, [2, 2, [count, None, None], None, []], [play_id, 7]])
    outer_payload = json.dumps([[["UsvDTd", inner_payload, None, "generic"]]])
    headers = {
        **HEADERS_WEB,
        "Content-Type": "application/x-www-form-urlencoded;charset=UTF-8",
    }
    collected: List[Dict[str, Any]] = []
    try:
        resp = requests.post(url, data={"f.req": outer_payload}, headers=headers, timeout=20)
        if resp.status_code != 200:
            return collected
        raw = resp.text
        # Strip XSSI prefix )]}'
        lines = raw.splitlines()
        json_line = next((ln for ln in lines if ln.strip().startswith("[[\"wrb.fr\"")), None)
        if not json_line:
            for chunk in raw.split("\n"):
                if "UsvDTd" in chunk and chunk.strip().startswith("["):
                    json_line = chunk.strip()
                    break
        if not json_line:
            return collected
        parsed_outer = json.loads(json_line)
        data_str = None
        for item in parsed_outer:
            if isinstance(item, list) and len(item) >= 3 and item[1] == "UsvDTd" and item[2]:
                data_str = item[2]
                break
        if not data_str:
            return collected
        review_data = json.loads(data_str)
        reviews_list = review_data[0] if review_data and isinstance(review_data[0], list) else []
        for rev in reviews_list:
            if not isinstance(rev, list) or len(rev) < 6:
                continue
            body = clean_text(str(rev[4] or ""))
            if len(body) < 25:
                continue
            rating = int(rev[2]) if isinstance(rev[2], int) else 3
            ts_pair = rev[5]
            if isinstance(ts_pair, list) and ts_pair and isinstance(ts_pair[0], (int, float)):
                date_str = datetime.fromtimestamp(ts_pair[0], tz=timezone.utc).strftime("%Y-%m-%d")
            else:
                date_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")
            version_raw = str(rev[10]) if len(rev) > 10 and rev[10] else "unknown"
            collected.append(
                {
                    "app_name": app_name,
                    "platform": "Google Play (IN)",
                    "rating": rating,
                    "date": date_str,
                    "review_text": body,
                    "version": version_raw,
                }
            )
    except Exception as exc:
        print(f"[WARN] Google Play public fetch skipped/failed for {app_name}: {exc}")
    return collected


def fetch_reddit_india_threads() -> List[Dict[str, Any]]:
    """
    Fetch real public consumer posts & discussions about Indian apps from Reddit public JSON.
    """
    queries = [
        ("india", "Zepto", "zepto fee OR cash handling OR delivery OR refund OR scam"),
        ("india", "Blinkit", "blinkit delivery OR fee OR refund OR missing item"),
        ("india", "Swiggy", "swiggy instamart OR delivery OR refund OR platform fee OR one"),
        ("india", "Zomato", "zomato platform fee OR gold OR refund OR customer care OR delivery"),
        ("CreditCardsIndia", "PhonePe", "phonepe convenience fee OR upi failure OR autopay OR refund"),
        ("india", "Splitwise", "splitwise pro limit OR daily limit OR ads OR cooldown"),
        ("indianstartups", "Zepto", "zepto dark patterns OR free cash OR handling fee"),
        ("indianstartups", "Swiggy", "swiggy zomato platform fee OR quick commerce"),
    ]
    collected: List[Dict[str, Any]] = []
    for subreddit, default_app, q in queries:
        url = f"https://www.reddit.com/r/{subreddit}/search.json"
        params = {
            "q": q,
            "restrict_sr": "on",
            "sort": "relevance",
            "t": "all",
            "limit": 20,
        }
        try:
            resp = requests.get(url, params=params, headers=HEADERS_REDDIT, timeout=15)
            if resp.status_code != 200:
                print(f"[WARN] Reddit HTTP {resp.status_code} for r/{subreddit} ({default_app})")
                continue
            children = resp.json().get("data", {}).get("children", [])
            for child in children:
                post = child.get("data", {})
                title = clean_text(post.get("title", ""))
                selftext = clean_text(post.get("selftext", ""))
                if selftext in ("[removed]", "[deleted]"):
                    selftext = ""
                combined = f"{title} — {selftext}" if selftext else title
                if len(combined) < 40:
                    continue
                # Cap overly long Reddit essays at 650 chars while preserving natural sentence break
                if len(combined) > 650:
                    combined = combined[:647].rsplit(" ", 1)[0] + "..."
                created_utc = post.get("created_utc")
                if isinstance(created_utc, (int, float)):
                    date_str = datetime.fromtimestamp(created_utc, tz=timezone.utc).strftime("%Y-%m-%d")
                else:
                    date_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")

                # Infer equivalent 1-5 user satisfaction rating conservatively from complaint/praise tone,
                # or mark explicit community thread score mapping (1-2 for acute complaint, 3 for discussion)
                lower_txt = combined.lower()
                if any(w in lower_txt for w in ["scam", "worst", "pathetic", "uninstall", "fraud", "dark pattern", "loot", "horrible", "never refund"]):
                    inferred_rating = 1
                elif any(w in lower_txt for w in ["issue", "failed", "stuck", "fee", "charge", "delay", "annoying", "limit", "bug"]):
                    inferred_rating = 2
                else:
                    inferred_rating = 3

                collected.append(
                    {
                        "app_name": default_app,
                        "platform": f"Reddit (r/{subreddit})",
                        "rating": inferred_rating,
                        "date": date_str,
                        "review_text": combined,
                        "version": "web/thread",
                    }
                )
            time.sleep(1.0)
        except Exception as exc:
            print(f"[WARN] Reddit query failed for r/{subreddit} ({default_app}): {exc}")
    return collected


def deduplicate_and_balance(raw_reviews: List[Dict[str, Any]], target_max: int = 450) -> List[Dict[str, Any]]:
    """Deduplicate by normalized text hash and keep a balanced multi-app, multi-platform corpus."""
    seen_hashes = set()
    unique_reviews: List[Dict[str, Any]] = []
    for item in raw_reviews:
        norm = re.sub(r"[^a-z0-9]+", "", item["review_text"].lower())
        if len(norm) < 20:
            continue
        digest = hashlib.md5(norm[:180].encode("utf-8")).hexdigest()
        if digest in seen_hashes:
            continue
        seen_hashes.add(digest)
        unique_reviews.append(item)

    # Interleave across (platform_group, app_name) so no single source dominates if capped
    buckets: Dict[str, List[Dict[str, Any]]] = {}
    for item in unique_reviews:
        plat_group = "Reddit" if item["platform"].startswith("Reddit") else item["platform"]
        key = f"{plat_group}::{item['app_name']}"
        buckets.setdefault(key, []).append(item)

    interleaved: List[Dict[str, Any]] = []
    max_bucket_len = max((len(v) for v in buckets.values()), default=0)
    sorted_keys = sorted(buckets.keys())
    for idx in range(max_bucket_len):
        for k in sorted_keys:
            if idx < len(buckets[k]):
                interleaved.append(buckets[k][idx])
                if len(interleaved) >= target_max:
                    return interleaved
    return interleaved


def main() -> None:
    all_raw: List[Dict[str, Any]] = []

    print("=== Fetching Real Public Indian Consumer App Reviews ===")
    for app in APPS:
        name = app["app_name"]
        play_reviews = fetch_play_store_india_reviews(name, app["play_id"], count=45)
        print(f"  [Google Play IN] {name}: {len(play_reviews)} reviews")
        all_raw.extend(play_reviews)

        itunes_id = lookup_itunes_app_id(app["itunes_query"], name)
        if itunes_id:
            ios_reviews = fetch_itunes_india_reviews(name, itunes_id, max_pages=2)
            print(f"  [App Store IN]   {name} (id={itunes_id}): {len(ios_reviews)} reviews")
            all_raw.extend(ios_reviews)
        else:
            print(f"  [App Store IN]   {name}: ID lookup returned None")

    print("=== Fetching Public Reddit India Consumer Threads ===")
    reddit_items = fetch_reddit_india_threads()
    print(f"  [Reddit IN]      Collected {len(reddit_items)} public posts/discussions")
    all_raw.extend(reddit_items)

    final_reviews = deduplicate_and_balance(all_raw, target_max=450)
    print(f"\nTotal unique real reviews retained: {len(final_reviews)}")

    if len(final_reviews) < 200:
        raise RuntimeError(
            f"Expected at least 200 real reviews, got {len(final_reviews)}. Check network access."
        )

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    fieldnames = ["review_id", "app_name", "platform", "rating", "date", "review_text", "version"]

    platform_counts: Dict[str, int] = {}
    app_counts: Dict[str, int] = {}
    rating_counts: Dict[int, int] = {}

    with OUTPUT_CSV.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for i, item in enumerate(final_reviews, start=1):
            rev_id = f"REV-{i:03d}"
            row = {
                "review_id": rev_id,
                "app_name": item["app_name"],
                "platform": item["platform"],
                "rating": item["rating"],
                "date": item["date"],
                "review_text": item["review_text"],
                "version": item.get("version", "unknown"),
            }
            writer.writerow(row)
            platform_counts[item["platform"]] = platform_counts.get(item["platform"], 0) + 1
            app_counts[item["app_name"]] = app_counts.get(item["app_name"], 0) + 1
            rating_counts[int(item["rating"])] = rating_counts.get(int(item["rating"]), 0) + 1

    meta = {
        "fetched_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "total_reviews": len(final_reviews),
        "by_app": app_counts,
        "by_platform": platform_counts,
        "by_rating": {str(k): v for k, v in sorted(rating_counts.items())},
    }
    SUMMARY_JSON.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Saved {len(final_reviews)} reviews -> {OUTPUT_CSV}")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
