"""Generate fresh, natural-sounding customer reviews for Divine Silver Jewel using Gemini API."""

from __future__ import annotations

import json
import os
import re
import sys
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
REVIEWS_FILE = ROOT_DIR / "reviews.json"
HISTORY_FILE = ROOT_DIR / "reviews_history.json"

ALLOWED_CATEGORIES = ("designs", "quality", "gifting", "service")
TARGET_COUNT = int(os.environ.get("REVIEW_COUNT", "24"))
MAX_HISTORY = 120
GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-4.4-flash-lite")

BANNED_PHRASES = (
    "top-notch",
    "top notch",
    "unparalleled",
    "exceeded expectations",
    "exceeded my expectations",
    "testament",
    "seamless",
    "delighted",
    "plethora",
    "impeccable",
    "exquisite",
    "look no further",
    "must-visit gem",
    "hidden gem",
    "craftsmanship",
    "second to none",
)


def normalize_text(text: str) -> str:
    """Normalize text for duplicate and similarity checks."""
    return re.sub(r"[^a-z0-9\s]", "", text.lower()).strip()


def is_too_similar(candidate: str, existing_list: list[str]) -> bool:
    """Return True if candidate matches or shares too much overlap with recent reviews."""
    norm_cand = normalize_text(candidate)
    if not norm_cand:
        return True
    cand_words = set(norm_cand.split())
    if len(cand_words) < 4:
        return True

    for old in existing_list:
        norm_old = normalize_text(old)
        if norm_cand == norm_old:
            return True
        old_words = set(norm_old.split())
        if not old_words:
            continue
        overlap = len(cand_words & old_words) / max(len(cand_words), len(old_words))
        if overlap >= 0.72:
            return True
    return False


def has_banned_phrase(text: str) -> bool:
    """Reject overly robotic AI clichés and hashtags/emojis."""
    lower = text.lower()
    if "#" in text:
        return True
    return any(phrase in lower for phrase in BANNED_PHRASES)


def load_history() -> list[str]:
    """Load previously generated review texts so new runs avoid repeating them."""
    if not HISTORY_FILE.exists():
        return []
    try:
        data = json.loads(HISTORY_FILE.read_text(encoding="utf-8"))
        if isinstance(data, list):
            return [str(x) for x in data if isinstance(x, str)]
    except Exception:
        pass
    return []


def build_prompt(recent_reviews: list[str], count: int) -> str:
    """Build a prompt that generates varied, human-sounding Indian customer reviews."""
    avoid_block = "\n".join(f"- {r}" for r in recent_reviews[-45:]) if recent_reviews else "(none)"
    return f"""Write {count} brand-new, realistic Google review suggestions for a silver jewellery store named "Divine Silver Jewel" in Junagadh, Gujarat (India).

Business context:
- Sells pure 925/fine silver jewellery: couple rings, rings, chains, bracelets, anklets (payal), daily-wear pieces, festive jewellery, and silver gift items.
- Known for neat finishing, reasonable/fair pricing, polite & patient staff, trustworthy silver purity, and clean packaging.

Strict realism rules (VERY IMPORTANT):
1. Sound like real Indian shoppers typing naturally on their phone — simple, warm, everyday English (not marketing copy).
2. Vary the length across the batch:
   - About 1/3 should be very short (5 to 9 words), e.g. "Nice silver rings and polite staff."
   - About 1/3 should be medium (10 to 17 words).
   - About 1/3 should be slightly detailed (18 to 28 words), mentioning specific visits, gifting, family, or Junagadh naturally.
3. Vary sentence openings — do NOT start many reviews with "Great", "Best", "Excellent", or "Amazing". Mix natural openings like "Bought...", "Visited...", "Really liked...", "Good...", "Found...", "Came here for...", "Happy with...", "My family...", etc.
4. Mention Junagadh in only 2 or 3 reviews, not all of them.
5. NEVER use robotic AI buzzwords like: top-notch, unparalleled, exquisite, impeccable, seamless, delighted, plethora, testament, exceeded expectations, hidden gem, must-visit, look no further, craftsmanship.
6. No emojis, no hashtags, no exclamation mark overuse (at most 1 exclamation mark in 2-3 reviews, mostly plain periods).
7. Distribute evenly across these exact 4 categories:
   - "designs": variety, lightweight, couple rings, daily wear, chains, anklets, trendy styles
   - "quality": pure silver, shine, neat finishing, trustworthy shop, durability
   - "gifting": gifts for wedding, anniversary, birthday, family, neat packaging
   - "service": helpful/polite staff, patient service, fair/reasonable price, quick billing
8. Do NOT repeat or closely paraphrase any of these previously used reviews:
{avoid_block}
"""


def call_gemini(api_key: str, prompt: str) -> list[dict[str, str]]:
    """Call Gemini REST API and return parsed review items."""
    url = (
        f"https://generativelanguage.googleapis.com/v1beta/models/"
        f"{GEMINI_MODEL}:generateContent?key={api_key}"
    )
    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {
            "temperature": 1.0,
            "topP": 0.95,
            "responseMimeType": "application/json",
            "responseSchema": {
                "type": "OBJECT",
                "properties": {
                    "reviews": {
                        "type": "ARRAY",
                        "items": {
                            "type": "OBJECT",
                            "properties": {
                                "text": {"type": "STRING"},
                                "category": {
                                    "type": "STRING",
                                    "enum": list(ALLOWED_CATEGORIES),
                                },
                            },
                            "required": ["text", "category"],
                        },
                    }
                },
                "required": ["reviews"],
            },
        },
    }

    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=45) as resp:
            raw = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Gemini API HTTP {exc.code}: {detail}") from exc

    candidates = raw.get("candidates") or []
    if not candidates:
        raise RuntimeError(f"Empty Gemini response: {raw}")

    parts = candidates[0].get("content", {}).get("parts", [])
    text_blob = "".join(p.get("text", "") for p in parts).strip()
    text_blob = re.sub(r"^```(?:json)?\s*|\s*```$", "", text_blob, flags=re.IGNORECASE)

    parsed = json.loads(text_blob)
    items = parsed.get("reviews") if isinstance(parsed, dict) else parsed
    if not isinstance(items, list):
        raise RuntimeError(f"Unexpected JSON structure: {parsed}")
    return items


def filter_reviews(
    candidates: list[dict[str, str]],
    history: list[str],
) -> list[dict[str, str]]:
    """Keep only clean, non-duplicate reviews."""
    accepted: list[dict[str, str]] = []
    seen_pool = list(history)

    for item in candidates:
        if not isinstance(item, dict):
            continue
        text = " ".join(str(item.get("text", "")).strip().split())
        text = text.strip('"\'“”')
        cat = str(item.get("category", "designs")).strip().lower()
        if cat not in ALLOWED_CATEGORIES:
            cat = "designs"

        if len(text) < 18 or len(text) > 220:
            continue
        if has_banned_phrase(text):
            continue
        if is_too_similar(text, seen_pool):
            continue

        accepted.append({"text": text, "category": cat})
        seen_pool.append(text)

    return accepted


def main() -> int:
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        print("Error: GEMINI_API_KEY environment variable is missing.", file=sys.stderr)
        return 1

    history = load_history()
    prompt = build_prompt(history, TARGET_COUNT + 6)
    raw_items = call_gemini(api_key, prompt)
    fresh = filter_reviews(raw_items, history)[:TARGET_COUNT]

    if len(fresh) < 10:
        print(f"Error: Only {len(fresh)} usable reviews generated; keeping existing reviews.json.", file=sys.stderr)
        return 1

    output = {
        "updated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "reviews": fresh,
    }
    REVIEWS_FILE.write_text(
        json.dumps(output, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    updated_history = (history + [r["text"] for r in fresh])[-MAX_HISTORY:]
    HISTORY_FILE.write_text(
        json.dumps(updated_history, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    print(f"Generated {len(fresh)} fresh reviews.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
