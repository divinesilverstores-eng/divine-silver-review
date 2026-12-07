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
PREFERRED_MODEL = os.environ.get("GEMINI_MODEL", "").strip()

EXCLUDED_MODEL_KEYWORDS = (
    "embedding",
    "imagen",
    "veo",
    "tts",
    "audio",
    "robotics",
    "computer-use",
    "lyria",
    "aqa",
    "live",
)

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
    """Reject overly robotic AI clichés and hashtags."""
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


def _model_rank(model_id: str) -> tuple[int, int, tuple[int, ...], str]:
    """Rank Gemini models: prefer stable flash/flash-lite and newer version numbers."""
    low = model_id.lower()
    is_stable = 0 if ("preview" in low or "exp" in low or "latest" in low) else 1
    if "flash-lite" in low:
        tier = 3
    elif "flash" in low:
        tier = 2
    else:
        tier = 1
    nums = tuple(int(n) for n in re.findall(r"\d+", low)[:3])
    return (tier, is_stable, nums, low)


def discover_generate_content_models(api_key: str) -> list[str]:
    """Query Gemini ListModels endpoint and return compatible text models in priority order."""
    url = f"https://generativelanguage.googleapis.com/v1beta/models?pageSize=100&key={api_key}"
    req = urllib.request.Request(url, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except Exception as exc:
        print(f"Warning: ListModels failed: {exc}", file=sys.stderr)
        return []

    eligible: list[str] = []
    for entry in data.get("models", []):
        name = str(entry.get("name", ""))
        methods = entry.get("supportedGenerationMethods", [])
        if "generateContent" not in methods:
            continue
        model_id = name.removeprefix("models/")
        low = model_id.lower()
        if not low.startswith("gemini"):
            continue
        if any(bad in low for bad in EXCLUDED_MODEL_KEYWORDS):
            continue
        eligible.append(model_id)

    eligible.sort(key=_model_rank, reverse=True)
    return eligible


def _parse_reviews_json(text_blob: str) -> list[dict[str, str]]:
    """Parse structured JSON text from model output."""
    cleaned = text_blob.strip()
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.IGNORECASE)
    parsed = json.loads(cleaned)
    items = parsed.get("reviews") if isinstance(parsed, dict) else parsed
    if not isinstance(items, list):
        raise RuntimeError(f"Unexpected JSON structure: {parsed}")
    return items


def call_generate_content(api_key: str, model_id: str, prompt: str) -> list[dict[str, str]]:
    """Call Gemini v1beta generateContent endpoint for a specific model."""
    url = (
        f"https://generativelanguage.googleapis.com/v1beta/models/"
        f"{model_id}:generateContent?key={api_key}"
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
    with urllib.request.urlopen(req, timeout=45) as resp:
        raw = json.loads(resp.read().decode("utf-8"))

    candidates = raw.get("candidates") or []
    if not candidates:
        raise RuntimeError(f"Empty Gemini response: {raw}")

    parts = candidates[0].get("content", {}).get("parts", [])
    text_blob = "".join(p.get("text", "") for p in parts)
    return _parse_reviews_json(text_blob)


def call_interactions_api(api_key: str, model_id: str, prompt: str) -> list[dict[str, str]]:
    """Fallback to Gemini v1beta Interactions API."""
    url = "https://generativelanguage.googleapis.com/v1beta/interactions"
    payload = {
        "model": model_id,
        "input": prompt,
        "response_format": {
            "type": "text",
            "mime_type": "application/json",
            "schema": {
                "type": "object",
                "properties": {
                    "reviews": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "text": {"type": "string"},
                                "category": {
                                    "type": "string",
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
        headers={
            "Content-Type": "application/json",
            "x-goog-api-key": api_key,
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=45) as resp:
        raw = json.loads(resp.read().decode("utf-8"))

    texts: list[str] = []
    for step in raw.get("steps", []):
        for item in step.get("content", []):
            if item.get("text"):
                texts.append(item["text"])
    for output in raw.get("outputs", []):
        if output.get("text"):
            texts.append(output["text"])

    if not texts:
        raise RuntimeError(f"Empty Interactions response: {raw}")
    return _parse_reviews_json("".join(texts))


def call_gemini(api_key: str, prompt: str) -> list[dict[str, str]]:
    """Discover available Gemini models and try generateContent, then Interactions API fallback."""
    discovered = discover_generate_content_models(api_key)
    print(f"Discovered generateContent models: {discovered[:10]}")

    candidates: list[str] = []
    if PREFERRED_MODEL:
        candidates.append(PREFERRED_MODEL)
    for m in discovered:
        if m not in candidates:
            candidates.append(m)

    errors: list[str] = []
    for model_id in candidates[:6]:
        try:
            print(f"Trying generateContent with model: {model_id}")
            return call_generate_content(api_key, model_id, prompt)
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            errors.append(f"{model_id} (HTTP {exc.code}): {detail[:300]}")
        except Exception as exc:
            errors.append(f"{model_id}: {exc}")

    for model_id in [PREFERRED_MODEL or "gemini-4.4-flash-lite", "gemini-4.4-flash-lite"]:
        try:
            print(f"Trying Interactions API with model: {model_id}")
            return call_interactions_api(api_key, model_id, prompt)
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            errors.append(f"interactions/{model_id} (HTTP {exc.code}): {detail[:300]}")
        except Exception as exc:
            errors.append(f"interactions/{model_id}: {exc}")

    raise RuntimeError("All Gemini attempts failed:\n" + "\n".join(errors))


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
