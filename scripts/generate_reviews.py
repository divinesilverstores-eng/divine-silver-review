"""Generate fresh, universal showroom reviews for Divine Silver Jewel using Gemini API."""

from __future__ import annotations

import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
REVIEWS_FILE = ROOT_DIR / "reviews.json"
HISTORY_FILE = ROOT_DIR / "reviews_history.json"

ALLOWED_CATEGORIES = ("designs", "quality", "gifting", "service")
TARGET_COUNT = int(os.environ.get("REVIEW_COUNT", "20"))
MAX_HISTORY = 45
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

# Block robotic AI buzzwords AND all specific jewellery/non-jewellery item names
# so every review stays 100% universal for any customer visiting the showroom.
BANNED_WORDS_OR_PHRASES = (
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
    "kitchen work",
    "rough spots",
    "rough use",
    "on their scale",
    "looked decent",
    "ring",
    "rings",
    "bracelet",
    "bracelets",
    "kada",
    "kadli",
    "najariya",
    "stud",
    "studs",
    "earring",
    "earrings",
    "chain",
    "chains",
    "toe ring",
    "toe rings",
    "bali",
    "anklet",
    "anklets",
    "payal",
    "mangalsutra",
    "mangalsutras",
    "pendant",
    "pendants",
    "necklace",
    "necklaces",
    "bangle",
    "bangles",
    "murti",
    "idol",
    "idols",
    "statue",
    "gift article",
    "gift articles",
    "article",
    "articles",
    "showpiece",
    "utensil",
    "utensils",
    "pooja",
    "coin",
    "coins",
    "rattle",
    "baby shower",
)

BANNED_PATTERN = re.compile(
    r"\b(?:" + "|".join(re.escape(w) for w in BANNED_WORDS_OR_PHRASES) + r")\b",
    flags=re.IGNORECASE,
)


STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "both", "but", "by", "for",
    "from", "great", "good", "here", "i", "in", "is", "it", "its", "my",
    "nice", "of", "on", "or", "our", "really", "so", "that", "the", "their",
    "there", "they", "this", "to", "very", "was", "were", "with", "you", "your",
}


def normalize_text(text: str) -> str:
    """Normalize text for duplicate and similarity checks."""
    return re.sub(r"[^a-z0-9\s]", "", text.lower()).strip()


def is_too_similar(candidate: str, existing_list: list[str], threshold: float = 0.85) -> bool:
    """Return True if candidate is an exact duplicate or nearly identical clone."""
    norm_cand = normalize_text(candidate)
    if not norm_cand:
        return True
    cand_words = set(norm_cand.split()) - STOP_WORDS
    if len(cand_words) < 3:
        return True

    for old in existing_list:
        norm_old = normalize_text(old)
        if norm_cand == norm_old:
            return True
        old_words = set(norm_old.split()) - STOP_WORDS
        if not old_words:
            continue
        overlap = len(cand_words & old_words) / max(len(cand_words), len(old_words))
        if overlap >= threshold:
            return True
    return False


def has_banned_phrase(text: str) -> bool:
    """Reject robotic AI clichés, hashtags, and specific item names."""
    if "#" in text:
        return True
    return bool(BANNED_PATTERN.search(text))


def load_history() -> list[str]:
    """Load the most recent generated review texts so new runs avoid repeating them."""
    if not HISTORY_FILE.exists():
        return []
    try:
        data = json.loads(HISTORY_FILE.read_text(encoding="utf-8"))
        if isinstance(data, list):
            return [str(x) for x in data if isinstance(x, str)][-MAX_HISTORY:]
    except Exception:
        pass
    return []


def build_prompt(recent_reviews: list[str], count: int) -> str:
    """Build a prompt for universal showroom reviews with NO specific product names."""
    per_cat = max(1, count // len(ALLOWED_CATEGORIES))
    avoid_block = "\n".join(f"- {r}" for r in recent_reviews[-MAX_HISTORY:]) if recent_reviews else "(none)"
    return f"""Write {count} brand-new Google review suggestions ({per_cat} per category) for a silver jewellery showroom named "Divine Silver Jewel" in Junagadh, Gujarat (India).

CRITICAL RULE — NO SPECIFIC PRODUCT NAMES:
- Do NOT mention ANY specific jewellery item! Never write words like ring, couple ring, bracelet, kada, kadli, najariya, stud, earring, chain, toe ring, bali, anklet, payal, mangalsutra, pendant, necklace, bangle, coin, murti, idol, or gift article.
- ONLY use universal terms like: "silver jewellery", "collection", "designs", "pieces", "variety", "gift", "shopping experience", "showroom", "store", "staff", "service", "price", "quality", "finishing", "packaging".

Exact style reference (match this crisp, warm, classy, universal 5-star tone — do NOT copy):
- "Beautiful silver jewellery collection with really elegant designs."
- "Excellent quality and the finishing is very neat."
- "Staff was very helpful and polite throughout."
- "Loved the designs, perfect for gifting."
- "Premium quality silver at a fair price."
- "Great collection for daily wear and special occasions."
- "Very happy with my purchase, highly recommended."
- "Friendly service and a smooth shopping experience."
- "Best place in Junagadh for silver jewellery."
- "Good variety and very reasonable prices."
- "Trustworthy shop with genuine, pure silver."
- "Great finishing and packaging, will definitely visit again."

What every review should sound like:
- Written by a happy shopper who just visited the showroom — universal enough that ANY customer can copy and post it.
- Short, warm, polite, natural, and positive (7 to 16 words).
- Mix in themes: helpful/polite staff, best collection in Junagadh (in 3-4 reviews), reasonable/fair pricing, pure silver & neat finishing, great for daily wear or gifting, and recommending to friends/family.
- Language mix: mostly clean, natural, classy English (7 to 16 words each), and 3 to 4 in very light, polite Indian Hinglish (e.g., "Collection aur staff dono bahut acche hain, price bhi reasonable hai.").
- NEVER use heavy AI cliché buzzwords: top-notch, unparalleled, exquisite, impeccable, seamless, delighted, plethora, testament, exceeded expectations, hidden gem, must-visit, look no further, craftsmanship, second to none.
- No emojis, no hashtags, no quotation marks, plain period at the end.

Generate EXACTLY {per_cat} reviews for EACH of these 4 categories:
- "designs": best collection in Junagadh, wide variety, stylish/elegant silver jewellery designs
- "quality": pure genuine silver, shiny neat finishing, trustworthy showroom
- "gifting": great designs & packaging for gifting, happy with purchase, highly recommended to others
- "service": polite/helpful staff, reasonable/fair prices, smooth & pleasant shopping experience

Do NOT repeat or closely paraphrase any of these previously used reviews:
{avoid_block}
"""


def _model_rank(model_id: str) -> tuple[int, int, int, tuple[int, ...], str]:
    """Rank Gemini models: prefer stable production models first, then flash/flash-lite, then newer version."""
    low = model_id.lower()
    is_stable = 0 if ("preview" in low or "exp" in low) else 1
    is_not_alias = 0 if "latest" in low else 1
    if "flash-lite" in low:
        tier = 3
    elif "flash" in low:
        tier = 2
    else:
        tier = 1
    nums = tuple(int(n) for n in re.findall(r"\d+", low)[:3])
    return (is_stable, is_not_alias, tier, nums, low)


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
    print(f"Discovered generateContent models: {discovered}")

    candidates: list[str] = []
    if PREFERRED_MODEL:
        candidates.append(PREFERRED_MODEL)
    for m in discovered:
        if m not in candidates:
            candidates.append(m)

    errors: list[str] = []
    for model_id in candidates[:15]:
        for attempt in range(2):
            try:
                print(f"Trying generateContent with model: {model_id} (attempt {attempt + 1})")
                return call_generate_content(api_key, model_id, prompt)
            except urllib.error.HTTPError as exc:
                detail = exc.read().decode("utf-8", errors="replace")
                errors.append(f"{model_id} (HTTP {exc.code}): {detail[:250]}")
                if exc.code in (503, 429) and attempt == 0:
                    time.sleep(3)
                    continue
                break
            except Exception as exc:
                errors.append(f"{model_id}: {exc}")
                break

    for model_id in candidates[:3]:
        try:
            print(f"Trying Interactions API with model: {model_id}")
            return call_interactions_api(api_key, model_id, prompt)
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            errors.append(f"interactions/{model_id} (HTTP {exc.code}): {detail[:250]}")
        except Exception as exc:
            errors.append(f"interactions/{model_id}: {exc}")

    raise RuntimeError("All Gemini attempts failed:\n" + "\n".join(errors))


def filter_reviews(
    candidates: list[dict[str, str]],
    history: list[str],
    target_count: int = TARGET_COUNT,
    similarity_threshold: float = 0.85,
) -> list[dict[str, str]]:
    """Keep clean, non-duplicate, universal reviews balanced across all categories."""
    by_cat: dict[str, list[dict[str, str]]] = {c: [] for c in ALLOWED_CATEGORIES}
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
        if is_too_similar(text, seen_pool, threshold=similarity_threshold):
            continue

        by_cat[cat].append({"text": text, "category": cat})
        seen_pool.append(text)

    per_cat = max(1, target_count // len(ALLOWED_CATEGORIES))
    balanced: list[dict[str, str]] = []
    leftovers: list[dict[str, str]] = []

    for cat in ALLOWED_CATEGORIES:
        balanced.extend(by_cat[cat][:per_cat])
        leftovers.extend(by_cat[cat][per_cat:])

    if len(balanced) < target_count:
        balanced.extend(leftovers[: target_count - len(balanced)])

    return balanced[:target_count]


def main() -> int:
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        print("Error: GEMINI_API_KEY environment variable is missing.", file=sys.stderr)
        return 1

    history = load_history()
    prompt = build_prompt(history, TARGET_COUNT + 12)
    raw_items = call_gemini(api_key, prompt)
    print(f"Raw items from Gemini: {len(raw_items)}")

    fresh = filter_reviews(raw_items, history, TARGET_COUNT, similarity_threshold=0.85)
    if len(fresh) < 12:
        # Fallback: check exact duplicates against history + stricter overlap only against latest 20
        fresh = filter_reviews(raw_items, history[-20:], TARGET_COUNT, similarity_threshold=0.90)

    if len(fresh) < 8:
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
