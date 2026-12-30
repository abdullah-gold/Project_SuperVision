"""Small local Bengali -> English visual-object lexicon (Phase 8).

CLIP ViT-B/32's text encoder is English-only and the local 0.8B model's Bengali
translation was measured to be unreliable for several common object words (for example
কুকুর -> "cow"). This curated local lexicon gives deterministic, offline translations for
common visual objects/colors before falling back to the local LLM for other phrases.

It is intentionally small and transparent: lookups are exact after stripping common
Bengali case/clitic suffixes, and an unknown word always returns ``None`` so the caller
can fall back to the LLM or to the original query.
"""

from __future__ import annotations

import re

# Bengali surface form (without suffix) -> English visual query (CLIP-friendly noun).
BENGALI_VISUAL_LEXICON: dict[str, str] = {
    # People & animals
    "মানুষ": "person",
    "মেয়ে": "girl",
    "ছেলে": "boy",
    "মহিলা": "woman",
    "পুরুষ": "man",
    "শিশু": "child",
    "বাচ্চা": "baby",
    "কুকুর": "dog",
    "কুকুরছানা": "puppy",
    "বিড়াল": "cat",
    "বিড়ালছানা": "kitten",
    "পাখি": "bird",
    "ঘোড়া": "horse",
    "গরু": "cow",
    "ভেড়া": "sheep",
    "ছাগল": "goat",
    "হাতি": "elephant",
    "ভাল্লুক": "bear",
    "জেব্রা": "zebra",
    "জিরাফ": "giraffe",
    "ইঁদুর": "mouse",
    # Vehicles
    "সাইকেল": "bicycle",
    "বাইসাইকেল": "bicycle",
    "মোটরসাইকেল": "motorcycle",
    "গাড়ি": "car",
    "কার": "car",
    "বাস": "bus",
    "ট্রাক": "truck",
    "ট্রেন": "train",
    "বিমান": "airplane",
    "উড়োজাহাজ": "airplane",
    "নৌকা": "boat",
    "জাহাজ": "ship",
    # Furniture & household
    "চেয়ার": "chair",
    "টেবিল": "dining table",
    "খাট": "bed",
    "বিছানা": "bed",
    "সোফা": "couch",
    "ফ্রিজ": "refrigerator",
    "রেফ্রিজারেটর": "refrigerator",
    "টিভি": "tv",
    "টেলিভিশন": "tv",
    "ল্যাপটপ": "laptop",
    "কম্পিউটার": "computer",
    "ফোন": "cell phone",
    "মোবাইল": "cell phone",
    "ঘড়ি": "clock",
    # Food & drink
    "বোতল": "bottle",
    "বোতলজাত": "bottle",
    "কাপ": "cup",
    "গ্লাস": "wine glass",
    "বাটি": "bowl",
    "আপেল": "apple",
    "কলা": "banana",
    "কমলা": "orange",
    "পিজ্জা": "pizza",
    "কেক": "cake",
    "ডোনাট": "donut",
    "স্যান্ডউইচ": "sandwich",
    "গাজর": "carrot",
    "ব্রোকলি": "broccoli",
    # Objects & reading
    "বই": "book",
    "খাতা": "notebook",
    "ব্যাগ": "backpack",
    "ছাতা": "umbrella",
    "গাছ": "potted plant",
    "ফুল": "flower",
    "কাঁচি": "scissors",
    "টেডি": "teddy bear",
    "টেডিবিয়ার": "teddy bear",
    # Colors (combine with a noun, e.g. লাল গাড়ি -> red car)
    "লাল": "red",
    "নীল": "blue",
    "সবুজ": "green",
    "হলুদ": "yellow",
    "কালো": "black",
    "সাদা": "white",
    "ধূসর": "gray",
    "বেগুনি": "purple",
    "গোলাপি": "pink",
}

# Longest first so কুকুরের -> কুকুর (strip ের) and ছবিটির -> ছবি (strip টির).
_SUFFIXES = (
    "গুলোর",
    "গুলির",
    "গুলোর",
    "গুলো",
    "গুলি",
    "দের",
    "য়ের",
    "টির",
    "টার",
    "ের",
    "এর",
    "টিকে",
    "টাকে",
    "তে",
    "কে",
    "টি",
    "টা",
    "র",
)

_PUNCT_RE = re.compile(r"[?!।.,;:\"'()\[\]{}]+")
_SPACE_RE = re.compile(r"\s+")


def _lookup_token(token: str) -> str | None:
    key = token.strip()
    if not key:
        return None
    if key in BENGALI_VISUAL_LEXICON:
        return BENGALI_VISUAL_LEXICON[key]
    for suffix in _SUFFIXES:
        if key.endswith(suffix) and len(key) > len(suffix):
            lemma = key[: -len(suffix)]
            if lemma in BENGALI_VISUAL_LEXICON:
                return BENGALI_VISUAL_LEXICON[lemma]
    return None


def translate_bengali_query(query: str) -> str | None:
    """Translate a short Bengali visual query using the local lexicon.

    Returns None if any token is unknown, so callers can fall back to the LLM.
    Supports 1-3 tokens (e.g. লাল গাড়ি -> red car).
    """
    cleaned = _SPACE_RE.sub(" ", _PUNCT_RE.sub(" ", query)).strip()
    if not cleaned:
        return None
    tokens = cleaned.split()
    if not tokens or len(tokens) > 3:
        return None
    translated: list[str] = []
    for token in tokens:
        english = _lookup_token(token)
        if english is None:
            return None
        # Avoid duplicate words such as "orange orange".
        if english not in translated:
            translated.append(english)
    if not translated:
        return None
    return " ".join(translated).lower()
