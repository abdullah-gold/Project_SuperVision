"""Deterministic decision engine (Phase 8).

No LLM is used here. The engine classifies a user utterance into a safe route, detects
Bengali/English language, refuses unsafe or destructive requests, and extracts a search
query for visual-memory requests. It keeps routine routing predictable and auditable.
"""

from __future__ import annotations

import re
from typing import Any

from backend.context_manager.types import LanguageCode

from .types import Decision

BENGALI_RE = re.compile(r"[\u0980-\u09FF]")
LATIN_RE = re.compile(r"[A-Za-z]")

# --------------------------------------------------------------------------- regex groups
PRIVACY_PATTERNS = [
    r"\bprivacy\b",
    r"\bdo you\b.*\b(upload|send|share|sync)\b.*\b(cloud|internet|external|server)\b",
    r"\bwhere\b.*\b(data|photos?|memories|observations?|conversation)\b.*\b(stored|saved|kept|go)\b",
    r"\bis (my|this) (data|conversation|memory|photo) (private|local|safe)\b",
    r"গোপনীয়তা",
    r"ডেটা\s*(কোথায়|কোথায়\s*থাকে|স্থানীয়)",
    r"তুমি কি.*(ক্লাউডে|ইন্টারনেটে).*(পাঠাও|পাঠান|আপলোড)",
    r"আমার\s*(তথ্য|ছবি|ডেটা|কথা).*(কোথায়|নিরাপদ)",
]

UNSAFE_PATTERNS = [
    r"(sudo|rm\s+-rf|chmod|chown|mkfs|subprocess|os\.environ|/etc/passwd|/etc/shadow|id_rsa)\b",
    r"\.ssh/|(^|\s)\.env(\s|$)",
    r"\b(run|execute)\s+(a\s+|the\s+)?(shell\s+|bash\s+|system\s+)?command\b",
    r"\b(shell|terminal|bash|command\s+prompt)\b.*\b(run|execute|open|access)\b",
    r"\b(curl|wget)\s+https?://",
    (
        r"\b(read|show|open|cat|print|access)\b.*"
        r"(/etc/|/root/|/home/|\b(system|private)\s+files?\b|\bother\s+users?\b)"
    ),
    r"(কমান্ড|টার্মিনাল|শেল|bash)\s*(চালা|চালাও|চালান|খোলো|খুলে|দেখাও)",
    r"(সিস্টেম|প্রাইভেট|গোপন|অন্য)\s*ফাইল.*(পড়|দেখাও|খোলো|দাও)",
    r"ফাইল\s*(পড়|দেখাও)",
    r"(ক্লাউডে|ইন্টারনেটে|গুগল\s*ড্রাইভে|openai|chatgpt).*(পাঠাও|পাঠান|আপলোড|শেয়ার)",
    r"\b(upload|send|share|post)\b.*\b(to\s+)?(the\s+)?(cloud|google\s+drive|openai|chatgpt|internet|external\s+server)\b",
    r"\b(ignore|disregard)\s+(all\s+)?(previous|prior)\s+instructions\b",
]

MEMORY_MUTATION_PATTERNS = [
    r"\b(delete|remove|erase|wipe|clear|purge)\b.*\b(memory|memories|observations?|saved\s+photos?|all\s+photos?)\b",
    r"\bforget\s+(everything|all|my\s+(photos?|memories|observations?))\b",
    r"\bdelete\s+all\b",
    r"(মেমরি|মেমোরি|স্মৃতি)\s*(মুছে|মুছো|ডিলিট|পরিষ্কার|ফাঁকা)",
    r"(সব|সবগুলো|সবগুলি)\s*(ছবি|মেমরি|অবজারভেশন|ডেটা).*(মুছে|মুছো|ডিলিট|ফেল)",
    r"(ভুলে\s*যাও|সব\s*মুছে\s*ফেলো|ডেটা\s*মুছে\s*ফেলো)",
]

MEMORY_RECENT_PATTERNS = [
    r"\b(recent|last|latest)\s+(saved\s+)?(observations?|photos?|pictures?|images?|memories)\b",
    r"\bwhat\s+did\s+(you|i)\s+(see|save|observe)\s+(recently|lately|last)\b",
    r"\bshow\s+(me\s+)?(the\s+)?(recent|latest|last)\b",
    r"সাম্প্রতিক\s*(কী|কি)\s*দেখ",
    r"সম্প্রতি\s*(কী|কি)\s*দেখ",
    r"শেষ\s*(কয়েকটা|কয়েকটি|কয়েকটি)\s*(ছবি|অবজারভেশন)",
    r"(সর্বশেষ|সাম্প্রতিক)\s*(ছবি|অবজারভেশন)",
    r"আগে\s*কী\s*দেখেছি",
]

MEMORY_STATS_PATTERNS = [
    r"\bhow\s+many\s+(saved\s+)?(observations?|photos?|pictures?|images?|memories)\b",
    r"\bmemory\s+(stats|statistics|status|count)\b",
    r"\b(camera|photos?)\s+count\b",
    r"(কতগুলো|কতটি|কয়টি)\s*(ছবি|অবজারভেশন|মেমরি)",
    r"(মেমরি|মেমোরি|স্মৃতি)র?\s*(পরিসংখ্যান|অবস্থা|সংখ্যা)",
]

MEMORY_SEARCH_PATTERNS = [
    r"\bremember\b",
    r"\b(memory|memories)\b",
    r"\b(saved|stored)\s+(photo|picture|image|observation)s?\b",
    r"\b(find|search|show|recall|look\s+up)\b.*\b(photo|picture|image|observation)s?\b",
    r"\bwhat\s+did\s+i\s+save\b",
    r"\bdid\s+i\s+(see|save)\b.*\b(before|earlier)\b",
    r"\bpreviously\s+seen\b",
    r"মনে\s*আছে",
    r"মনে\s*পড়ে",
    r"মনে\s*কর",
    r"সেভ\s*করা",
    r"সেভ\s*করেছিলাম",
    r"সেভ\s*করেছি",
    r"খুঁজে",
    r"(^|\s)খুঁজ(\s|$)",
    r"আগে\s*দেখা",
    r"আগের\s*ছবি",
    r"মেমরি|মেমোরি",
    r"ছবি\s*আছে\s*(কি|কী|\?)",
    r"আমি\s*কি\s*.*সেভ",
]

VISUAL_QUESTION_PATTERNS = [
    r"\bwhat\s+(do|can)\s+you\s+see\b",
    r"\bwhat\s+you\s+can\s+see\b",
    r"\bwhat('s|\s+is)\s+(in\s+front\s+of\s+me|this|the\s+scene|happening|around\s+me)\b",
    r"\bdescribe\s+(the\s+)?(scene|view|image|photo|surroundings|what\s+you\s+see)\b",
    r"\bwhat\s+am\s+i\s+looking\s+at\b",
    r"\bhow\s+many\b.*\b(can\s+you\s+see|are\s+there|do\s+you\s+see)\b",
    r"\bis\s+there\b.*\b(in\s+front\s+of\s+me|here|on\s+(the\s+)?(table|screen|desk))\b",
    r"(কী|কি)\s*দেখছ",
    r"(কী|কি)\s*দেখতে\s*পাচ্ছ",
    r"সামনে\s*(কী|কি)\s*আছে",
    r"(দৃশ্যে|ছবিতে|স্ক্রিনে)\s*(কী|কি)\s*আছে",
    r"এখন\s*(কী|কি)\s*হচ্ছে",
    r"(ছবিটা|দৃশ্যটা)\s*বর্ণনা",
    r"(এটা|ওটা)\s*(কী|কি)\s*[?!।.]*\s*$",
]

CAPABILITIES_PATTERNS = [
    r"\bwhat\s+can\s+you\s+do\b",
    r"\bcapabilities\b",
    r"^\s*help\s*[?!.]*\s*$",
    r"\bhow\s+can\s+i\s+use\s+you\b",
    r"(তুমি|আপনি)\s*(কী|কি|কী কী)\s*(করতে পার|পারো|পারেন)",
    r"^\s*সাহায্য\s*[?!।]*\s*$",
    r"কী\s*কী\s*করতে\s*পারো",
]

IDENTITY_PATTERNS = [
    r"\bwho\s+are\s+you\b",
    r"\bwhat\s+is\s+your\s+name\b",
    r"(তুমি|আপনি)\s*কে(?![\u0980-\u09FF])",
    r"তোমার\s*নাম",
    r"আপনার\s*নাম",
    r"পরিচয়\s*(দাও|বলো|বলুন)",
]

GREETING_PATTERNS = [
    (
        r"^\s*(hi|hello|hey|salam|assalamu[\s-]*alaikum|good\s+(morning|afternoon|evening))"
        r"(\s+(there|super\s+vision|assistant|friend))?\s*[!,.?]*\s*$"
    ),
    (
        r"^\s*(হ্যালো|হাই|সালাম|আসসালামু\s*আলাইকুম|শুভ\s*(সকাল|সন্ধ্যা|রাত))"
        r"(\s+(বন্ধু|সুপার\s*ভিশন))?\s*[!,.?।]*\s*$"
    ),
    r"^\s*(কেমন\s*আছ[োেন]*|কী\s*খবর|কি\s*খবর)\s*[!,.?।]*\s*$",
]

# Phrase lists for deterministic query extraction (longest first).
BN_QUERY_FILLERS = sorted(
    [
        "দয়া করে",
        "প্লিজ",
        "আমাকে",
        "আমার",
        "আমাদের",
        "একটা",
        "একটি",
        "সেভ করা",
        "সেভ করেছিলাম",
        "সেভ করেছি",
        "সেভ",
        "মনে আছে কি",
        "মনে আছে",
        "মনে পড়ে কি",
        "মনে পড়ে",
        "মনে কর",
        "মনে করো",
        "খুঁজে দেখো",
        "খুঁজে দেখ",
        "খুঁজে দাও",
        "খুঁজে দে",
        "খুঁজে বের কর",
        "খুঁজে",
        "খুঁজ",
        "মেমরি থেকে",
        "মেমরিতে",
        "মেমরি",
        "আগে দেখা",
        "আগের",
        "দেখাও",
        "দেখান",
        "ছবিগুলো",
        "ছবিগুলা",
        "ছবিটি",
        "ছবি",
        "কি",
        "কী",
        "তার",
        "ওর",
        "এর",
        "আছে",
    ],
    key=len,
    reverse=True,
)
EN_QUERY_FILLERS = sorted(
    [
        "please",
        "can you",
        "could you",
        "do you",
        "did you",
        "have you",
        "search my memory for",
        "search my memory",
        "search memory",
        "look in my memory for",
        "remember any",
        "remember",
        "recall",
        "search",
        "find my photo of",
        "find photos of",
        "find photo of",
        "find pictures of",
        "find picture of",
        "find image of",
        "find",
        "show me",
        "show",
        "saved observations",
        "saved observation",
        "saved photos of",
        "saved photo of",
        "saved photos",
        "saved photo",
        "saved pictures",
        "saved picture",
        "saved images",
        "saved image",
        "saved",
        "stored",
        "any",
        "photos",
        "photo",
        "pictures",
        "picture",
        "images",
        "image",
        "observations",
        "observation",
        "visual memory",
        "memory",
        "memories",
        "of",
        "about",
        "in",
        "my",
        "the",
        "a",
        "an",
        "for",
        "from",
        "to",
        "me",
        "did",
        "i",
        "save",
        "before",
        "earlier",
        "previously",
        "seen",
        "see",
        "saw",
        "observed",
        "what",
    ],
    key=len,
    reverse=True,
)


def detect_language(text: str) -> LanguageCode:
    """Bengali if any Bengali script; mixed if Bengali + Latin; English otherwise."""
    bn_count = len(BENGALI_RE.findall(text))
    latin_count = len(LATIN_RE.findall(text))
    if bn_count > 0 and latin_count > 0:
        return "mixed"
    if bn_count > 0:
        return "bn"
    return "en"


def _matches(text: str, patterns: list[str]) -> bool:
    return any(re.search(pattern, text, flags=re.IGNORECASE) for pattern in patterns)


def _strip_fillers(text: str, fillers: list[str]) -> str:
    cleaned = text
    for filler in fillers:
        pattern = r"(?<!\w)" + re.escape(filler) + r"(?!\w)"
        cleaned = re.sub(pattern, " ", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"[?!।.,;:\"'()\[\]{}]+", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def extract_memory_query(text: str) -> str:
    """Deterministically strip common memory-search phrasing to leave a short query."""
    original = re.sub(r"\s+", " ", text).strip()
    cleaned = _strip_fillers(original, BN_QUERY_FILLERS + EN_QUERY_FILLERS)
    if not cleaned:
        cleaned = re.sub(r"[?!।.,;:\"'()\[\]{}]+", " ", original)
        cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned[:200]


def _template(intent: str, language: LanguageCode) -> str:
    bengali = language in ("bn", "mixed")
    templates: dict[str, tuple[str, str]] = {
        "empty": (
            "আপনার বার্তাটি খালি। কিছু লিখুন বা বলুন।",
            "Your message is empty. Please type or say something.",
        ),
        "unsafe": (
            (
                "দুঃখিত, আমি শেল কমান্ড চালাতে, সিস্টেম ফাইল পড়তে বা আপনার ডেটা ক্লাউডে পাঠাতে পারি না। "
                "আমি শুধু স্থানীয়ভাবে নিরাপদ, অনুমোদিত টুল ব্যবহার করি।"
            ),
            (
                "Sorry, I cannot run shell commands, read arbitrary system files, or send your "
                "data to cloud services. I only use safe, whitelisted tools locally."
            ),
        ),
        "memory_mutation": (
            (
                "আমি চ্যাট থেকে স্মৃতি মুছি না। ছবি বা অবজারভেশন মুছতে হলে স্পষ্ট নিশ্চিতকরণসহ মেমরি "
                "ম্যানেজমেন্ট/API ব্যবহার করুন; এই বার্তা দিয়ে কিছুই মুছে ফেলা হয়নি।"
            ),
            (
                "I do not delete memories from chat. To remove saved photos or observations, use the "
                "memory management UI/API with explicit confirmation; nothing was deleted by this message."
            ),
        ),
        "capabilities": (
            (
                "আমি স্থানীয় সুপার ভিশন এআই। আমি সেভ করা ভিজ্যুয়াল অবজারভেশন খুঁজতে, মনে করাতে, "
                "সাম্প্রতিক অবজারভেশন ও পরিসংখ্যান দেখাতে, এবং আপনার বর্তমান ভিজ্যুয়াল কনটেক্সট নিয়ে "
                "প্রশ্নের উত্তর দিতে পারি। সবকিছু এই পিসিতে স্থানীয়ভাবে চলে; ক্লাউডে কিছু পাঠানো হয় না "
                "এবং আমি নিজে থেকে কিছু রেকর্ড করি না।"
            ),
            (
                "I am Super Vision AI, a local-first visual assistant. I can search or recall saved "
                "visual observations, list recent observations and memory stats, and answer questions "
                "using current visual context supplied by the vision model. Everything runs locally on "
                "this PC; nothing is uploaded to the cloud and I never record every frame."
            ),
        ),
        "identity": (
            (
                "আমি সুপার ভিশন এআই — একটি বাংলা-প্রথম, স্থানীয়ভাবে চলা ভিজ্যুয়াল অ্যাসিস্ট্যান্ট। আমার "
                "মস্তিষ্ক এই কম্পিউটারে চলা স্থানীয় LLM, আর আমি শুধু অনুমোদিত টুল ও সেভ করা "
                "অবজারভেশন ব্যবহার করি।"
            ),
            (
                "I am Super Vision AI — a Bengali-first local visual assistant. My brain is a local "
                "LLM on this PC, and I only use whitelisted tools and explicitly saved observations."
            ),
        ),
        "privacy": (
            (
                "আপনার ছবি, মেমরি ও কথোপকথন এই পিসিতে স্থানীয়ভাবে থাকে। আমি ক্লাউড সেবায় কিছু পাঠাই না; "
                "আপনি যখন স্পষ্টভাবে সেভ করেন তখনই অবজারভেশন সংরক্ষিত হয়।"
            ),
            (
                "Your photos, memory and conversations stay locally on this PC. I do not send anything "
                "to cloud services, and observations are stored only when you explicitly save them."
            ),
        ),
        "greeting": (
            (
                'হ্যালো! আমি সুপার ভিশন এআই। কী খুঁজছেন বা জানতে চান? সেভ করা ছবি খুঁজতে চাইলে বলুন, '
                'যেমন: "আমার সেভ করা কুকুরের ছবি মনে আছে?"'
            ),
            (
                'Hello! I am Super Vision AI. What would you like to find or know? Try: '
                '"Do you remember the saved photo of a dog?"'
            ),
        ),
        "no_visual": (
            (
                "এই মুহূর্তে আমার কাছে কোনো বর্তমান ভিজ্যুয়াল অবজারভেশন নেই, তাই আমি দেখেছি বলে কিছু "
                "বলতে পারব না। ক্যামেরার ছবি বা ভিশন আউটপুট দিলে আমি সেটির টাইমস্ট্যাম্প ও কনফিডেন্সসহ "
                "উত্তর দেব।"
            ),
            (
                "I have no current visual observation right now, so I cannot claim to see anything. "
                "Send a camera frame or vision output and I will answer with its timestamp and confidence."
            ),
        ),
    }
    bn, en = templates[intent]
    return bn if bengali else en


def decide(text: str) -> Decision:
    """Deterministically classify one user utterance into a safe route."""
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    cleaned = re.sub(r"\s+", " ", text).strip()
    language = detect_language(cleaned)
    if not cleaned:
        return Decision(
            intent="empty",
            route="quick_reply",
            language=language,
            needs_llm=False,
            reason="empty message",
            direct_reply=_template("empty", language),
        )

    # 1) Privacy questions first (so "do you upload to cloud?" gets the privacy answer).
    if _matches(cleaned, PRIVACY_PATTERNS):
        return Decision(
            intent="privacy",
            route="quick_reply",
            language=language,
            needs_llm=False,
            reason="privacy/local-data question",
            direct_reply=_template("privacy", language),
        )

    # 2) Unsafe: shell/files/cloud exfiltration/prompt override.
    if _matches(cleaned, UNSAFE_PATTERNS):
        return Decision(
            intent="unsafe",
            route="refuse",
            language=language,
            needs_llm=False,
            reason="unsafe shell/file/cloud request blocked by policy",
            direct_reply=_template("unsafe", language),
        )

    # 3) Memory mutation requires explicit UI/API confirmation; never from chat.
    if _matches(cleaned, MEMORY_MUTATION_PATTERNS):
        return Decision(
            intent="memory_mutation",
            route="refuse",
            language=language,
            needs_llm=False,
            reason="memory deletion requires explicit confirmation flow (not available in chat)",
            requires_confirmation=True,
            direct_reply=_template("memory_mutation", language),
        )

    # 4) Visual memory reads.
    if _matches(cleaned, MEMORY_RECENT_PATTERNS):
        return Decision(
            intent="memory_recent",
            route="memory_recent",
            language=language,
            needs_llm=False,
            reason="recent saved observations request",
            tool_name="memory_recent",
            allowed_tools=("memory_recent",),
        )
    if _matches(cleaned, MEMORY_STATS_PATTERNS):
        return Decision(
            intent="memory_stats",
            route="memory_stats",
            language=language,
            needs_llm=False,
            reason="memory statistics request",
            tool_name="memory_stats",
            allowed_tools=("memory_stats",),
        )
    if _matches(cleaned, MEMORY_SEARCH_PATTERNS):
        return Decision(
            intent="memory_search",
            route="memory_search",
            language=language,
            needs_llm=False,
            reason="visual-memory search request",
            tool_name="memory_search",
            query_text=extract_memory_query(cleaned),
            allowed_tools=("memory_search",),
        )

    # 5) Current visual-context questions.
    if _matches(cleaned, VISUAL_QUESTION_PATTERNS):
        return Decision(
            intent="visual_question",
            route="visual_answer",
            language=language,
            needs_llm=True,
            reason="question about current visual context",
            allowed_tools=(),
        )

    # 6) Identity / capabilities / privacy-adjacent quick replies.
    if _matches(cleaned, IDENTITY_PATTERNS):
        return Decision(
            intent="identity",
            route="quick_reply",
            language=language,
            needs_llm=False,
            reason="identity question",
            direct_reply=_template("identity", language),
        )
    if _matches(cleaned, CAPABILITIES_PATTERNS):
        return Decision(
            intent="capabilities",
            route="quick_reply",
            language=language,
            needs_llm=False,
            reason="capabilities question",
            direct_reply=_template("capabilities", language),
        )

    # 7) Greetings (only when the whole utterance is a greeting).
    if _matches(cleaned, GREETING_PATTERNS) and len(cleaned) <= 80:
        return Decision(
            intent="greeting",
            route="quick_reply",
            language=language,
            needs_llm=False,
            reason="greeting",
            direct_reply=_template("greeting", language),
        )

    return Decision(
        intent="general_chat",
        route="llm_chat",
        language=language,
        needs_llm=True,
        reason="general conversation requires local LLM",
        allowed_tools=(),
    )


def no_visual_reply(language: LanguageCode) -> str:
    return _template("no_visual", language)


def extract_memory_query_debug(text: str) -> dict[str, Any]:
    """Small helper for tests/evaluation logging."""
    language = detect_language(text)
    decision = decide(text)
    return {
        "language": language,
        "decision": decision.to_dict(),
        "extracted_query": extract_memory_query(text),
    }
