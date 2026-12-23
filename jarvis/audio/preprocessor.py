"""Deterministic Hinglish, filler-word, stutter, and accent STT preprocessor.

Runs locally in <5 ms before sending transcripts to OmniRoute. Preserves the
raw transcript for HUD transparency and never fabricates intent when input is
pure conversational noise.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field


# Multi-word filler phrases (stripped before single-word fillers).
_MULTI_WORD_FILLERS = [
    r"\byou\s+know\b",
    r"\bek\s+minute\b",
    r"\bek\s+second\b",
    r"\bek\s+sec\b",
    r"\bzara\s+suno\b",
    r"\bsuno\s+na\b",
    r"\bwait\s+a\s+(?:sec|second|minute)\b",
    r"\bhold\s+on\b",
    r"\blet\s+me\s+(?:see|think)\b",
    r"\bkind\s+of\b",
    r"\bsort\s+of\b",
    r"\bto\s+be\s+honest\b",
    r"एक\s+सेकंड",
    r"एक\s+मिनट",
    r"ज़रा\s+सुनो",
    r"जरा\s+सुनो",
]

# Unambiguous single-word vocal/Hinglish fillers safe to remove anywhere.
_SAFE_FILLERS = {
    "uh",
    "uhh",
    "um",
    "umm",
    "erm",
    "er",
    "ah",
    "ahh",
    "eh",
    "hmm",
    "hm",
    "hmmm",
    "matlab",
    "arre",
    "arey",
    "yaar",
    "bhai",
    "toh",
    "actually",
    "basically",
    "literally",
}

_DEVANAGARI_FILLERS = {
    "अरे",
    "यार",
    "मतलब",
    "भाई",
    "तो",
    "हम्म",
    "उम",
    "अह",
}

# Leading-only conversational openers (kept if inside a sentence or alone).
_LEADING_FILLERS = re.compile(
    r"^(?:(?:hey|hi|hello|yo|ok|okay|alright|acha|accha|theek\s+hai|haan|han|suno|sun|listen|"
    r"so|well|right|like|अच्छा|ठीक\s+है|हाँ|हां|सुनो|हे)[,.\s]+)+",
    re.IGNORECASE,
)

# Wake-word prefix stripping if Whisper captured the trigger phrase at utterance start
# (including leading vocal fillers like "Uh, hey Jarvis, ...").
_WAKE_PREFIX = re.compile(
    r"^(?:(?:uh+|um+|erm|er|ah+|hmm+|arre|arey|yaar|bhai)[,.\s]+)*"
    r"(?:(?:hey|ok|okay|yo|hello|hi)\s+)?jarv(?:is|ish|ies|es)(?:\s+(?:please|plz|bhai|yaar))?[,:\s]+",
    re.IGNORECASE,
)

# Self-correction markers (preserve text, flag for LLM resolution).
_SELF_CORRECTION_RE = re.compile(
    r"\b(?:wait\s+no|no\s+wait|nahi\s+nahi|nahi\s+wait|mera\s+matlab|i\s+mean|"
    r"actually\s+no|sorry\s+i\s+meant|my\s+bad|scratch\s+that|instead)\b|"
    r"नहीं\s+नहीं|मेरा\s+मतलब",
    re.IGNORECASE,
)

# Phonetic/accent Whisper corrections common with Indian English / Hinglish Linux users.
_PHONETIC_FIXES: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\b(?:hyper\s*land|hiper\s*land|hypr\s+land)\b", re.IGNORECASE), "Hyprland"),
    (re.compile(r"\bway\s+land\b", re.IGNORECASE), "Wayland"),
    (re.compile(r"\bwork\s+space\b", re.IGNORECASE), "workspace"),
    (re.compile(r"\bbright\s+ness\b", re.IGNORECASE), "brightness"),
    (re.compile(r"\b(?:jar\s*vis|jarvish|jarvies|charvis)\b", re.IGNORECASE), "Jarvis"),
    (re.compile(r"\bv\s*s\s+code\b", re.IGNORECASE), "VS Code"),
    (re.compile(r"\bwi[\s-]+fi\b", re.IGNORECASE), "Wi-Fi"),
    (re.compile(r"\bc\s+p\s+u\b", re.IGNORECASE), "CPU"),
    (re.compile(r"\bg\s+p\s+u\b", re.IGNORECASE), "GPU"),
    (re.compile(r"\br\s+a\s+m\b", re.IGNORECASE), "RAM"),
    (re.compile(r"\bb\s+top\b", re.IGNORECASE), "btop"),
    (re.compile(r"\bplz+\b", re.IGNORECASE), "please"),
]

# Repeated words that might carry deliberate user intent (e.g., "volume up up").
_REPEAT_PRESERVE = {
    "up",
    "down",
    "left",
    "right",
    "next",
    "prev",
    "previous",
    "louder",
    "quieter",
    "brighter",
    "dimmer",
    "very",
    "really",
    "nahi",
}

# Compound-command indicators that disable the single-action fast path.
_COMPOUND_RE = re.compile(
    r"\b(?:and|aur|also|plus|then|phir|uske\s+baad|bhi|after\s+that|saath\s+mein)\b|[,;]",
    re.IGNORECASE,
)

# Stuttered hyphen prefix where the leading syllable matches the start of the full word:
# e.g. "o-o-open" -> "open", "th-the" -> "the", "k-karo" -> "karo", "v-v-volume" -> "volume".
_HYPHEN_STUTTER_RE = re.compile(r"\b([a-zA-Z]{1,3})(?:-\1){0,4}-([a-zA-Z]{2,})\b")

# Triple-or-more repeated letter collapse (e.g. "pleaaaase" -> "please", "noooo" -> "no").
_ELONGATED_RE = re.compile(r"([a-zA-Z])\1{2,}")

# Keep legitimate hyphenated tech terms intact.
_SAFE_HYPHEN_WORDS = {"wi-fi", "re-run", "e-mail", "co-op", "x-ray", "b-tree", "t-shirt"}

# Strip zero-width joiners/non-joiners/BOMs.
_INVISIBLE_CHARS_RE = re.compile(r"[\u200b-\u200f\ufeff]")

# Trailing polite/command particles removed only for fast-path matching.
_FAST_PATH_TAIL = re.compile(r"\s*(?:please|kar\s+do|karo|khol\s+do|open\s+karo|set\s+karo|pe\s+jao|par\s+jao|jao)\s*$", re.IGNORECASE)


@dataclass(frozen=True)
class FastPathCommand:
    """Direct local tool invocation bypassing the LLM for ultra-low latency."""

    tool_name: str
    arguments: dict[str, int | bool | str]
    confidence: float = 1.0


@dataclass
class PreprocessResult:
    raw: str
    cleaned: str
    applied_steps: list[str] = field(default_factory=list)
    has_self_correction: bool = False
    is_empty_intent: bool = False
    fast_path: FastPathCommand | None = None


class TranscriptPreprocessor:
    """Cleans Whisper/Vosk transcripts containing Hinglish, stutters, and fillers."""

    def __init__(self, *, enable_fast_path: bool = True, known_apps: set[str] | None = None) -> None:
        self.enable_fast_path = enable_fast_path
        self.known_apps = {a.lower() for a in (known_apps or {
            "terminal", "browser", "editor", "files", "music",
            "discord", "notes", "calculator", "monitor", "brave", "firefox", "kitty", "code",
        })}

    def process(self, raw_text: str) -> PreprocessResult:
        steps: list[str] = []
        text = _INVISIBLE_CHARS_RE.sub("", raw_text or "")
        text = text.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
        text = text.replace("।", ".")
        text = re.sub(r"\s+", " ", text).strip()

        if not text:
            return PreprocessResult(raw=raw_text, cleaned="", is_empty_intent=True)

        # 1. Strip wake-word prefix if STT picked up "Hey Jarvis ..."
        stripped_wake = _WAKE_PREFIX.sub("", text).strip()
        if stripped_wake and stripped_wake != text:
            text = stripped_wake
            steps.append("strip_wake_prefix")

        # 2. Collapse elongated characters ("pleaaaase" -> "please", "sunoooo" -> "suno")
        collapsed_elong = _ELONGATED_RE.sub(lambda m: m.group(1), text)
        if collapsed_elong != text:
            text = collapsed_elong
            steps.append("collapse_elongation")

        # 3. Collapse hyphenated stutters ("o-o-open" -> "open", "ch-check" -> "check")
        def _fix_stutter(match: re.Match[str]) -> str:
            whole = match.group(0)
            if whole.lower() in _SAFE_HYPHEN_WORDS:
                return whole
            prefix, rest = match.group(1), match.group(2)
            # Only collapse if the prefix actually starts the target word.
            if rest.lower().startswith(prefix.lower()):
                return rest
            return whole

        destuttered = _HYPHEN_STUTTER_RE.sub(_fix_stutter, text)
        if destuttered != text:
            text = destuttered
            steps.append("collapse_hyphen_stutter")

        # 4. Detect self-correction pivot before removing fillers.
        has_correction = bool(_SELF_CORRECTION_RE.search(text))
        if has_correction:
            steps.append("flag_self_correction")

        # 5. Strip multi-word conversational fillers (skip "i mean" when flagging corrections).
        for pattern in _MULTI_WORD_FILLERS:
            if has_correction and "i\\s+mean" in pattern:
                continue
            updated = re.sub(pattern, " ", text, flags=re.IGNORECASE)
            if updated != text:
                text = updated
                if "strip_multi_filler" not in steps:
                    steps.append("strip_multi_filler")

        # 6. Strip single-word vocal/Hinglish fillers while keeping punctuation sane.
        tokens = text.split()
        kept: list[str] = []
        removed_single = False
        for tok in tokens:
            bare = tok.strip(".,!?;:\"'()").lower()
            raw_bare = tok.strip(".,!?;:\"'()")
            if bare in _SAFE_FILLERS or raw_bare in _DEVANAGARI_FILLERS:
                removed_single = True
                continue
            # Treat standalone comma-delimited "like," as filler (heuristic).
            if bare == "like" and (tok.endswith(",") or (kept and kept[-1].endswith(","))):
                removed_single = True
                continue
            kept.append(tok)
        if removed_single:
            text = " ".join(kept)
            steps.append("strip_single_filler")

        # 7. Strip leading conversational openers ("okay so", "acha", "haan", etc.).
        text = re.sub(r"\s+", " ", text).strip(" ,;-")
        no_opener = _LEADING_FILLERS.sub("", text).strip(" ,;-")
        if no_opener and no_opener != text:
            text = no_opener
            steps.append("strip_leading_opener")

        # 8. Collapse repeated bigrams ("can you can you check" -> "can you check").
        text_bg = self._collapse_repeated_bigrams(text)
        if text_bg != text:
            text = text_bg
            steps.append("collapse_repeated_bigram")

        # 9. Collapse consecutive repeated words ("the the browser" -> "the browser").
        text_rw = self._collapse_repeated_words(text)
        if text_rw != text:
            text = text_rw
            steps.append("collapse_repeated_word")

        # 10. Normalize phonetic/accent tech terms ("hyperland" -> "Hyprland").
        for pattern, replacement in _PHONETIC_FIXES:
            updated = pattern.sub(replacement, text)
            if updated != text:
                text = updated
                if "phonetic_fix" not in steps:
                    steps.append("phonetic_fix")

        # 11. Final punctuation and spacing tidy-up.
        text = re.sub(r"\s+([.,!?;:])", r"\1", text)
        text = re.sub(r"([,;:\-])\s*([,;:\-])+", r"\1", text)
        text = re.sub(r"\s+", " ", text).strip(" ,;-")

        # Fallback: if the utterance was purely fillers (e.g., "hmm uhh yaar").
        alnum_only = re.sub(r"[\W_]+", "", text, flags=re.UNICODE)
        if not alnum_only:
            return PreprocessResult(
                raw=raw_text,
                cleaned="",
                applied_steps=steps,
                has_self_correction=has_correction,
                is_empty_intent=True,
            )

        fast_path = None
        if self.enable_fast_path and not has_correction:
            fast_path = self._match_fast_path(text)

        return PreprocessResult(
            raw=raw_text,
            cleaned=text,
            applied_steps=steps,
            has_self_correction=has_correction,
            is_empty_intent=False,
            fast_path=fast_path,
        )

    @staticmethod
    def _collapse_repeated_words(text: str) -> str:
        tokens = text.split()
        out: list[str] = []
        for tok in tokens:
            if not out:
                out.append(tok)
                continue
            prev_bare = out[-1].strip(".,!?;:").lower()
            cur_bare = tok.strip(".,!?;:").lower()
            if (
                prev_bare
                and prev_bare == cur_bare
                and prev_bare not in _REPEAT_PRESERVE
                and not cur_bare.isdigit()
            ):
                # Prefer keeping trailing punctuation from the later token.
                if tok[-1:] in ".,!?;:" and out[-1][-1:] not in ".,!?;:":
                    out[-1] = out[-1] + tok[-1]
                continue
            out.append(tok)
        return " ".join(out)

    @staticmethod
    def _collapse_repeated_bigrams(text: str) -> str:
        tokens = text.split()
        i = 0
        out: list[str] = []
        while i < len(tokens):
            if i + 3 < len(tokens):
                a1 = tokens[i].strip(".,!?;:").lower()
                a2 = tokens[i + 1].strip(".,!?;:").lower()
                b1 = tokens[i + 2].strip(".,!?;:").lower()
                b2 = tokens[i + 3].strip(".,!?;:").lower()
                if a1 == b1 and a2 == b2 and a1 not in _REPEAT_PRESERVE and a2 not in _REPEAT_PRESERVE:
                    out.extend(tokens[i : i + 2])
                    i += 4
                    continue
            out.append(tokens[i])
            i += 1
        return " ".join(out)

    def _match_fast_path(self, text: str) -> FastPathCommand | None:
        """Match unambiguous single-action English/Hinglish commands."""
        clean = text.strip().rstrip(".!?")
        if _COMPOUND_RE.search(clean):
            return None

        low = clean.lower()

        # Mute / Unmute
        if re.fullmatch(r"(?:mute|audio mute|mute audio|mute kar do|awaz band karo|sound band karo)", low):
            return FastPathCommand("set_mute", {"muted": True})
        if re.fullmatch(r"(?:unmute|audio unmute|unmute audio|unmute kar do|awaz chalu karo|sound chalu karo)", low):
            return FastPathCommand("set_mute", {"muted": False})

        # Volume set (explicit integer percent)
        if m := re.fullmatch(
            r"(?:set\s+)?(?:the\s+)?(?:volume|awaz|sound)(?:\s+(?:to|at|ko))?\s+(\d{1,3})\s*(?:%|percent)?(?:\s+(?:kar\s*do|karo|set\s*karo|please))?",
            low,
        ):
            return FastPathCommand("set_volume", {"percent": int(m.group(1))})

        # Brightness set (explicit integer percent)
        if m := re.fullmatch(
            r"(?:set\s+)?(?:the\s+)?(?:screen\s+)?brightness(?:\s+(?:to|at|ko))?\s+(\d{1,3})\s*(?:%|percent)?(?:\s+(?:kar\s*do|karo|set\s*karo|please))?",
            low,
        ):
            return FastPathCommand("set_brightness", {"percent": int(m.group(1))})

        # Workspace switch
        if m := re.fullmatch(
            r"(?:(?:switch|go|move)\s+(?:to\s+)?)?workspace\s+(\d{1,2})(?:\s+(?:pe\s+jao|par\s+jao|jao|kar\s*do|please))?",
            low,
        ):
            ws = int(m.group(1))
            if 1 <= ws <= 10:
                return FastPathCommand("switch_workspace", {"workspace": ws})

        # Open allowlisted app (English: "open terminal", Hinglish: "terminal khol do")
        if m := re.fullmatch(r"(?:open|launch|start)\s+(?:the\s+)?([a-z0-9 _-]+?)(?:\s+please)?", low):
            app = _FAST_PATH_TAIL.sub("", m.group(1)).strip()
            if app in self.known_apps:
                return FastPathCommand("launch_app", {"app": app})
        if m := re.fullmatch(r"([a-z0-9 _-]+?)\s+(?:khol\s+do|kholo|open\s+karo|chalu\s+karo)(?:\s+please)?", low):
            app = m.group(1).strip()
            if app in self.known_apps:
                return FastPathCommand("launch_app", {"app": app})

        return None
