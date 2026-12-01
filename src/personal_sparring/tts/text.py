"""Turn a chat reply into text a voice can read aloud (pure functions, S3).

Replies are written for reading: emojis, Markdown markers, bullets, links and code would be
spelled out or mispronounced. Each non-empty line becomes a sentence (a pause), numbered
markers stay as words, and the voice-turn echo ("🎙️ Te entendí: «…»") is never spoken.
"""

from __future__ import annotations

import re

TRUNCATION_NOTE = "El resto está en el mensaje de texto."
ECHO_PREFIX = "Te entendí: «"
_SENTENCE_END = ".!?…:;,"

_CODE_FENCE = re.compile(r"```.*?(?:```|$)", re.DOTALL)
_MARKDOWN_LINK = re.compile(r"\[([^\]]*)\]\([^)]*\)")
_URL = re.compile(r"(?:https?://|www\.)\S+")
_INLINE_CODE = re.compile(r"`([^`]*)`")
_EMOJI = re.compile(
    "["
    "\U0001f000-\U0001faff"  # emoticons, pictographs, flags, skin tones
    "\U00002190-\U000021ff"  # arrows
    "\U00002300-\U000023ff"  # technical symbols (⌛ ⏰)
    "\U000025a0-\U000025ff"  # geometric shapes (▶ ●)
    "\U00002600-\U000027bf"  # miscellaneous symbols and dingbats (✅ ❤ ✂)
    "\U00002b00-\U00002bff"  # stars and arrows (⭐)
    "\U0000fe00-\U0000fe0f"  # variation selectors
    "\U0000200d\U000020e3\U00003030\U0000303d"  # ZWJ, keycap, wavy dash
    "\U000e0020-\U000e007f"  # tag sequences
    "]"
)
_HEADING = re.compile(r"^#{1,6}\s*")
_QUOTE = re.compile(r"^(?:>\s*)+")
_BULLET = re.compile(r"^[-*•·+](?:\s+|$)")
_UNDERSCORE_EMPHASIS = re.compile(r"(?<!\w)_(.+?)_(?!\w)")
_WHITESPACE = re.compile(r"\s+")


def _clean_line(line: str) -> str:
    line = _EMOJI.sub(" ", line).strip()
    line = _QUOTE.sub("", line)
    line = _HEADING.sub("", line)
    line = _BULLET.sub("", line)
    for marker in ("**", "__", "~~", "*", "`"):
        line = line.replace(marker, "")
    line = _UNDERSCORE_EMPHASIS.sub(r"\1", line)
    return _WHITESPACE.sub(" ", line).strip()


def clean_for_speech(text: str) -> str:
    """Speakable version of `text`: one sentence per line, no markup, no emojis."""
    text = _CODE_FENCE.sub("\n", text)
    text = _MARKDOWN_LINK.sub(r"\1", text)
    text = _URL.sub("", text)
    text = _INLINE_CODE.sub(r"\1", text)
    sentences: list[str] = []
    for raw in text.splitlines():
        line = _clean_line(raw)
        if not line or line.startswith(ECHO_PREFIX):
            continue
        if line[-1] not in _SENTENCE_END:
            line += "."
        sentences.append(line)
    return " ".join(sentences)


def speakable_text(text: str, *, max_chars: int) -> tuple[str, bool]:
    """Cleaned text capped at `max_chars`; returns `(spoken, truncated)`.

    Over the cap, the voice reads up to the last full sentence that fits (or the last full
    word, ending in "…", when no sentence ends early enough) and then says
    `TRUNCATION_NOTE`. The complete reply always travels as text below the audio.
    """
    spoken = clean_for_speech(text)
    if len(spoken) <= max_chars:
        return spoken, False
    budget = max_chars - len(TRUNCATION_NOTE) - 1
    window = spoken[: budget + 1]
    cut = max(window.rfind(f"{mark} ") for mark in ".!?…")
    if cut >= budget // 3:
        body = spoken[: cut + 1]
    else:
        body = spoken[: budget - 1]
        space = body.rfind(" ")
        if space > 0:
            body = body[:space]
        body = body.rstrip(" ,;:") + "…"
    return f"{body} {TRUNCATION_NOTE}", True
