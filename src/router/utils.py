"""Shared utility functions for the router module."""
import re

CJK_RE = re.compile(r"[\u4e00-\u9fff\u3400-\u4dbf]")


def is_cjk(text: str) -> bool:
    return bool(CJK_RE.search(text))


def contains_word(text: str, cue: str) -> bool:
    """Return True if cue appears as a word-bounded or CJK-substring match in text."""
    text_lower = text.lower()
    cue_lower = cue.lower()
    if cue_lower in text_lower:
        if len(cue) <= 4 and not is_cjk(cue):
            # Short non-CJK: require word boundary
            pattern = r"(?<![a-zA-Z])" + re.escape(cue_lower) + r"(?![a-zA-Z])"
            return bool(re.search(pattern, text_lower))
        return True
    return False
