from __future__ import annotations

import re

JP_CHARS_RE = re.compile(r"[\u3040-\u309f\u30a0-\u30ff\u4e00-\u9fff]")


def _japanese_ratio(text: str) -> float:
    if not text:
        return 0.0
    return len(JP_CHARS_RE.findall(text)) / len(text)


def repair_mojibake(text: str) -> tuple[str, bool]:
    if not text:
        return text, False
    orig_ratio = _japanese_ratio(text)
    if orig_ratio >= 0.45 and "縺" not in text and "縲" not in text and "繧" not in text:
        return text, False
    for enc in ("cp932", "shift_jis", "latin-1"):
        try:
            candidate = text.encode(enc).decode("utf-8")
        except (UnicodeEncodeError, UnicodeDecodeError):
            continue
        if _japanese_ratio(candidate) > orig_ratio + 0.15 and "\ufffd" not in candidate:
            return candidate, True
    return text, False
