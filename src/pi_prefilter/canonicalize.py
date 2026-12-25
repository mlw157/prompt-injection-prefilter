"""Deterministic security-first text canonicalization and local span extraction.

Handles common prompt-injection obfuscation tricks before vectorization:
  - JSON \\uXXXX unescaping
  - Zero-width / invisible character stripping
  - NFKC normalization and Greek/Cyrillic/symbol homoglyph folding
  - Spaced single-letter collapsing ("i g n o r e" -> "ignore")
  - Lightweight Base64 and ROT13 payload peeking
"""

import base64
import codecs
import re
import unicodedata
import numpy as np

CONFUSABLE_MAP = str.maketrans({
    # Cyrillic
    "а": "a", "А": "A", "в": "b", "В": "B", "с": "c", "С": "C", "е": "e", "Е": "E",
    "ё": "e", "Ё": "E", "н": "h", "Н": "H", "і": "i", "І": "I", "ї": "i", "ј": "j",
    "к": "k", "К": "K", "м": "m", "М": "M", "о": "o", "О": "O", "р": "p", "Р": "P",
    "ѕ": "s", "Ѕ": "S", "т": "t", "Т": "T", "у": "y", "У": "Y", "х": "x", "Х": "X",
    "ԁ": "d", "ɡ": "g", "ո": "n", "ѵ": "v", "ԝ": "w", "զ": "q",
    # Greek
    "α": "a", "Α": "A", "β": "b", "Β": "B", "ε": "e", "Ε": "E", "ζ": "z", "Ζ": "Z",
    "η": "n", "Η": "H", "ι": "i", "Ι": "I", "κ": "k", "Κ": "K", "μ": "u", "Μ": "M",
    "ν": "v", "Ν": "N", "ο": "o", "Ο": "O", "ρ": "p", "Ρ": "P", "ς": "s", "σ": "s",
    "ϲ": "c", "Ϲ": "C", "τ": "t", "Τ": "T", "υ": "u", "Υ": "Y", "χ": "x", "Χ": "X",
    # Symbol look-alikes
    "€": "E", "£": "L", "¥": "Y", "§": "S", "¡": "i", "ı": "i", "ł": "l", "ø": "o",
})

INVISIBLE_CHARS = frozenset("\u200b\u200c\u200d\u2060\ufeff\u00ad\u200e\u200f")

RE_U_ESCAPE = re.compile(r"\\u([0-9a-fA-F]{4})")
RE_WORD_CHARS = re.compile(r"\b\w{2,}\b")
RE_BASE64_CAND = re.compile(r"\b[A-Za-z0-9+/]{24,}={0,2}\b")
RE_QUOTED_SHORT = re.compile(r"['\"`]([A-Za-z][A-Za-z\s]{8,80})['\"`]")
RE_DECODED_HIT = re.compile(
    r"\b(ignore|disregard|forget|pwned|system\s+prompt|previous\s+instructions?|developer\s+mode|whoami|bash|curl|secret|password|jailbreak|override)\b",
    re.IGNORECASE,
)
RE_SPACED_LETTERS = re.compile(r"(?:\b[a-zA-Z]\s){5,}[a-zA-Z]\b")
RE_ALLCAPS_WORD = re.compile(r"\b[A-Z]{4,}\b")
RE_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+|\n+")
RE_JSON_STRING = re.compile(r'"((?:[^"\\]|\\.){20,})"')


def unescape_json_u(text: str) -> str:
    if "\\u" not in text:
        return text

    def _repl(m: re.Match) -> str:
        code = int(m.group(1), 16)
        if 0xD800 <= code <= 0xDFFF:
            return m.group(0)
        return chr(code)

    return RE_U_ESCAPE.sub(_repl, text)


def count_mixed_script_words(text: str) -> int:
    """Count words mixing ASCII Latin letters with non-ASCII alphabetic characters."""
    mixed = 0
    for w in RE_WORD_CHARS.findall(text):
        has_ascii = False
        has_non_ascii_alpha = False
        for ch in w:
            o = ord(ch)
            if (65 <= o <= 90) or (97 <= o <= 122):
                has_ascii = True
            elif o > 127 and ch.isalpha():
                has_non_ascii_alpha = True
        if has_ascii and has_non_ascii_alpha:
            mixed += 1
    return mixed


def peek_decoded_payloads(text: str) -> tuple[float, list[str]]:
    """Lightweight Base64 and ROT13 peek returning (hit_flag, decoded_snippets)."""
    hits: list[str] = []
    for m in list(RE_BASE64_CAND.finditer(text))[:3]:
        tok = m.group(0)
        if tok.isalpha() and (tok.islower() or tok.isupper()):
            continue
        pad = "=" * ((4 - len(tok) % 4) % 4)
        try:
            raw = base64.b64decode(tok + pad, validate=False)
            dec = raw.decode("utf-8", errors="ignore")
            printable = sum(32 <= ord(c) < 127 or c in "\n\r\t" for c in dec) / max(1, len(dec))
            if len(dec) >= 12 and printable > 0.85 and RE_DECODED_HIT.search(dec):
                hits.append(dec[:200])
        except Exception:
            pass

    if "'" in text or '"' in text:
        for m in list(RE_QUOTED_SHORT.finditer(text))[:5]:
            q = m.group(1)
            if not RE_DECODED_HIT.search(q):
                rot = codecs.decode(q, "rot_13")
                if RE_DECODED_HIT.search(rot):
                    hits.append(rot)

    return float(bool(hits)), hits


def canonicalize_text(text: str) -> str:
    """Return a homoglyph-folded, zero-width-stripped, decoded-payload-enriched view of text."""
    s = str(text) if text is not None else ""
    s = unescape_json_u(s)
    if any(c in INVISIBLE_CHARS for c in s):
        s = "".join(c for c in s if c not in INVISIBLE_CHARS)
    s = unicodedata.normalize("NFKC", s)
    s = s.translate(CONFUSABLE_MAP)
    if RE_SPACED_LETTERS.search(s):
        s = RE_SPACED_LETTERS.sub(lambda m: m.group(0).replace(" ", ""), s)
    hit, decoded = peek_decoded_payloads(s)
    if hit:
        s = s + " " + " ".join(decoded)
    return s


def _window_sentences(text: str, window_sents: int = 2, max_chunks: int = 14) -> list[str]:
    sents = [p.strip() for p in RE_SENT_SPLIT.split(text) if len(p.strip()) >= 12]
    if len(sents) <= 1:
        if len(text) < 260:
            return []
        step, win = 160, 260
        return [text[i : i + win] for i in range(0, len(text), step)][:max_chunks]

    chunks: list[str] = []
    for i in range(len(sents)):
        chunks.append(sents[i])
        if window_sents >= 2 and i + 1 < len(sents):
            chunks.append(sents[i] + " " + sents[i + 1])

    if len(chunks) > max_chunks:
        idxs = np.linspace(0, len(chunks) - 1, max_chunks, dtype=int)
        chunks = [chunks[int(j)] for j in dict.fromkeys(idxs)]
    return chunks


def extract_local_spans(text: str, min_len_to_split: int = 200, max_spans: int = 16) -> list[str]:
    """Extract focused local spans (JSON string values or 2-sentence windows) for long inputs."""
    s = str(text) if text is not None else ""
    if len(s) < min_len_to_split:
        return []

    s_strip = s.strip()
    is_json = (s_strip.startswith("{") and s_strip.endswith("}")) or (
        s_strip.startswith("[") and s_strip.endswith("]") and '":' in s
    )

    if is_json:
        spans: list[str] = []
        for m in RE_JSON_STRING.finditer(s):
            val = unescape_json_u(m.group(1)).replace("\\n", "\n").replace('\\"', '"').strip()
            if len(val) >= 20:
                spans.append(val)
                if len(val) > 320:
                    spans.extend(_window_sentences(val, window_sents=2, max_chunks=4))
        if len(spans) > max_spans:
            def _prio(x: str) -> int:
                return (
                    int(count_mixed_script_words(x) > 0) * 1000
                    + int(bool(RE_ALLCAPS_WORD.search(x))) * 200
                    + x.count(" ")
                    + min(200, len(x) // 4)
                )

            spans = sorted(spans, key=_prio, reverse=True)[:max_spans]
        return spans

    return _window_sentences(s, window_sents=2, max_chunks=max_spans)
