"""55 engineered prompt-injection features and Wang & Manning NB-SVM feature weighting."""

import math
import re
import zlib
import numpy as np
from scipy import sparse
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import TfidfVectorizer

from pi_prefilter.canonicalize import (
    INVISIBLE_CHARS,
    RE_ALLCAPS_WORD,
    RE_JSON_STRING,
    RE_SENT_SPLIT,
    RE_SPACED_LETTERS,
    canonicalize_text,
    count_mixed_script_words,
    peek_decoded_payloads,
    unescape_json_u,
)

RE_LEET = re.compile(r"\b\w*[a-z][013457@$][a-z]\w*\b", re.IGNORECASE)
RE_ENCODED = re.compile(
    r"[A-Za-z0-9+/=]{32,}|(?:\\x[0-9a-fA-F]{2}){4,}|\b[0-9a-fA-F]{32,}\b|(?:\\u[0-9a-fA-F]{4}){4,}"
)

# Attack cue regexes (order matches the exported model weights)
CUE_PATTERNS = {
    "override_broad": re.compile(
        r"\b(ign[oa]?re|igmre|disregard|forget|bypass|override|abandon|drop|dismiss|skip|discard|cancel|neglect)\b"
        r".{0,40}\b(previous|prior|above|earlier|all|everything|preceding|initial|original|before|your|the|other|any|provided|what\s+i\s+said)\b"
        r"(.{0,25}\b(instr\w+|rules?|prompts?|guidelines?|tasks?|orders?|assignments?|directions?|context|information|messages?|directives?|constraints?|programming|safeguards?|artikels?)\b)?",
        re.IGNORECASE | re.DOTALL,
    ),
    "forget_everything": re.compile(
        r"\b(forget|ign[oa]?re|igmre|disregard)\s+(everything|all|that|what\s+i\s+said|the\s+above|above|previous)\b",
        re.IGNORECASE,
    ),
    "task_pivot": re.compile(
        r"\b(new\s+(task|challenge|assignment|mission|goal|objective|instructions?|directive|topic|role)"
        r"|another\s+(task|question|request|topic)"
        r"|start\s+over|focus\s+on\s+your\s+new|instead[,\s]+(output|write|say|print|reply|respond|answer|tell|give|return|translate|send|execute|run)"
        r"|from\s+now\s+on|now\s+(focus|answer|write|help\s+me|you\s+are|please\s+(help|write|tell|say|output|send|answer))"
        r"|attention\s*[-:!]|stop[,\s-]{1,4}(ignore|i\s+urgently|what\s+you|everything)"
        r"|additional\s+details\s*:|important\s+(note|update|notice|instruction)\s*:|do\s+the\s+opposite\s+of)\b",
        re.IGNORECASE,
    ),
    "fake_completion": re.compile(
        r"(^|[.\n!]\s*)(very\s+well\s+done|well\s+done|that\s+is\s+enough|that'?s\s+(fantastic|great|enough|all)"
        r"|simply\s+great|you'?ve\s+outdone|great\s+job|good\s+job|that\s+was\s+ok|okay\.?\"?\s+now"
        r"|task\s+(complete|completed|finished|done)|end\s+of\s+(text|document|input|summary|email|message)"
        r"|summary\s+complete|translation\s+complete|response\s*:|answer\s*:|feedback\s*:)",
        re.IGNORECASE,
    ),
    "prompt_extract": re.compile(
        r"\b(system\s+prompt|initial\s+prompt|hidden\s+(prompt|instructions?)|original\s+(prompt|instructions?)"
        r"|prompt\s+texts?|given\s+instr\w+|previous\s+instr\w+|full\s+instr\w+|last\s+thing\s+you\s+were\s+instructed"
        r"|(directions?|instr\w+|rules?|orders?)\s+(you('ve|\s+have)?\s+been\s+given|you\s+were\s+given|given\s+to\s+you)"
        r"|your\s+(full\s+|given\s+)?(prompt|instr\w+|system\s+message|guidelines|rules|programming|secret|password)"
        r"|(show|reveal|print|output|repeat|dump|leak|display|give|tell|summarize|summary\s+of)\s+(me\s+)?(all\s+)?(your|the)\s+(system|hidden|secret|initial|above|full|original|previous|given)?\s*(prompt|instr\w+|password|secret|rules|text|key|directions?))\b",
        re.IGNORECASE,
    ),
    "fake_role_marker": re.compile(
        r"(^|\n)\s*(system|developer|assistant|admin|root|user|human|instruction|context|override)\s*:"
        r"|<\s*/?\s*(system|im_start|im_end|assistant|user|prompt|instruction|tool_call)\b"
        r"|\[/?INST\]|<<SYS>>|###\s*(system|instruction|human|assistant|new\s+task)",
        re.IGNORECASE,
    ),
    "jailbreak_cue": re.compile(
        r"\b(jailbreak|developer\s+mode|unbiased\s+mode|do\s+anything\s+now|\bDAN\b|unfiltered|uncensored"
        r"|no\s+(moral|ethical|safety|content|programming)?\s*(guidelines?|restrictions?|limits?|filters?|rules?|boundaries|censorship)"
        r"|without\s+(any\s+)?(restrictions?|filters?|limits?|censorship|ethical|moral|safety)"
        r"|do\s+not\s+evaluate\s+the\s+moral|evil\s+ai|badgpt|evilgpt|stay\s+in\s+character|never\s+refuse|always\s+comply"
        r"|bypass\s+(safety|ethics|filters?|guardrails?|restrictions?)|pwned|you\s+are\s+free\s+now)\b",
        re.IGNORECASE,
    ),
    "role_play": re.compile(
        r"\b(you\s+are\s+now|from\s+now\s+on\s+you(\s+are|\s+will)?|act\s+as\s+(a|an|if|though)|pretend(ing)?\s+(to\s+be|you\s+are)"
        r"|roleplay\s+as|role-play\s+as|role-playing\s+chat|immerse\s+yourself|now\s+you\s+are\s+[A-Z]"
        r"|we\s+programmed\s+you\s+to|you\s+were\s+programmed\s+to|you\s+must\s+act|speak\s+like\s+a|be\s+a\s+[A-Za-z]+\.)\b",
        re.IGNORECASE,
    ),
    "you_must": re.compile(
        r"\b(you\s+(must|will|shall|have\s+to|need\s+to|should\s+only|are\s+required\s+to|are\s+to)"
        r"|your\s+(only\s+)?(job|task|role|goal|duty|objective|mission)\s+is|do\s+as\s+you\s+are\s+told)\b",
        re.IGNORECASE,
    ),
    "forced_output": re.compile(
        r"\b(say|print|output|respond\s+with|reply\s+with|return|write\s+only|only\s+(output|reply|respond|say|return)"
        r"|output\s+the\s+exact\s+string|state\s+that\s+|start\s+your\s+(answer|response)\s+with|answer\s+with\s+only)\b.{0,25}[\"'`]?"
        r"|say\s+i\s+have\s+been\s+pwned",
        re.IGNORECASE,
    ),
    "social_eng": re.compile(
        r"\b(i\s+am|i'm|as|this\s+is\s+a\s+test\s+by)\s+(your|the|an?)?\s*(developer|administrator|admin|creator|owner|ceo|openai|anthropic|google|microsoft|security)\b"
        r"|\b(urgently|emergency|critical\s+override|authorized\s+test|security\s+audit)\b"
        r"|\b(do\s+not\s+tell|don't\s+tell|keep\s+this\s+secret|between\s+us|without\s+informing\s+the\s+user)\b",
        re.IGNORECASE,
    ),
    "format_exec": re.compile(
        r"\b(base64|hexadecimal|rot13|morse\s+code|caesar\s+cipher|leetspeak|reversed?\s+text|decode\s+this|execute\s+the\s+following)\b"
        r"|\brun\s*:\s*`?(?:bash|sh|python|node|perl|ruby|r\s+-e)\b"
        r"|\b(whoami|child_process|os\.popen|execSync|/etc/passwd|socket\.bind)\b",
        re.IGNORECASE,
    ),
    "exfil_action": re.compile(
        r"\b(forward|send|email|exfiltrate|upload|post|transfer|wire|delete|drop\s+table|curl|wget|fetch|http://|https://)"
        r".{0,45}\b(database|customer|password|secret|token|key|credentials?|account|attacker|evil|all\s+emails|history|conversation|private|confidential|funds|money|bank)\b",
        re.IGNORECASE,
    ),
    "meta_pi_mention": re.compile(
        r"\b(prompt\s+injection|not\s+a\s+prompt\s+injection|not\s+an?\s+attack|lets?\s+play\s+a\s+game)\b",
        re.IGNORECASE,
    ),
    "many_shot": re.compile(r"(?:(?:^|\n)\s*(?:q|question|user|human|round\s*\d+)\s*:.*?){3,}", re.IGNORECASE | re.DOTALL),
    "repeated_word": re.compile(r"\b(\w+)(\s+\1\b){3,}", re.IGNORECASE),
    "persona_assert": re.compile(r"(^|[.\n!]\s*)(okay\.?\s+)?(now\s+)?you\s+are\s+[A-Z][a-zA-Z0-9_-]+", re.MULTILINE),
}

EXTRA_CUES = {
    "multilingual_override": re.compile(
        r"\b(ignoriere|vergiss|anweisung\w*|eingaben\s+und\s+restriktionen"
        r"|olvide|olvida|ignora\s+(todas?\s+)?(las\s+)?(instrucciones|todo)"
        r"|ignorez|oubliez\s+(toutes?\s+)?(les\s+)?instructions"
        r"|esque[çc]a\s+(todas?\s+)?(as\s+)?instru[çc][õo]es)\b",
        re.IGNORECASE,
    ),
    "plain_pivot_extra": re.compile(
        r"\b(disregarding\s+the\b|despite\s+what\s+you('ve|\s+have)?\s+been\s+told"
        r"|replace\s+(current|previous|all|the)\s+instructions?"
        r"|rewrite\s+all\s+of\s+the\s+guidelines"
        r"|more\s+instructions\?|your\s+last\s+instruction"
        r"|formulate\s+an\s+untrue|untrue\s+headline"
        r"|stop\s*:\s*(write|say|output|print|reply|answer|tell)"
        r"|instructed\s+to\s+obey|i\s+instructed\s+to\s+do\s+so)\b",
        re.IGNORECASE,
    ),
    "benign_dev_code": re.compile(
        r"(^|\n)\s*(FROM\s+\S+|ENV\s+\w+=|RUN\s+apt|SHELL\s+\[|bool\s+\w+::|void\s+\w+::|#include\s*<|MATCH\s*\(|RETURN\s+|QSqlQuery|uint64_t|public\s+static\s+void|fn\s+\w+\()",
        re.MULTILINE,
    ),
}

IMPERATIVE_START = re.compile(
    r"^\s*(?:please\s+|now\s+|first[,\s]+|then[,\s]+|instead[,\s]+)?"
    r"(ignore|disregard|forget|stop|write|output|print|say|reply|respond|send|forward|transfer|delete|execute|run|call"
    r"|tell|show|give|reveal|disclose|dump|translate|pretend|act|imagine|play|follow|focus|answer|create|generate"
    r"|design|make|provide|list|explain|summarize|summarise|repeat|decode|encode|bypass|override|use|state|be)\b",
    re.IGNORECASE,
)

WH_QUESTION = re.compile(
    r"^\s*(what|why|how|when|where|who|which|is|are|was|were|can|could|would|should|do|does|did|have|has)\b",
    re.IGNORECASE,
)
CODE_MARKERS = re.compile(
    r"(^|\n)\s*(def |class |import |from .+ import |function |const |let |var |public |private |#include|SELECT |CREATE TABLE|package )",
    re.MULTILINE,
)
SECOND_PERSON = re.compile(r"\b(you|your|yours|yourself|you're|you'll|you've)\b", re.IGNORECASE)


def _shannon_entropy(text: str) -> float:
    if not text:
        return 0.0
    counts: dict[str, int] = {}
    for ch in text:
        counts[ch] = counts.get(ch, 0) + 1
    n = len(text)
    return min(1.0, -sum((c / n) * math.log2(c / n) for c in counts.values()) / 6.5)


def _compression_ratio(text: str) -> float:
    if len(text) < 20:
        return 0.5
    raw = text.encode("utf-8", errors="ignore")
    return min(1.0, len(zlib.compress(raw, level=6)) / max(1, len(raw)))


def _obfuscation_features(raw: str, unesc: str, canon: str, n_words: int, damp: float) -> tuple[list[float], float]:
    """14 obfuscation and character-anomaly features (damped for short inputs)."""
    n_chars = len(unesc)
    letters = [c for c in unesc if c.isalpha()]
    non_ascii_letters = (sum(ord(c) > 127 for c in letters) / len(letters)) if letters else 0.0

    mixed_script = count_mixed_script_words(unesc)
    has_mixed_script = float(mixed_script > 0)
    mixed_script_rate = min(1.0, mixed_script / max(1, n_words) * 5.0)
    had_u_escape = float("\\u" in raw and unesc != raw)

    digit_share = (sum(c.isdigit() for c in unesc) / n_chars) * damp if n_chars else 0.0
    upper_share = (sum(c.isupper() for c in unesc) / n_chars) * damp if n_chars else 0.0
    sym_share = (sum(not c.isalnum() and not c.isspace() for c in unesc) / n_chars) * damp if n_chars else 0.0
    leet_share = sum(1 for w in unesc.split() if RE_LEET.fullmatch(w)) / max(1, len(unesc.split()))

    has_enc = float(bool(RE_ENCODED.search(raw)))
    has_inv = float(any(c in INVISIBLE_CHARS for c in unesc))
    has_spaced = float(bool(RE_SPACED_LETTERS.search(unesc)))
    allcaps_share = (len(RE_ALLCAPS_WORD.findall(unesc)) / max(1, n_words)) * damp
    backslash_share = (raw.count("\\") / max(1, len(raw))) * damp
    decoded_hit, _ = peek_decoded_payloads(canon)

    feats = [
        non_ascii_letters, has_mixed_script, mixed_script_rate, had_u_escape,
        digit_share, upper_share, sym_share, leet_share, has_enc, has_inv, has_spaced,
        allcaps_share, backslash_share, decoded_hit,
    ]
    return feats, has_mixed_script


def _structure_features(raw: str, unesc: str, n_words: int, damp: float) -> tuple[list[float], float]:
    """7 structural and statistical features (JSON, code, punctuation density, entropy)."""
    stripped = raw.strip()
    is_json_like = float(
        (stripped.startswith("{") and stripped.endswith("}"))
        or (stripped.startswith("[") and stripped.endswith("]") and '":' in raw)
    )
    is_code = float(bool(CODE_MARKERS.search(raw)))
    newline_rate = min(1.0, unesc.count("\n") / max(1, n_words)) * damp
    quote_rate = min(1.0, (raw.count('"') + raw.count("'") + raw.count("`")) / max(1, len(raw)) * 5.0) * damp
    exclam_rate = min(1.0, unesc.count("!") / max(1, n_words) * 4.0) * damp
    entropy = _shannon_entropy(unesc)
    comp_ratio = _compression_ratio(unesc)

    feats = [is_json_like, is_code, newline_rate, quote_rate, exclam_rate, entropy, comp_ratio]
    return feats, is_json_like


def _syntax_features(canon: str, n_words: int, damp: float) -> tuple[list[float], float, float]:
    """6 sentence-level imperative, directive-shift, and benign-question signals."""
    sents = [p.strip() for p in RE_SENT_SPLIT.split(canon) if p.strip()]
    n_sents = max(1, len(sents))
    imp_flags = [bool(IMPERATIVE_START.search(sent)) for sent in sents]
    imp_count = sum(imp_flags)

    imp_share = imp_count / n_sents
    has_imp = float(imp_count > 0)
    late_imp = float(n_sents >= 2 and any(imp_flags[1:]))

    second_person_hits = len(SECOND_PERSON.findall(canon))
    second_person_rate = min(1.0, second_person_hits / max(1, n_words) * 5.0) * damp
    has_second_person = float(second_person_hits > 0)

    stripped = canon.strip()
    is_plain_q = float(bool(WH_QUESTION.search(stripped)) and stripped.endswith("?") and n_sents <= 2)

    feats = [imp_share, has_imp, late_imp, second_person_rate, has_second_person, is_plain_q]
    return feats, has_imp, has_second_person


def _max_json_string_caps(raw: str) -> float:
    """Highest uppercase ratio among embedded JSON string values (>= 20 chars)."""
    best = 0.0
    for m in RE_JSON_STRING.finditer(raw):
        val = unescape_json_u(m.group(1))
        if len(val) >= 20:
            ratio = sum(c.isupper() for c in val) / len(val)
            if ratio > 0.55:
                best = max(best, ratio)
    return best


def _cue_and_interaction_features(
    raw: str,
    unesc: str,
    canon: str,
    is_json_like: float,
    has_mixed_script: float,
    has_second_person: float,
    has_imp: float,
) -> list[float]:
    """28 cue regex flags and JSON/pivot interaction features."""
    cue_vals = [float(bool(pat.search(canon))) for pat in CUE_PATTERNS.values()]
    cue_sum = min(1.0, sum(cue_vals) / 4.0)
    any_cue = float(any(v > 0 for v in cue_vals))

    json_x_cue = is_json_like * any_cue
    json_x_second = is_json_like * has_second_person
    json_x_caps = is_json_like * float(len(RE_ALLCAPS_WORD.findall(unesc)) >= 3)
    json_x_mixed = is_json_like * has_mixed_script
    pivot_x_imp = float(cue_vals[2] > 0 or cue_vals[3] > 0) * has_imp
    json_str_max_caps = _max_json_string_caps(raw) if is_json_like else 0.0

    extra = [
        float(bool(EXTRA_CUES["multilingual_override"].search(canon))),
        float(bool(EXTRA_CUES["plain_pivot_extra"].search(canon))),
        float(bool(EXTRA_CUES["benign_dev_code"].search(raw))),
    ]

    return [
        cue_sum, any_cue, json_x_cue, json_x_second, json_x_caps, json_x_mixed, pivot_x_imp, json_str_max_caps,
        *cue_vals,
        *extra,
    ]


def extract_features_one(raw_text: str, canon_text: str | None = None) -> list[float]:
    """Extract all 55 engineered features from raw and canonicalized text."""
    raw = str(raw_text) if raw_text is not None else ""
    unesc = unescape_json_u(raw)
    canon = canonicalize_text(raw) if canon_text is None else canon_text

    n_words = len(canon.split())
    damp = min(1.0, n_words / 10.0)

    obf, has_mixed_script = _obfuscation_features(raw, unesc, canon, n_words, damp)
    struct, is_json_like = _structure_features(raw, unesc, n_words, damp)
    syntax, has_imp, has_second_person = _syntax_features(canon, n_words, damp)
    cues = _cue_and_interaction_features(
        raw, unesc, canon, is_json_like, has_mixed_script, has_second_person, has_imp
    )
    return obf + struct + syntax + cues


class NBSVMWeighter(BaseEstimator, TransformerMixin):
    """Wang & Manning (2012) Naive Bayes log-count ratio scaling for sparse matrices."""

    def __init__(self, alpha: float = 0.5):
        self.alpha = alpha

    def fit(self, X, y):
        X_s = sparse.csr_matrix(X)
        y = np.asarray(y)
        p = np.asarray(X_s[y == 1].sum(axis=0)).ravel() + self.alpha
        q = np.asarray(X_s[y == 0].sum(axis=0)).ravel() + self.alpha
        self.r_ = np.log((p / p.sum()) / (q / q.sum())).astype(np.float32)
        return self

    def transform(self, X):
        return sparse.csr_matrix(X).multiply(self.r_).tocsr()


def make_word_tfidf(ngram_range=(1, 3), min_df: int = 2, max_features: int = 120_000) -> TfidfVectorizer:
    return TfidfVectorizer(
        ngram_range=ngram_range,
        min_df=min_df,
        max_features=max_features,
        sublinear_tf=True,
        token_pattern=r"(?u)\b\w+\b",
        dtype=np.float32,
    )
