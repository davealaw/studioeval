"""Answer extraction and matching for the grammar benchmark.

Extraction is strict about *what* counts as the answer (the final corrected
sentence, never reasoning) and matching is forgiving about formatting that is
not part of the correction.
"""

import re
from collections.abc import Iterable

from utils.text_parsing import CODE_FENCE_RX, END_SENTINELS_RX, normalize

MARKER_RX = re.compile(r"corrected\s*:", re.I)
THINK_RX = re.compile(
    r"<\s*(think|analysis|reasoning)\b[^>]*>.*?<\s*/\s*\1\s*>", re.I | re.S
)
THINK_CLOSE_RX = re.compile(r"<\s*/\s*(?:think|analysis|reasoning)\s*>", re.I)
# LM Studio can return a thinking model's reasoning inline in the answer text,
# ended by this internal separator instead of a closing tag.
LMSTUDIO_REASONING_END_RX = re.compile(
    r"__LM_STUDIO_INTERNAL_LSEP_SYNTHETIC_REASONING_END_[0-9A-Za-z]*__"
)
# Markdown emphasis, inline code and quotes that wrap the whole answer.
WRAPPERS = ("**", "__", "*", "_", "`", '"', "'")

# Expanded forms are compared, so "does not" and "doesn't" match. Forms whose
# expansion is ambiguous ('d = had/would) are left alone.
CONTRACTIONS = [
    (r"\bcan't\b", "cannot"),
    (r"\bcan not\b", "cannot"),
    (r"\bwon't\b", "will not"),
    (r"\bshan't\b", "shall not"),
    (r"\bain't\b", "is not"),
    (r"\b(\w+)n't\b", r"\1 not"),
    (r"\bi'm\b", "i am"),
    (r"\b(you|we|they)'re\b", r"\1 are"),
    (r"\b(it|he|she|that|there|what|who|where|here)'s\b", r"\1 is"),
    (r"\b(i|you|we|they|could|should|would|might|must)'ve\b", r"\1 have"),
    (r"\b(i|you|we|they|he|she|it|that|there)'ll\b", r"\1 will"),
]


def _strip_wrappers(text: str) -> str:
    """Remove markdown or quotes that enclose the entire answer."""
    changed = True
    while changed:
        changed = False
        text = text.strip()
        for mark in WRAPPERS:
            wrapped = text.startswith(mark) and text.endswith(mark)
            if wrapped and len(text) > 2 * len(mark):
                text = text[len(mark) : -len(mark)]
                changed = True
                break
    return text


def extract_answer(text: str) -> str:
    """Return the corrected sentence from a model response.

    Reasoning blocks are discarded, the text after the last ``Corrected:`` is
    used (or the whole response if there is none), and only its first
    non-empty line is kept, so trailing explanations are ignored.
    """
    text = LMSTUDIO_REASONING_END_RX.split(text)[-1]
    text = THINK_RX.sub("", text)
    closes = list(THINK_CLOSE_RX.finditer(text))
    if closes:  # an unclosed or partially captured reasoning block
        text = text[closes[-1].end() :]
    markers = list(MARKER_RX.finditer(text))
    if markers:
        text = text[markers[-1].end() :]
    text = END_SENTINELS_RX.sub("", text).strip()
    fence = CODE_FENCE_RX.match(text)
    if fence:
        text = fence.group(1).strip()
    for line in text.splitlines():
        line = _strip_wrappers(line)
        if line:
            return line
    return ""


def normalize_answer(text: str) -> str:
    """Normalize formatting that is not part of the grammatical correction."""
    text = normalize(_strip_wrappers(text))
    text = re.sub(r"\s+", " ", text)
    for pattern, replacement in CONTRACTIONS:
        text = re.sub(pattern, replacement, text)
    # A missing final period is not a grammar error; other punctuation counts.
    return text.removesuffix(".").strip()


def is_accepted_any(answers: Iterable[str], predicted: str) -> bool:
    """True if the prediction matches any accepted answer after normalization."""
    target = normalize_answer(predicted)
    return bool(target) and any(normalize_answer(a) == target for a in answers)
