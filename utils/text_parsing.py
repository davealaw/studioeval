import re
import unicodedata
from typing import Optional

# Precompiled regex for splitting off LM Studio-style control tokens
_CONTROL_SPLIT = re.compile(r"<\|")


def _marker_regex(marker: str) -> re.Pattern[str]:
    """Match a marker such as 'Answer:' case-insensitively, also when markdown
    sits before the colon ('**Answer**:')."""
    base = marker.strip()
    if base.endswith(":"):
        return re.compile(re.escape(base[:-1].rstrip()) + r"[*_\s]*:", re.I)
    return re.compile(re.escape(base), re.I)


def extract_mcq_letter(
    text: str, choices: str = "ABCD", marker: str = "Answer:"
) -> str:
    """
    Extract the MCQ letter (A-D/E) from model output.

    Reasoning is removed first. After the last marker, a line that is only a
    letter (any case, optionally wrapped in brackets, markdown or quotes), or
    that starts with a capital letter followed by a delimiter ("B) Paris"),
    wins. Otherwise the first capital letter standing alone as a word is used;
    without a marker, the last one in the text. Lowercase letters are only
    accepted on their own, so words such as "a" or "correct" never count.

    Args:
        text (str): The model output text
        choices (str): Valid choices, e.g., "ABCD" or "ABCDE"
        marker (str): The marker to look for, e.g., "Answer:"
    Returns:
        str: The extracted letter, uppercased.
             If no valid letter is found, returns an empty string.
    """
    text = strip_reasoning(text)
    letters = re.escape(choices.upper())
    standalone = re.compile(rf"(?<![\w'])([{letters}])(?![\w'])")

    markers = list(_marker_regex(marker).finditer(text))
    if markers:
        tail = _CONTROL_SPLIT.split(text[markers[-1].end() :], 1)[0]
        line = next((ln for ln in tail.splitlines() if ln.strip()), "")
        line = line.strip().strip("*_`\"' ")

        m = re.fullmatch(rf"[\(\[]?\s*([{letters}])\s*[\)\].,:;-]?", line, re.I)
        if m:
            return m.group(1).upper()
        m = re.match(rf"[\(\[]?([{letters}])(?=[\)\].,:;\s-]|$)", line)
        if m:
            return m.group(1)
        m = standalone.search(tail)
        if m:
            return m.group(1)

    matches = standalone.findall(text)
    return matches[-1] if matches else ""


def extract_letter(text: str) -> str:
    """
    Extracts a single-letter answer from model output.
    This is a generic version that defaults to choices A-D and marker 'Answer:'.
    """
    return extract_mcq_letter(text, choices="ABCD", marker="Answer:")


def extract_letter_to_e(text: str) -> str:
    """
    Extracts a single-letter answer from model output, allowing choices A-E.
    This is a generic version that defaults to choices A-E and marker 'Answer:'.
    """
    return extract_mcq_letter(text, choices="ABCDE", marker="Answer:")


def normalize(text: str) -> str:
    """
    Normalizes text by:
    - Stripping leading/trailing whitespace
    - Lowercasing
    - Replacing various punctuation with standard forms
    Args:
        text (str): The text to normalize
    Returns:
        str: The normalized text
    """
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("’", "'").replace("‘", "'")  # noqa: RUF001
    text = text.replace("“", '"').replace("”", '"')
    text = text.replace("…", "...").replace("–", "-").replace("—", "-")  # noqa: RUF001
    text = text.replace("\u00a0", " ")
    return text.strip().lower()


END_SENTINELS_RX = re.compile(
    r"(?:</s>|<\|endoftext\|>|<\|im_end\|>|<\|end\|>|<\|endofresponse\|>)\s*$", re.I
)
THINK_BLOCK_RX = re.compile(
    r"<\s*(think|analysis|reasoning)\b[^>]*>.*?<\s*/\s*\1\s*>", re.I | re.S
)
THINK_CLOSE_RX = re.compile(r"<\s*/\s*(?:think|analysis|reasoning)\s*>", re.I)
# LM Studio can return a thinking model's reasoning inline in the answer text,
# ended by this internal separator instead of a closing tag.
LMSTUDIO_REASONING_END_RX = re.compile(
    r"__LM_STUDIO_INTERNAL_LSEP_SYNTHETIC_REASONING_END_[0-9A-Za-z]*__"
)
ANSWER_RX = re.compile(
    r"^\s*<\s*(answer|final)\b[^>]*>(.*?)<\s*/\s*\1\s*>\s*$", re.I | re.S
)
CHATML_WRAP_RX = re.compile(
    r"^\s*<\|im_start\|>\s*assistant\s*(.*?)\s*<\|im_end\|>\s*$", re.I | re.S
)
CODE_FENCE_RX = re.compile(r"^\s*```[\w-]*\s*\n(.*?)\n```?\s*$", re.S)

KNOWN_OPENERS = (
    "<think",
    "<analysis",
    "<reasoning",
    "<answer",
    "<final",
    "<|im_start|>",
    "```",
    "assistant:",
    "### response:",
)


def strip_reasoning(text: str) -> str:
    """Remove a thinking model's reasoning so only the final answer remains.

    Handles LM Studio's inline reasoning separator, complete
    ``<think>``/``<analysis>``/``<reasoning>`` blocks, and an unclosed block
    whose closing tag is the only one left.
    """
    text = LMSTUDIO_REASONING_END_RX.split(text)[-1]
    text = THINK_BLOCK_RX.sub("", text)
    closes = list(THINK_CLOSE_RX.finditer(text))
    if closes:
        text = text[closes[-1].end() :]
    return text


def clean_llm_output(s: str) -> str:
    """
    Attempts to remove any text before and after the expected LLM output
    to help avoid false negative checks

    Args:
        text (str): The model output text
    Returns:
        text (str): Stripped output text
    """
    if not s:
        return s
    # Cheap trailing cleanup first
    s = END_SENTINELS_RX.sub("", s)
    head = s.lstrip()[:80].lower()
    if not any(k in head for k in KNOWN_OPENERS) and "<" not in head:
        return s.strip()

    # Targeted passes
    s = THINK_BLOCK_RX.sub("", s)

    m = ANSWER_RX.match(s)
    if m:
        s = m.group(2)

    m = CHATML_WRAP_RX.match(s)
    if m:
        s = m.group(1)

    m = CODE_FENCE_RX.match(s)
    if m:
        s = m.group(1)

    return END_SENTINELS_RX.sub("", s).strip()


# A number, allowing thousands separators ("1,250") and a leading minus that
# is not part of a subtraction ("3-2").
_NUMBER_RX = re.compile(
    r"(?:(?<![\d.])-)?(?:\d{1,3}(?:,\d{3})+(?!\d)|\d+)(?:\.\d+)?"
    r"|(?:(?<![\d.])-)?\.\d+"
)
_ANSWER_MARKER_RX = _marker_regex("Answer:")


def _to_float(number: str) -> float:
    return float(number.replace(",", ""))


def extract_numeric_answer(text: str) -> Optional[float]:
    """
    Extracts a numeric answer from model output.

    Reasoning is removed first. The first number after the last 'Answer:'
    (markdown such as '**Answer:**' and currency symbols are tolerated) is
    used; without one, the last number in the text, since worked solutions
    end with the result.

    Args:
        text (str): The model output text
    Returns:
        float or None: The extracted numeric value, or None if no numeric value is found
    """
    text = strip_reasoning(text)
    markers = list(_ANSWER_MARKER_RX.finditer(text))
    if markers:
        match = _NUMBER_RX.search(text, markers[-1].end())
        if match:
            return _to_float(match.group(0))

    numbers = _NUMBER_RX.findall(text)
    return _to_float(numbers[-1]) if numbers else None


# Only used in evaluate_gsm8k_dataset
def extract_answer_from_solution(solution_text: str) -> Optional[float]:
    """
    Extract final numeric answer after '####'.
    Args:
        solution_text (str): The solution text containing the answer
    Returns:
        float or None: The extracted numeric answer, or None if not found
    """
    match = re.search(
        r"####\s*([-+]?[0-9][0-9,]*(?:\.[0-9]+)?|[-+]?\.[0-9]+)", solution_text
    )
    return _to_float(match.group(1)) if match else None
