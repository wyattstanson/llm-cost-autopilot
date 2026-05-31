"""Feature extraction for prompt complexity classification.

Features are deliberately domain-agnostic: they capture structural and
lexical complexity signals that hold across coding, support, summarization,
and general Q&A — not keywords tied to one domain.

The output is a fixed-length, ordered float vector. Order is locked by
FEATURE_NAMES so the serialized model and the live extractor never drift.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass


FEATURE_NAMES: tuple[str, ...] = (
    "char_count",
    "word_count",
    "sentence_count",
    "avg_word_length",
    "avg_sentence_length",
    "lexical_diversity",      
    "char_entropy",            
    "question_count",
    "code_signal",             
    "list_signal",             
    "numeric_density",         
    "long_word_ratio",         
    "conjunction_count",     
    "imperative_signal",      
    "uppercase_ratio",         
)


_CONJUNCTIONS = re.compile(
    r"\b(and|then|also|additionally|furthermore|moreover|as well as|"
    r"after that|finally|next|plus|including)\b",
    re.IGNORECASE,
)


_IMPERATIVES = re.compile(
    r"\b(write|create|build|implement|design|generate|explain|analyze|"
    r"summarize|compare|refactor|debug|fix|optimize|translate|convert|"
    r"draft|review|evaluate|describe|list|calculate|derive|prove)\b",
    re.IGNORECASE,
)

_CODE = re.compile(
    r"(def |class |import |function |=>|;|\{|\}|\[\]|\(\)|"
    r"```|<\w+>|</\w+>|public |private |const |let |var )",
)


_LIST = re.compile(r"(^|\n)\s*(\d+[.)]|[-*])\s+", re.MULTILINE)

_WORD = re.compile(r"\b\w+\b")
_SENTENCE = re.compile(r"[.!?]+(?:\s|$)")


@dataclass(frozen=True, slots=True)
class PromptFeatures:
    """Named view of an extracted feature vector (for debugging / inspection)."""

    values: tuple[float, ...]

    def as_dict(self) -> dict[str, float]:
        return dict(zip(FEATURE_NAMES, self.values, strict=True))


def _char_entropy(text: str) -> float:
    """Shannon entropy (bits) over the character distribution."""
    if not text:
        return 0.0
    counts: dict[str, int] = {}
    for ch in text:
        counts[ch] = counts.get(ch, 0) + 1
    n = len(text)
    return -sum((c / n) * math.log2(c / n) for c in counts.values())


def extract(prompt: str) -> list[float]:
    """Extract the ordered feature vector for a single prompt.

    Pure function, no I/O. Safe to call in hot paths and in training loops.
    """
    text = prompt.strip()
    char_count = len(text)

    words = _WORD.findall(text)
    word_count = len(words)
    unique_words = len({w.lower() for w in words})

    sentences = [s for s in _SENTENCE.split(text) if s.strip()]
    sentence_count = max(1, len(sentences))

    total_word_chars = sum(len(w) for w in words)
    long_words = sum(1 for w in words if len(w) >= 8)
    digits = sum(1 for ch in text if ch.isdigit())
    uppers = sum(1 for ch in text if ch.isupper())

   
    wc = max(1, word_count)
    cc = max(1, char_count)

    values: tuple[float, ...] = (
        float(char_count),
        float(word_count),
        float(sentence_count),
        total_word_chars / wc,                       
        word_count / sentence_count,             
        unique_words / wc,                          
        _char_entropy(text),                   
        float(text.count("?")),                     
        float(bool(_CODE.search(text))),            
        float(bool(_LIST.search(text))),             
        digits / cc,                                
        long_words / wc,                            
        float(len(_CONJUNCTIONS.findall(text))),     
        float(len(_IMPERATIVES.findall(text))),    
        uppers / cc,                                 
    )
    assert len(values) == len(FEATURE_NAMES), "feature/name length mismatch"
    return list(values)


def extract_named(prompt: str) -> PromptFeatures:
    """Same as extract() but returns an inspectable named view."""
    return PromptFeatures(values=tuple(extract(prompt)))


def extract_batch(prompts: list[str]) -> list[list[float]]:
    """Vectorize a list of prompts (training / eval convenience)."""
    return [extract(p) for p in prompts]
