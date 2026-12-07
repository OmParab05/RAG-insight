"""Text normalisation shared by the evaluation metrics (SQuAD-style answer matching)."""
import re
import unicodedata

_ARTICLES = re.compile(r"\b(a|an|the)\b")


def normalize_answer(text: str) -> str:
    """Lowercase, drop all punctuation (incl. curly quotes/dashes), drop articles, collapse spaces."""
    text = text.lower()
    text = "".join(ch for ch in text if not unicodedata.category(ch).startswith("P"))
    text = _ARTICLES.sub(" ", text)
    return " ".join(text.split())


def contains_answer(context: str, answers: list[str]) -> bool:
    """True if any answer appears in the context as whole words (so 'den' never matches 'denver')."""
    ctx = f" {normalize_answer(context)} "
    for a in answers:
        norm = normalize_answer(a)
        if norm and f" {norm} " in ctx:
            return True
    return False
