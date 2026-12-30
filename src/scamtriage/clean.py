"""Bring masked dataset texts and raw pasted texts into the same form."""

from __future__ import annotations

import re
import unicodedata

# The dataset hides personal details behind tags such as <PHONE_NUMBER>. A message someone pastes
# has the real number instead. Both must look alike to the model, or it would learn the tags.
LINK, PHONE, EMAIL = " linktoken ", " phonetoken ", " emailtoken "
PLACEHOLDERS = {LINK.strip(), PHONE.strip(), EMAIL.strip()}
TAGS = {"URL": LINK, "PHONE_NUMBER": PHONE, "EMAIL_ADDRESS": EMAIL, "IP_ADDRESS": LINK}

_TAG = re.compile(r"<([A-Z][A-Z_]+)>")
_EMAIL = re.compile(r"\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+", re.I)
_LINK = re.compile(
    r"(?:https?://|www\.)\S+"
    r"|\b(?:[a-z0-9-]+\.)+(?:com|net|org|info|co|uk|in|pk|ly|gd|me|top|xyz|online|site|app|link|"
    r"live|shop|club|io|us|cc|vip|icu|biz|bid|do|gl|page|dev|ws|tk|ml|ga|cf|gq)\b(?:/\S*)?",
    re.I,
)
_PHONE = re.compile(r"(?<![\w.])\+?\(?\d[\d\s().-]{7,}\d(?!\w)")
_DIGITS = re.compile(r"\d+")
_SPACE = re.compile(r"\s+")


def clean(text: str) -> str:
    """Lower case, with links, phone numbers and e-mail addresses replaced by tokens.

    Other tags are dropped: nothing in a pasted message tells the model where the dataset would
    have hidden a name or a date.
    """
    text = _TAG.sub(lambda m: TAGS.get(m[1], " "), text)
    text = unicodedata.normalize("NFKC", text)
    # Scammers break up words with invisible characters to get past filters.
    text = "".join(c for c in text if unicodedata.category(c) != "Cf")
    text = _EMAIL.sub(EMAIL, text)
    text = _LINK.sub(LINK, text)
    text = _PHONE.sub(PHONE, text)
    text = _DIGITS.sub("0", text.lower())
    return _SPACE.sub(" ", text).strip()


def skeleton(text: str) -> str:
    """Letters only, for comparing wording across copies of one message."""
    text = re.sub(r"\b(?:link|phone|email)token\b", " ", clean(text))
    return " ".join(re.sub(r"[^\w\s]|\d|_", " ", text).split())
