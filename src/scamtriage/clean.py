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
# Strangers write these messages. Each pattern starts at the start of a word and never gives back a
# part it has read, so no message can be made to take longer than its length.
_EMAIL = re.compile(r"(?<![\w.+-])[\w.+-]+@[\w-]+(?:\.[\w-]+)+", re.I)
_LINK = re.compile(
    r"(?:https?://|www\.)\S+|(?<![\w-])[a-z0-9-]++((?:\.[a-z0-9-]++)++)(?:/\S*)?", re.I
)
# fmt: off
_ENDINGS = {
    "app", "bid", "biz", "cc", "cf", "club", "co", "com", "dev", "do", "ga", "gd", "gl", "gq",
    "icu", "in", "info", "io", "link", "live", "ly", "me", "ml", "net", "online", "org",
    "page", "pk", "shop", "site", "tk", "top", "uk", "us", "vip", "ws", "xyz",
}
# fmt: on
_PHONE = re.compile(r"(?<![\w.])\+?\(?\d[\d\s().-]{7,}\d(?!\w)")
_DIGITS = re.compile(r"\d+")
_SPACE = re.compile(r"\s+")


def _link(match: re.Match) -> str:
    """The token for a link, or the words as they were if no part is a known ending."""
    if match[1] is None:
        return LINK
    if match[1].rsplit(".", 1)[1].lower() in _ENDINGS:
        return LINK
    # "example.com.Pay now" is a link and the start of a sentence.
    parts = match[0].split(".")
    for last in range(len(parts) - 1, 0, -1):
        if parts[last].lower() in _ENDINGS:
            return ".".join([LINK, *parts[last + 1 :]])
    return match[0]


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
    text = _LINK.sub(_link, text)
    text = _PHONE.sub(PHONE, text)
    text = _DIGITS.sub("0", text.lower())
    return _SPACE.sub(" ", text).strip()


def skeleton(text: str) -> str:
    """Letters only, for comparing wording across copies of one message."""
    text = re.sub(r"\b(?:link|phone|email)token\b", " ", clean(text))
    return " ".join(re.sub(r"[^\w\s]|\d|_", " ", text).split())
