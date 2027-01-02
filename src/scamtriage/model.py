"""Scam type and pressure tactics from the words of a message."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import FeatureUnion

from scamtriage.clean import PLACEHOLDERS, clean
from scamtriage.data import TACTICS, DataError

# Below this probability the type is shown as a guess to be checked by a person.
CONFIDENT = 0.6

# Share of a message's words the model has seen before. Under this it is probably not English.
KNOWN_WORDS = 0.5

# With fewer words than this that it knows, one word decides. "Hi" alone was a wrong number, 99%.
ENOUGH_WORDS = 3

KEYWORDS = {
    "banking": ("bank", "account", "card", "kyc", "paypal", "zelle", "sbi", "payment"),
    "delivery": ("parcel", "package", "delivery", "deliver", "usps", "courier", "shipping"),
    "government": ("tax", "refund", "hmrc", "irs", "dvla", "covid", "nhs", "fine", "toll"),
    "hey mum/dad": ("mum", "mom", "dad"),
    "telecom": ("sim", "network", "recharge", "airtel", "vodafone", "data"),
    "spam": ("offer", "sale", "discount", "loan", "win"),
}


class KeywordRules:
    """What a person would write in ten minutes: count the keywords of each type."""

    def fit(self, texts: Sequence[str], types: Sequence[str]) -> KeywordRules:
        return self

    def predict(self, texts: Sequence[str]) -> np.ndarray:
        found = []
        for text in texts:
            words = set(re.findall(r"\w+", text))
            counts = {t: len(words.intersection(keys)) for t, keys in KEYWORDS.items()}
            best = max(counts, key=counts.get)
            found.append(best if counts[best] else "others")
        return np.array(found)


def _features() -> FeatureUnion:
    return FeatureUnion(
        [
            (
                "words",
                TfidfVectorizer(
                    ngram_range=(1, 2), min_df=2, sublinear_tf=True, token_pattern=r"(?u)\b\w+\b"
                ),
            ),
            # Pieces of words survive the misspellings used to get past filters, like "A1RTEL".
            (
                "letters",
                TfidfVectorizer(
                    analyzer="char_wb", ngram_range=(3, 5), min_df=3, sublinear_tf=True
                ),
            ),
        ]
    )


@dataclass(frozen=True)
class Verdict:
    type: str
    probability: float
    tactics: list[str]
    because: list[str]
    unfamiliar: bool
    too_short: bool

    @property
    def confident(self) -> bool:
        return self.probability >= CONFIDENT and not self.unfamiliar and not self.too_short


class Triage:
    """TF-IDF features shared by a type classifier and one yes/no classifier per tactic."""

    def __init__(self, alpha: float = 0.25) -> None:
        self.alpha = alpha

    def fit(
        self, texts: Sequence[str], types: Sequence[str], tactics: Sequence[tuple] | None
    ) -> Triage:
        """Without `tactics` only the type classifier is fitted."""
        self.features_ = _features()
        matrix = self.features_.fit_transform(texts)
        # Weighting makes a rare type such as "hey mum/dad" count as much as banking.
        self.type_ = LogisticRegression(alpha=self.alpha, class_weight="balanced", max_iter=2000)
        self.type_.fit(matrix, types)
        if tactics is None:
            return self
        self.tactics_ = OneVsRestClassifier(LogisticRegression(alpha=self.alpha, max_iter=2000))
        self.tactics_.fit(matrix, tactic_matrix(tactics))
        return self

    def predict(self, texts: Sequence[str]) -> np.ndarray:
        return self.type_.predict(self.features_.transform(texts))

    def predict_proba(self, texts: Sequence[str]) -> pd.DataFrame:
        values = self.type_.predict_proba(self.features_.transform(texts))
        return pd.DataFrame(values, columns=self.type_.classes_)

    def predict_tactics(self, texts: Sequence[str]) -> np.ndarray:
        return self.tactics_.predict(self.features_.transform(texts)).astype(bool)

    def _reasons(self, row, kind: str, names: np.ndarray, most: int = 4) -> list[str]:
        """Words and word pairs that pushed the message towards its type, strongest first.

        `row` holds the word features of the message and `names` the word behind each of them.
        """
        weights = self.type_.coef_[list(self.type_.classes_).index(kind)]
        scored = sorted(
            (
                (value * weights[i], names[i])
                for i, value in zip(row.indices, row.data, strict=True)
            ),
            reverse=True,
        )
        chosen: list[str] = []
        for score, name in scored:
            repeats = any(set(name.split()) & set(other.split()) for other in chosen)
            if score <= 0 or len(chosen) == most:
                break
            has_number = any(part.isdigit() for part in name.split())
            if "token" not in name and not has_number and not repeats:
                chosen.append(name)
        return chosen

    def known_words(self, texts: Sequence[str]) -> tuple[np.ndarray, np.ndarray]:
        """Per cleaned text, the share and the number of its words seen in training. Without words
        the share is not a number."""
        words = self.features_.named_transformers["words"]
        tokenize, shares, counts = words.build_tokenizer(), [], []
        for text in texts:
            # A link or a phone number is not a word, so it cannot make a message look familiar.
            tokens = [w for w in tokenize(text) if not w.isdigit() and w not in PLACEHOLDERS]
            known = [token in words.vocabulary_ for token in tokens]
            shares.append(np.mean(known) if known else np.nan)
            counts.append(sum(known))
        return np.array(shares), np.array(counts)

    def explain(self, message: str) -> Verdict:
        verdict = self.explain_all([message])[0]
        if verdict is None:
            raise DataError("the message has no words to read")
        return verdict

    def explain_all(self, messages: Sequence[str]) -> list[Verdict | None]:
        """One verdict per message, in order, with None for a message that has no words."""
        names = self.features_.named_transformers["words"].get_feature_names_out()
        verdicts: list[Verdict | None] = [None] * len(messages)
        texts = [clean(message) for message in messages]
        shares, counts = self.known_words(texts)
        known = {i: share for i, share in enumerate(shares) if not np.isnan(share)}
        if not known:
            return verdicts
        matrix = self.features_.transform([texts[i] for i in known]).tocsr()
        chances = self.type_.predict_proba(matrix)
        flags = self.tactics_.predict(matrix)
        for row, (i, share) in enumerate(known.items()):
            kind = str(self.type_.classes_[chances[row].argmax()])
            verdicts[i] = Verdict(
                type=kind,
                probability=float(chances[row].max()),
                tactics=[name for name, flag in zip(TACTICS, flags[row], strict=True) if flag],
                because=self._reasons(matrix[[row], : len(names)], kind, names),
                unfamiliar=bool(share < KNOWN_WORDS),
                too_short=bool(counts[i] < ENOUGH_WORDS),
            )
        return verdicts


def tactic_matrix(tactics: Sequence[tuple]) -> np.ndarray:
    return np.array([[name in row for name in TACTICS] for row in tactics], dtype=int)
