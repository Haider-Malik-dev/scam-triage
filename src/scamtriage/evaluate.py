"""Cross-validation with and without copies of one message on both sides of the split."""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support
from sklearn.model_selection import GroupKFold, KFold

from scamtriage.campaigns import SIMILAR, assign
from scamtriage.data import TACTICS, TYPES
from scamtriage.model import (
    CONFIDENT,
    ENOUGH_WORDS,
    KNOWN_WORDS,
    KeywordRules,
    Triage,
    tactic_matrix,
)

FOLDS = 5
MODEL = "tf-idf + logistic regression"


def folds(frame: pd.DataFrame, how: str, count: int = FOLDS) -> Iterator[tuple]:
    """Row numbers for training and test. `campaign` keeps every campaign on one side."""
    if how == "random":
        return KFold(count, shuffle=True, random_state=0).split(frame)
    if how == "campaign":
        return GroupKFold(count, shuffle=True, random_state=0).split(
            frame, groups=frame["campaign"]
        )
    raise ValueError(f"unknown split {how!r}; use random or campaign")


def one_per_wording(frame: pd.DataFrame) -> pd.DataFrame:
    """Keep one row per wording, with the label most of its copies have."""
    common = frame.groupby("skeleton")["type"].agg(lambda part: part.mode().iloc[0])
    single = frame.drop_duplicates("skeleton").copy()
    single["type"] = single["skeleton"].map(common)
    return single.reset_index(drop=True)


def _share(flags: np.ndarray) -> float | None:
    return float(flags.mean()) if len(flags) else None


def cross_validate(frame: pd.DataFrame, how: str, tactics: bool = False) -> tuple[dict, dict]:
    """Every message is predicted once by a model that was fitted without its fold."""
    actual = frame["type"].to_numpy()
    predicted = {
        name: np.empty(len(frame), dtype=object)
        for name in ("most common type", "keyword rules", MODEL)
    }
    chance = np.zeros(len(frame))
    familiar = np.zeros(len(frame), dtype=bool)
    flags = np.zeros((len(frame), len(TACTICS)), dtype=bool)
    usual = np.zeros_like(flags)
    seen = np.zeros(len(frame), dtype=bool)
    by_fold: dict[str, list[float]] = {name: [] for name in predicted}
    for train, test in folds(frame, how):
        known, new = frame.iloc[train], frame.iloc[test]
        seen[test] = new["skeleton"].isin(set(known["skeleton"]))
        model = Triage().fit(known["clean"], known["type"], known["tactics"] if tactics else None)
        fitted = {
            "most common type": DummyClassifier().fit(known["clean"], known["type"]),
            "keyword rules": KeywordRules(),
            MODEL: model,
        }
        for name, one in fitted.items():
            predicted[name][test] = one.predict(new["clean"])
            by_fold[name].append(float(np.mean(predicted[name][test] == actual[test])))
        chance[test] = model.predict_proba(new["clean"]).max(axis=1)
        share, count = model.known_words(new["clean"])
        familiar[test] = (share >= KNOWN_WORDS) & (count >= ENOUGH_WORDS)
        if tactics:
            flags[test] = model.predict_tactics(new["clean"])
            usual[test] = tactic_matrix(known["tactics"]).mean(axis=0) >= 0.5

    summary = {
        "messages": len(frame),
        "split": how,
        "wording_seen_in_training": float(seen.mean()),
        "types": {
            name: {
                "accuracy": float(accuracy_score(actual, values.astype(str))),
                "macro_f1": float(
                    f1_score(actual, values.astype(str), average="macro", labels=TYPES)
                ),
                "accuracy_by_fold": [round(value, 4) for value in by_fold[name]],
            }
            for name, values in predicted.items()
        },
    }
    best = predicted[MODEL].astype(str)
    # The two conditions under which `check` says "Resembles" and not "Not sure".
    right, sure = best == actual, (chance >= CONFIDENT) & familiar
    precision, recall, f1, support = precision_recall_fscore_support(
        actual, best, labels=TYPES, average=None, zero_division=0
    )
    detail = {
        "per_type": {
            name: {
                "precision": float(precision[i]),
                "recall": float(recall[i]),
                "f1": float(f1[i]),
                "messages": int(support[i]),
            }
            for i, name in enumerate(TYPES)
        },
        "confident": {
            "threshold": CONFIDENT,
            "too_few_known_words": float(1 - familiar.mean()),
            "share": float(sure.mean()),
            "accuracy": _share(right[sure]),
            "accuracy_of_the_rest": _share(right[~sure]),
        },
    }
    if tactics:
        truth = tactic_matrix(frame["tactics"]).astype(bool)
        detail["tactics"] = {
            "micro_f1": float(f1_score(truth, flags, average="micro", zero_division=0)),
            "micro_f1_always_the_usual_tactics": float(
                f1_score(truth, usual, average="micro", zero_division=0)
            ),
            "f1": {
                name: float(f1_score(truth[:, i], flags[:, i], average="binary", zero_division=0))
                for i, name in enumerate(TACTICS)
            },
            "messages": {name: int(truth[:, i].sum()) for i, name in enumerate(TACTICS)},
        }
    return summary, detail


def evaluate(frame: pd.DataFrame, similar: float = SIMILAR) -> dict:
    """The same model under three splits, from the most flattering to the hardest."""
    frame = frame.assign(campaign=assign(frame["text"], similar))
    single = one_per_wording(frame)
    repeats = frame[frame.duplicated("skeleton", keep=False)]
    common = repeats.groupby("skeleton")["type"].transform(lambda part: part.mode().iloc[0])
    every, _ = cross_validate(frame, "random")
    wordings, _ = cross_validate(single, "random")
    unseen, detail = cross_validate(single, "campaign", tactics=True)
    return {
        "reports": len(frame),
        "wordings": len(single),
        "campaigns": int(frame["campaign"].nunique()),
        "largest_campaign": int(frame["campaign"].value_counts().max()),
        "same_text_same_label": _share((repeats["type"] == common).to_numpy()),
        "every_report": every,
        "one_per_wording": wordings,
        "unseen_campaigns": {**unseen, **detail},
    }
