"""Group reports that are copies of one message with small changes."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
from scipy.sparse import coo_array
from scipy.sparse.csgraph import connected_components
from sklearn.feature_extraction.text import TfidfVectorizer

from scamtriage.clean import skeleton

# Cosine similarity of three-word runs. At this level two texts share most of their wording.
SIMILAR = 0.6


def assign(texts: Sequence[str], similar: float = SIMILAR, block: int = 1000) -> np.ndarray:
    """A campaign number per text, starting at 0 for the largest campaign.

    Two texts are linked when their wording is close, and a campaign is everything reachable
    through such links. A sender who edits a message step by step stays in one campaign.
    """
    words = pd.Series([skeleton(t) for t in texts], dtype=object)
    unique, inverse = np.unique(words.to_numpy(dtype=str), return_inverse=True)
    if len(unique) == 0:
        return np.array([], dtype=int)
    vectorizer = TfidfVectorizer(ngram_range=(1, 3), sublinear_tf=True, token_pattern=r"\S+")
    try:
        matrix = vectorizer.fit_transform(unique).tocsr()
    except ValueError:  # nothing but links and numbers
        return np.zeros(len(words), dtype=int)
    left, right = [], []
    for start in range(0, matrix.shape[0], block):
        near = (matrix[start : start + block] @ matrix.T).tocoo()
        keep = near.data >= similar
        left.append(near.row[keep] + start)
        right.append(near.col[keep])
    left, right = np.concatenate(left), np.concatenate(right)
    size = len(unique)
    graph = coo_array((np.ones(len(left), dtype=bool), (left, right)), shape=(size, size))
    _, component = connected_components(graph, directed=False)
    labels = component[inverse]
    # Number campaigns by size so that 0 is the one most people reported.
    order = np.argsort(-np.bincount(labels), kind="stable")
    rank = np.empty_like(order)
    rank[order] = np.arange(len(order))
    return rank[labels]


def summarise(texts: Sequence[str], similar: float = SIMILAR) -> pd.DataFrame:
    """One row per campaign: reports, distinct wordings, and the most common text."""
    frame = pd.DataFrame({"text": list(texts)})
    frame["campaign"] = assign(frame["text"], similar)
    frame["wording"] = frame["text"].map(skeleton)
    grouped = frame.groupby("campaign")
    return pd.DataFrame(
        {
            "reports": grouped.size(),
            "wordings": grouped["wording"].nunique(),
            "example": grouped["text"].agg(lambda part: part.mode().iloc[0]),
        }
    ).reset_index()
