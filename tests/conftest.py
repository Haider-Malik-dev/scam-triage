"""Invented scam texts built from templates, so the tests need no download."""

import random

import pandas as pd
import pytest

from scamtriage.clean import clean, skeleton

BANKS = ["Northfield", "Harbour", "Summit", "Oakline", "Riverside", "Crown"]
THINGS = ["account", "card", "profile", "online access", "savings", "wallet"]
ENDS = ["today", "tonight", "now", "within hours", "this evening", "at once"]
TEMPLATES = {
    "banking": (
        "{a} bank: your {b} is blocked, verify {c} at <URL>",
        ("authority", "time/urgency"),
    ),
    "delivery": (
        "Your parcel from {a} could not be delivered to your {b} address, pay {c} <URL>",
        ("distraction",),
    ),
    "hey mum/dad": (
        "Hi mum my phone broke, this is my new number, {a} {b} {c} please text me <PHONE_NUMBER>",
        ("kindness",),
    ),
}


def make_rows(count: int = 60, seed: int = 0) -> list[dict]:
    rng = random.Random(seed)
    rows = []
    for kind, (template, tactics) in TEMPLATES.items():
        for _ in range(count):
            text = template.format(a=rng.choice(BANKS), b=rng.choice(THINGS), c=rng.choice(ENDS))
            rows.append({"text": text, "type": kind, "tactics": tactics})
    return rows


@pytest.fixture(scope="session")
def frame() -> pd.DataFrame:
    table = pd.DataFrame(make_rows())
    return table.assign(clean=table["text"].map(clean), skeleton=table["text"].map(skeleton))


@pytest.fixture(scope="session")
def raw_csv(tmp_path_factory):
    table = pd.DataFrame(make_rows())
    path = tmp_path_factory.mktemp("raw") / "reports.csv"
    pd.DataFrame(
        {
            "text": table["text"],
            "language": "English",
            "scam_type": table["type"],
            "lure_principles": table["tactics"].map(",".join),
        }
    ).to_csv(path, index=False)
    return path
