import json

import pytest

from scamtriage.campaigns import assign
from scamtriage.evaluate import cross_validate, evaluate, folds, one_per_wording


def test_campaign_split_keeps_campaigns_whole(frame):
    table = frame.assign(campaign=[i // 7 for i in range(len(frame))])
    tested = []
    for train, test in folds(table, "campaign"):
        assert not set(table["campaign"].iloc[train]) & set(table["campaign"].iloc[test])
        tested += test.tolist()
    assert sorted(tested) == list(range(len(table)))


def test_unknown_split_is_refused(frame):
    with pytest.raises(ValueError, match="random or campaign"):
        folds(frame, "time")


def test_one_row_per_wording_takes_the_majority_label(frame):
    row = frame.iloc[[0]]
    copies = row.loc[row.index.repeat(3)].reset_index(drop=True)
    copies.loc[0, "type"] = "others"
    single = one_per_wording(copies)
    assert single["type"].tolist() == [frame.iloc[0]["type"]]


def test_report_shows_the_leak_and_is_serialisable(frame):
    # With the default level every template collapses into one campaign, which leaves nothing to
    # learn from, so make campaigns from the wording instead.
    report = json.loads(json.dumps(evaluate(frame, similar=0.999), allow_nan=False))
    assert report["every_report"]["wording_seen_in_training"] > 0
    assert report["one_per_wording"]["wording_seen_in_training"] == 0
    assert report["unseen_campaigns"]["wording_seen_in_training"] == 0
    assert report["reports"] == report["every_report"]["messages"] == len(frame)
    assert (
        sum(t["messages"] for t in report["unseen_campaigns"]["per_type"].values())
        == (report["wordings"])
    )


def test_a_text_full_of_new_words_does_not_count_as_sure(frame, monkeypatch):
    usual = cross_validate(frame, "random")[1]["confident"]
    assert usual["share"] > 0
    assert usual["too_few_known_words"] == 0
    monkeypatch.setattr("scamtriage.evaluate.KNOWN_WORDS", 1.1)  # now every text is unfamiliar
    strict = cross_validate(frame, "random")[1]["confident"]
    assert (strict["share"], strict["too_few_known_words"]) == (0, 1)


def test_a_text_of_a_few_words_does_not_count_as_sure(frame, monkeypatch):
    monkeypatch.setattr("scamtriage.evaluate.ENOUGH_WORDS", 100)
    strict = cross_validate(frame, "random")[1]["confident"]
    assert (strict["share"], strict["too_few_known_words"]) == (0, 1)


def test_templates_collapse_into_three_campaigns(frame):
    assert len(set(assign(frame["text"], similar=0.3))) == 3
