import numpy as np
import pytest

from scamtriage.campaigns import assign, summarise

POWER = "Dear consumer your electricity power will be disconnected tonight because {} not updated"
PARCEL = "Your parcel is waiting at the depot please confirm your address"


def test_small_edits_stay_in_one_campaign_and_the_largest_is_zero():
    texts = [
        PARCEL,
        POWER.format("your bill was"),
        POWER.format("last month bill was"),
        POWER.format("your bill was") + " <PHONE_NUMBER>",
    ]
    assert assign(texts).tolist() == [1, 0, 0, 0]


def test_copies_that_differ_only_in_numbers_are_one_wording():
    table = summarise(["You won $100 at www.example.com", "You won $950 at <URL>", PARCEL])
    assert table.loc[0, ["reports", "wordings"]].tolist() == [2, 1]
    assert len(table) == 2


def test_blocks_do_not_change_the_result():
    texts = [POWER.format(word) for word in ("a", "b", "c", "d")] + [PARCEL, "hello there friend"]
    np.testing.assert_array_equal(assign(texts, block=1), assign(texts, block=100))


@pytest.mark.parametrize("texts", [[], ["<URL>", "12345"]])
def test_reports_without_words(texts):
    assert len(assign(texts)) == len(texts)
