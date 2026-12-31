import time

import pytest

from scamtriage.clean import clean, skeleton


def test_a_pasted_message_and_its_masked_copy_look_the_same():
    pasted = "HMRC: refund due. Visit https://example.com/pay or call +44 7700 900123"
    masked = "HMRC: refund due. Visit <URL> or call <PHONE_NUMBER>"
    assert clean(pasted) == clean(masked)


@pytest.mark.parametrize(
    "link",
    [
        "https://example.com/a?b=1",
        "www.example.org",
        "bit.ly/3xAmPle",
        "royal-post.example.info/track",
        "example.com",
        "parcel-fee.sbs",
        "example.help/zz9",
        "hxxps://example[.]com/pay",
        "https[:]//pay.example[.]org",
        "example(dot)com/x",
    ],
)
def test_links_with_and_without_a_scheme(link):
    assert clean(f"pay at {link} today") == "pay at linktoken today"


def test_a_missing_space_after_a_full_stop_is_not_a_link():
    assert "linktoken" not in clean("Your account is blocked.Please update your card")
    assert "linktoken" not in clean("Pay Rs.500/month.Click on yes/no, open 9a.m./5p.m.")


def test_a_link_at_the_end_of_a_sentence_leaves_the_next_word():
    assert clean("Go to example.com.Pay now") == "go to linktoken .pay now"


@pytest.mark.parametrize("piece", ["a.", "a-", "a.b", "a@", "1(", "http:/"])
def test_a_long_message_made_to_stall_is_read_quickly(piece):
    start = time.perf_counter()
    clean(piece * 10_000)
    assert time.perf_counter() - start < 2


def test_amounts_times_and_codes_are_not_phone_numbers():
    text = clean("Pay $1,299.50 by 10:30 with code 493021")
    assert "phonetoken" not in text
    assert text == "pay $0,0.0 by 0:0 with code 0"


def test_email_wins_over_link():
    assert clean("write to help@example.com") == "write to emailtoken"


def test_unknown_tags_are_dropped():
    assert clean("Dear <NAMED_ENTITY>, on <DATE_TIME> we") == "dear , on we"


def test_invisible_characters_do_not_split_words():
    assert clean("ver\u200bify your ac\u200dcount") == "verify your account"


@pytest.mark.parametrize(
    "disguised",
    [
        "Y\u043eur b\u0430nk \u0430cc\u043eunt is bl\u043ecked",  # Cyrillic
        "Your bank acc\u03bfunt \u03b9s bl\u03bfcked",  # Greek
        "Y\u00f6ur b\u00e0nk acco\u00fcnt is bloc\u0301ked",
    ],
)
def test_letters_swapped_for_lookalikes_are_read(disguised):
    assert clean(disguised) == "your bank account is blocked"


@pytest.mark.parametrize(
    "other", ["\u0432\u0430\u0448 \u0441\u0447\u0451\u0442 SBI", "\u0622\u067e \u06a9\u0627 HBL"]
)
def test_a_message_in_another_alphabet_stays_as_it_is(other):
    assert clean(other) == other.lower()


def test_skeleton_ignores_numbers_links_and_punctuation():
    first = skeleton("Your bill of $20 is late! Pay: https://example.com/1")
    assert first == skeleton("your bill of $75.10 is late, pay <URL>")
    assert first == "your bill of is late pay"
