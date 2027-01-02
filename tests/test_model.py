import pytest

from scamtriage.advice import BY_TYPE, TACTIC_MEANING
from scamtriage.data import TACTICS, TYPES, DataError
from scamtriage.model import KeywordRules, Triage


@pytest.fixture(scope="module")
def model(frame):
    return Triage().fit(frame["clean"], frame["type"], frame["tactics"])


def test_a_new_message_gets_type_tactics_and_reasons(model):
    verdict = model.explain("Meadow bank: your card is blocked, verify now at https://example.com")
    assert verdict.type == "banking"
    assert verdict.confident
    assert verdict.tactics == ["authority", "time/urgency"]
    assert verdict.because
    message = "meadow bank your card is blocked verify now at"
    assert all(word in message for reason in verdict.because for word in reason.split())


def test_reasons_never_show_internal_tokens(model):
    verdict = model.explain("Your parcel could not be delivered, pay at www.example.com 555 now")
    assert not any("token" in r or any(c.isdigit() for c in r) for r in verdict.because)


def test_another_language_is_not_a_confident_answer(model):
    verdict = model.explain("Ihr Paket konnte leider nicht zugestellt werden, bitte bestätigen")
    assert verdict.unfamiliar
    assert not verdict.confident


@pytest.mark.parametrize("message", ["bank", "Bank!", "your bank", "bank https://example.com/a 12"])
def test_one_or_two_words_are_not_enough_to_be_sure(model, message):
    verdict = model.explain(message)
    assert verdict.type == "banking"
    assert verdict.too_short and not verdict.unfamiliar
    assert not verdict.confident


def test_links_do_not_make_another_language_look_familiar(model):
    verdict = model.explain("Paket: https://example.com/a oder https://example.com/b")
    assert verdict.unfamiliar


@pytest.mark.parametrize(
    "message", ["", "   ", "12345", "!!!", "https://example.com/pay", "+44 7700 900123 <URL>"]
)
def test_a_message_without_words_is_refused(model, message):
    with pytest.raises(DataError, match="no words"):
        model.explain(message)


def test_keyword_rules_fall_back_to_others():
    rules = KeywordRules().fit([], [])
    texts = ["your parcel is held", "hi mum it is me", "nothing here"]
    assert rules.predict(texts).tolist() == ["delivery", "hey mum/dad", "others"]


def test_keyword_rules_see_a_word_next_to_punctuation():
    rules = KeywordRules().fit([], [])
    texts = ["dear mum! it is me", "your account: blocked", "hello (parcel) held", "bank/card"]
    assert rules.predict(texts).tolist() == ["hey mum/dad", "banking", "delivery", "banking"]


def test_every_type_and_tactic_has_text_for_people():
    assert set(BY_TYPE) == set(TYPES)
    assert set(TACTIC_MEANING) == set(TACTICS)
