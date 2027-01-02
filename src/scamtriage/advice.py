"""What to do next, by scam type. Written by hand, not generated."""

from __future__ import annotations

import re

from scamtriage.clean import clean

GENERAL = (
    "Do not tap the link, call the number or reply. "
    "If you already gave a password, card number or code, call your bank now."
)

BY_TYPE = {
    "banking": "Check the account in the bank's own app, or call the number printed on your card.",
    "delivery": "Look the parcel up on the courier's website using the number from the shop.",
    "government": "Type the department's address yourself and sign in there to see any message.",
    "hey mum/dad": "Call the person on the number you already have before sending anything.",
    "telecom": "Check your line in the operator's own app or in one of its shops.",
    "wrong number": "Do not answer. Friendly replies often lead to a fake investment later.",
    "spam": "Block the sender. Offers you never asked for are not worth a click.",
    "others": "Contact the company in the message through a number you looked up yourself.",
}

TACTIC_MEANING = {
    "authority": "poses as someone you obey, such as a bank or the government",
    "time/urgency": "sets a deadline so you act before you think",
    "distraction": "keeps you busy with a detail so you miss what is wrong",
    "need and greed": "offers money or something you want",
    "kindness": "asks for help",
    "herd": "says that others have already done it",
    "dishonesty": "offers something slightly wrong, so you stay quiet about it later",
}

# A code to sign in or to pay, which the other person can only get from the one who received it.
_CODE = re.compile(
    r"\b(?:otp|passcode|one[- ]time (?:password|pin|code)|0[- ]digit (?:code|pin|number)"
    r"|(?:verification|security|activation|authentication|confirmation|access|log[- ]?in"
    r"|sign[- ]?in|whatsapp|whatsapp business) (?:code|pin)|(?:share|tell) (?:this|the|your)"
    r" (?:pin )?code|sen[dt] (?:(?:you|u|me|us) )?(?:a|my|the|that|this) code"
    r"|receive (?:a |the )?code)\b"
)
CODE = (
    "Do not give the code to anyone who calls or writes for it. "
    "If you did not ask for a code, someone may be trying to get into your account."
)


def advice(kind: str, message: str = "") -> str:
    """The next step for a type of scam, and first what matters most if the message has a code."""
    code = f"{CODE} " if _CODE.search(clean(message)) else ""
    return f"{code}{BY_TYPE[kind]} {GENERAL}"
