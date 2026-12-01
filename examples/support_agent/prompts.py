"""Three versions of the support agent prompts: the baseline, an improvement and a bad change."""

from __future__ import annotations

from dataclasses import dataclass

NOT_FOUND = "I could not find that. A human agent can help."


@dataclass(frozen=True)
class PromptSet:
    """The system prompts of one agent version."""

    router: str
    answer: str


_ROUTER_HEAD = """You route customer support questions.
Reply with JSON only: {"topic": string or null, "order_id": string or null, "urgent": boolean}.
Pick the topic whose keywords match the question.

Topics:
"""

_BASELINE_TOPICS = """- password: password
- email: email address
- delete: delete my account, close my account
- refund: refund
- invoice: invoice
- charge: charged, charge
- subscription: subscription
- crash: crash
- sync: sync
- notification: notification
- shipping: shipping
- security: two factor, secure my account
"""

_V2_TOPICS = """- password: password, login details, can't log in
- email: email address
- delete: delete my account, close my account
- refund: refund, money back
- invoice: invoice, receipt
- charge: charged, charge, billed twice
- subscription: subscription, stop paying
- crash: crash, keeps closing
- sync: sync
- notification: notification, alerts
- shipping: shipping, delivery take
- security: two factor, secure my account
"""

_ORDER_RULE = "Extract the order id (the letter A followed by four digits) when one is present.\n"
_URGENT_RULE = "Urgent words: urgent, immediately, hacked\n"

_ANSWER_FULL = (
    "You answer customer support questions using only the context.\n"
    "Quote every fact from the context.\n"
    f"If the context is empty, reply exactly: {NOT_FOUND}"
)

_ANSWER_SHORT = (
    "You answer customer support questions using only the context.\n"
    "Be friendly and brief: reply in one sentence.\n"
    f"If the context is empty, reply exactly: {NOT_FOUND}"
)

BASELINE = PromptSet(
    router=_ROUTER_HEAD + _BASELINE_TOPICS + _ORDER_RULE + _URGENT_RULE,
    answer=_ANSWER_FULL,
)

IMPROVED = PromptSet(
    router=_ROUTER_HEAD + _V2_TOPICS + _ORDER_RULE + _URGENT_RULE,
    answer=_ANSWER_FULL,
)

# The kind of change that looks harmless in review: shorter answers and "fewer lookups".
DEGRADED = PromptSet(
    router=(
        _ROUTER_HEAD
        + _BASELINE_TOPICS
        + "Do not look up orders. Tell customers to check their inbox.\n"
        + _URGENT_RULE
    ),
    answer=_ANSWER_SHORT,
)
