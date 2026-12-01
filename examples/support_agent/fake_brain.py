"""A stand-in for a real model so the example runs offline.

It reads its behaviour from the system prompt: topic keywords, the order id rule and the
answer style. Editing a prompt therefore changes what the agent does, which is what the
comparison demo needs. It is a simulation and says nothing about how a real model behaves.
"""

from __future__ import annotations

import json
import re

from langchain_core.messages import BaseMessage

from examples.support_agent.prompts import NOT_FOUND

_TOPIC_LINE = re.compile(r"^- (\w+): (.+)$", re.MULTILINE)
_URGENT_LINE = re.compile(r"^Urgent words: (.+)$", re.MULTILINE)
_ORDER_ID = re.compile(r"\bA\d{4}\b", re.IGNORECASE)


def respond(messages: list[BaseMessage]) -> str:
    """Reply to a router or an answer request."""
    system, user = str(messages[0].content), str(messages[-1].content)
    if system.startswith("You route"):
        return _route(system, user)
    return _answer(system, user)


def _route(system: str, question: str) -> str:
    text = question.lower()
    topic = None
    for name, keywords in _TOPIC_LINE.findall(system):
        if any(k.strip() in text for k in keywords.split(",")):
            topic = name
            break
    order_id = None
    if "Extract the order id" in system and (match := _ORDER_ID.search(question)):
        order_id = match.group(0).upper()
    urgent_words = _URGENT_LINE.search(system)
    urgent = bool(urgent_words) and any(w.strip() in text for w in urgent_words.group(1).split(","))
    return json.dumps({"topic": topic, "order_id": order_id, "urgent": urgent})


def _answer(system: str, user: str) -> str:
    context = user.partition("Context:\n")[2].strip()
    if not context:
        return NOT_FOUND
    if "reply in one sentence" in system:
        return context.split(". ")[0].rstrip(".") + "."
    return " ".join(line.strip() for line in context.splitlines() if line.strip())
