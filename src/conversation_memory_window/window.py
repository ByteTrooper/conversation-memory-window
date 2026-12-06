"""Token-budgeted conversation window for chat and voice agents.

What it guarantees when it trims history:
  * pinned messages (system prompt, anything you pin) are always kept,
  * the newest turn is always kept, or BudgetError is raised,
  * an assistant message that made tool calls is kept or dropped together with
    its tool results, so the model never sees an orphaned tool message,
  * dropped turns can be folded into one summary message through a callback
    you supply (this library never calls an LLM).

Token counting is pluggable. The default is a rough estimate (about 4 characters
per token), so pass your tokenizer's counter for real budgets.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, List, Optional


def approx_tokens(text: str) -> int:
    return max(1, (len(text) + 3) // 4)


class BudgetError(Exception):
    pass


@dataclass
class Message:
    role: str  # system | user | assistant | tool
    content: str
    pinned: bool = False
    tool_calls: List[str] = field(default_factory=list)  # ids requested by an assistant message
    tool_call_id: Optional[str] = None  # set on tool result messages


Summarizer = Callable[[Optional[str], List[Message]], str]


class ConversationWindow:
    def __init__(self, budget_tokens: int, count: Callable[[str], int] = approx_tokens,
                 summarizer: Optional[Summarizer] = None, summary_role: str = "system"):
        if budget_tokens < 1:
            raise ValueError("budget_tokens must be >= 1")
        self.budget = budget_tokens
        self._count = count
        self._summarizer = summarizer
        self._summary_role = summary_role
        self._messages: List[Message] = []
        self._summary: Optional[str] = None

    def add(self, msg: Message) -> None:
        if msg.role == "tool":
            ids = {i for m in self._messages for i in m.tool_calls}
            if msg.tool_call_id not in ids:
                raise ValueError("tool message does not match any earlier tool call")
        self._messages.append(msg)

    @property
    def summary(self) -> Optional[str]:
        return self._summary

    def _cost(self, msgs: List[Message]) -> int:
        return sum(self._count(m.content) + 4 for m in msgs)  # +4: per-message overhead

    def _turns(self) -> List[List[Message]]:
        """Group unpinned messages: an assistant tool-call message plus its tool results is one unit."""
        groups: List[List[Message]] = []
        for m in self._messages:
            if m.pinned:
                continue
            if m.role == "tool" and groups:
                groups[-1].append(m)
            else:
                groups.append([m])
        return groups

    def build(self) -> List[Message]:
        """Return the messages to send to the model, trimming oldest turns first."""
        pinned = [m for m in self._messages if m.pinned]
        groups = self._turns()
        if not groups:
            return pinned
        summary_msg = lambda: [Message(self._summary_role, f"Summary of earlier conversation: {self._summary}")] if self._summary else []
        used = self._cost(pinned) + self._cost(summary_msg())
        kept: List[List[Message]] = []
        for g in reversed(groups):
            c = self._cost(g)
            if used + c <= self.budget:
                kept.append(g)
                used += c
            else:
                break
        if not kept:
            raise BudgetError("newest turn does not fit in the budget with pinned messages")
        kept.reverse()
        dropped = groups[: len(groups) - len(kept)]
        if dropped:
            flat = [m for g in dropped for m in g]
            if self._summarizer:
                self._summary = self._summarizer(self._summary, flat)
                # the summary takes room too: drop more turns if needed
                while len(kept) > 1 and self._cost(pinned) + self._cost(summary_msg()) + self._cost([m for g in kept for m in g]) > self.budget:
                    extra = kept.pop(0)
                    self._summary = self._summarizer(self._summary, extra)
                    flat += extra
                if self._cost(pinned) + self._cost(summary_msg()) + self._cost([m for g in kept for m in g]) > self.budget:
                    raise BudgetError("summary plus newest turn do not fit in the budget")
            # forget what was dropped so it is not summarised twice
            gone = {id(m) for m in flat}
            self._messages = [m for m in self._messages if id(m) not in gone]
        return pinned + summary_msg() + [m for g in kept for m in g]
