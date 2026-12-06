# conversation-memory-window

A token-budgeted conversation window for chat and voice agents. Pure Python, no dependencies, no LLM calls.

## Why

Long calls outgrow the context window or the latency budget. Cutting the history is easy. Cutting it without breaking the conversation is the careful part: dropping the system prompt, or leaving a tool result in the history after its tool call was cut, makes some providers reject the request or the model behave oddly.

## Guarantees

- Pinned messages (system prompt, anything you pin) are always kept.
- The newest turn is always kept, otherwise `BudgetError` is raised. It never silently sends an empty history.
- An assistant message with tool calls and its tool results are one unit: kept together or dropped together.
- Oldest turns are dropped first.
- Optional summary slot: dropped turns are handed to your `summarizer(previous_summary, dropped_messages)` callback, and the returned text is inserted as one message after the pinned ones. The summary counts against the budget. Dropped messages are forgotten after summarising, so nothing is summarised twice.

## Use

```python
from conversation_memory_window import ConversationWindow, Message

w = ConversationWindow(budget_tokens=3000, summarizer=my_summarize)  # pass count=your_tokenizer_fn
w.add(Message("system", "You are a helpful phone agent.", pinned=True))
w.add(Message("user", "Where is my order?"))
messages = w.build()   # send this to your LLM
```

## Run the tests

```
pip install pytest
pytest -q
```

Tests use a word-per-token counter so the budget arithmetic is exact.

## Limits

- The default token counter is a rough estimate (about 4 characters per token plus 4 per message). Pass your real tokenizer for real budgets.
- Summaries are only as good as your callback. It is not provided here, and calling an LLM there adds latency.
- A tool call group is only recognised when tool messages directly follow their assistant message, which is the usual order.
- Parallel tool calls work, but interleaved turns between a call and its result are not handled.
- Not thread-safe. Tested on small synthetic conversations only.

License: MIT
