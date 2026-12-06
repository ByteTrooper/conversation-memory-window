import pytest

from conversation_memory_window import BudgetError, ConversationWindow, Message


def words(text):  # one token per word keeps the arithmetic obvious
    return len(text.split())


def U(t): return Message("user", t)
def A(t, calls=()): return Message("assistant", t, tool_calls=list(calls))
def T(t, cid): return Message("tool", t, tool_call_id=cid)


def mk(budget, **kw):
    return ConversationWindow(budget, count=words, **kw)


def contents(w):
    return [m.content for m in w.build()]


def test_everything_fits():
    w = mk(100)
    w.add(Message("system", "be brief", pinned=True)); w.add(U("hi")); w.add(A("hello"))
    assert contents(w) == ["be brief", "hi", "hello"]


def test_oldest_dropped_first_pinned_kept():
    w = mk(20)  # each message costs words+4
    w.add(Message("system", "sys prompt", pinned=True))  # 6
    for i in range(4):
        w.add(U(f"user message number {i}"))  # 8 each
    out = contents(w)
    assert out[0] == "sys prompt"
    assert out[-1] == "user message number 3"
    assert "user message number 0" not in out


def test_newest_turn_must_fit():
    w = mk(5)
    w.add(U("this one is far too long for the budget"))
    with pytest.raises(BudgetError):
        w.build()


def test_tool_messages_travel_with_their_call():
    w = mk(26)
    w.add(U("old question"))                       # 6
    w.add(A("calling", ["t1"])); w.add(T("result data", "t1"))  # 5 + 6 = 11 group
    w.add(U("new question"))                       # 6
    out = contents(w)
    # budget fits "new question" (6) + tool group (11) = 17, and "old question" (6) = 23 <= 26
    assert out == ["old question", "calling", "result data", "new question"]
    w2 = mk(20)
    w2.add(U("old question")); w2.add(A("calling", ["t1"])); w2.add(T("result data", "t1")); w2.add(U("new question"))
    assert contents(w2) == ["calling", "result data", "new question"]
    w3 = mk(12)
    w3.add(U("old question")); w3.add(A("calling", ["t1"])); w3.add(T("result data", "t1")); w3.add(U("new question"))
    assert contents(w3) == ["new question"]  # group does not fit, so none of it stays: no orphan


def test_tool_message_without_call_rejected():
    w = mk(50)
    with pytest.raises(ValueError):
        w.add(T("x", "nope"))


def test_summarizer_called_with_dropped_and_summary_inserted():
    calls = []
    def summ(prev, dropped):
        calls.append((prev, [m.content for m in dropped]))
        return "talked about " + str(len(dropped)) + " things"
    w = mk(40, summarizer=summ)
    w.add(Message("system", "sys", pinned=True))
    for i in range(6):
        w.add(U(f"turn {i} text here"))  # 8 each
    out = w.build()
    assert out[0].content == "sys"
    assert out[1].content.startswith("Summary of earlier conversation: talked about")
    assert calls and calls[0][0] is None
    assert out[-1].content == "turn 5 text here"


def test_dropped_messages_not_summarised_twice():
    seen = []
    def summ(prev, dropped):
        seen.extend(m.content for m in dropped)
        return "s"
    w = mk(30, summarizer=summ)
    for i in range(8):
        w.add(U(f"turn {i} x"))  # 7 each
    w.build(); w.build()
    assert len(seen) == len(set(seen))


def test_summary_budget_is_respected():
    w = mk(30, summarizer=lambda prev, d: "word " * 10)  # summary costs 10 + prefix words + 4
    for i in range(6):
        w.add(U(f"turn {i} x"))
    total = sum(words(m.content) + 4 for m in w.build())
    assert total <= 30


def test_summary_too_big_for_newest_turn_raises():
    w = mk(8, summarizer=lambda prev, d: "word " * 20)
    w.add(U("one two")); w.add(U("three four"))
    with pytest.raises(BudgetError):
        w.build()


def test_bad_budget():
    with pytest.raises(ValueError):
        ConversationWindow(0)
