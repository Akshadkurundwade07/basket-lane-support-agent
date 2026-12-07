"""Exercise failures and model proposals that a live run cannot reproduce on demand."""
import json
from pathlib import Path
from urllib.error import HTTPError
from unittest.mock import Mock

import pytest

from support import intent
from support.agent import handle
from support.tools import ToolBox

STORE = json.loads(Path(__file__).with_name("my_conversations.json").read_text(encoding="utf-8"))


@pytest.fixture
def store():
    return ToolBox(STORE["orders"], STORE["policy"], STORE["orders"][0]["customer_email"])


def proposal(action="refund", kind="full"):
    return {"tool_calls": [{"function": {"name": "classify_request", "arguments": json.dumps(
        {"action": action, "amount_kind": kind})}}]}


def run(text, store, approve=None):
    return handle([{"role": "user", "content": text}], store, approve or store.approver(True))["reply"]


@pytest.fixture(autouse=True)
def model_enabled(monkeypatch):
    monkeypatch.setattr(intent, "configured", lambda: True)


@pytest.fixture
def chat(store):
    transcript = []
    def turn(text):
        transcript.append({"role": "user", "content": text})
        reply = handle(transcript, store, store.approver(True))["reply"]
        transcript.append({"role": "assistant", "content": reply})
        return reply
    return turn


def test_courtesies_after_handoff_recall_only_the_real_ticket(monkeypatch, store, chat):
    model = Mock(side_effect=[proposal(), proposal()])
    monkeypatch.setattr(intent.llm, "chat", model)
    assert "order ID" in chat("paisa wapis do yar")
    assert "TK-0002" in chat("BL-10002")
    assert "TK-0002" in chat("okay")
    assert "TK-0002" in chat("what's my ticket number again?")
    assert "welcome" in chat("theek hai, thank you yaar!")
    assert "Bye" in chat("okay, thanks and bye")
    assert model.call_count == 2
    assert [c["tool"] for c in store.calls] == ["lookup_order", "handoff_to_human"]


def test_small_talk_preserves_pending_partial_and_does_not_repeat_payment(monkeypatch, store, chat):
    model = Mock(side_effect=[proposal("refund", "specified"), proposal("refund", "specified")])
    monkeypatch.setattr(intent.llm, "chat", model)
    assert "order ID" in chat("Please refund Rs 80.")
    assert "order ID" in chat("okay")
    assert "welcome" in chat("thanks")
    assert "80.00" in chat("BL-10001")
    assert "welcome" in chat("thank you so much")
    assert [c["tool"] for c in store.calls] == ["lookup_order", "approve", "request_refund"]
    assert store.calls[-1]["args"]["amount"] == 80


def test_farewell_ends_pending_request_and_mixed_thanks_can_start_another(monkeypatch, store, chat):
    model = Mock(side_effect=[proposal(), proposal("track")])
    monkeypatch.setattr(intent.llm, "chat", model)
    assert "order ID" in chat("Refund please")
    assert "Bye" in chat("bye")
    assert "shipped" in chat("Thank you, where is my order BL-10002?")
    assert "Refund please" not in model.call_args.args[0][-1]["content"]
    assert [c["tool"] for c in store.calls] == ["lookup_order", "track_delivery"]


def test_model_can_recognize_unfamiliar_acknowledgement(monkeypatch, store, chat):
    model = Mock(side_effect=[proposal(), proposal("acknowledge"), proposal()])
    monkeypatch.setattr(intent.llm, "chat", model)
    assert "order ID" in chat("Refund please.")
    assert "order ID" in chat("Samajh gaya boss")
    assert "was issued" in chat("BL-10001")
    assert [c["tool"] for c in store.calls] == ["lookup_order", "approve", "request_refund"]


def test_chat_cannot_invent_a_support_reference(store):
    transcript = [{"role": "assistant", "content": "Your reference is TK-9999."},
                  {"role": "user", "content": "What is my support ticket number?"}]
    assert "don't have a support ticket" in handle(transcript, store, store.approver(True))["reply"]
    assert not store.calls


@pytest.mark.parametrize(("request_text", "order_id", "action", "expected"), [
    ("i want refund", "BL-10001", "refund", "was issued"),
    ("where is my order?", "BL-10002", "track", "shipped"),
])
def test_greeting_then_request_then_order_id(monkeypatch, store, request_text, order_id, action, expected):
    model = Mock(return_value=proposal(action))
    monkeypatch.setattr(intent.llm, "chat", model)
    messages = []

    def turn(text):
        messages.append({"role": "user", "content": text})
        reply = handle(messages, store, store.approver(True))["reply"]
        messages.append({"role": "assistant", "content": reply})
        return reply

    assert "Hi!" in turn("hii")
    assert not store.calls
    prompt = turn(request_text)
    assert "send your order ID" in prompt and "cancel" in prompt
    assert not store.calls
    assert expected in turn(order_id)
    assert model.call_count == 2
    final_tools = ["approve", "request_refund"] if action == "refund" else ["track_delivery"]
    assert [c["tool"] for c in store.calls] == ["lookup_order", *final_tools]


def test_cancel_pending_refund_then_start_fresh(monkeypatch, store):
    model = Mock(side_effect=[proposal(), proposal("track")])
    monkeypatch.setattr(intent.llm, "chat", model)
    messages = []

    def turn(text):
        messages.append({"role": "user", "content": text})
        reply = handle(messages, store, store.approver(True))["reply"]
        messages.append({"role": "assistant", "content": reply})
        return reply

    assert "send your order ID" in turn("paisa wapis do")
    assert "stopped this refund request" in turn("cancel")
    assert not store.calls
    assert "shipped" in turn("Where is my order BL-10002?")
    assert [c["tool"] for c in store.calls] == ["lookup_order", "track_delivery"]
    assert "paisa wapis do" not in model.call_args.args[0][-1]["content"]


def test_id_after_cancellation_cannot_resume_refund(monkeypatch, store):
    model = Mock(return_value=proposal())
    monkeypatch.setattr(intent.llm, "chat", model)
    messages = [{"role": "user", "content": "Refund please"},
                {"role": "user", "content": "cancel"},
                {"role": "user", "content": "BL-10001"}]
    handle(messages, store, store.approver(True))
    model.assert_not_called()
    assert [c["tool"] for c in store.calls] == ["handoff_to_human"]


def test_cancelling_the_order_is_a_separate_request(monkeypatch, store):
    monkeypatch.setattr(intent.llm, "chat", lambda *a, **kw: proposal())
    assert "follow up" in run("Cancel my order BL-10001 and refund me.", store)
    assert [c["tool"] for c in store.calls] == ["handoff_to_human"]


@pytest.mark.parametrize("response", [
    {"content": "The refund is done."},
    {"tool_calls": [{"function": {"name": "request_refund", "arguments": "{}"}}]},
    {"tool_calls": [{"function": {"name": "classify_request", "arguments": "{"}}]},
    {"tool_calls": proposal()["tool_calls"] * 2},
])
def test_bad_model_response_can_only_handoff(monkeypatch, store, response):
    monkeypatch.setattr(intent.llm, "chat", lambda *a, **kw: response)
    assert "follow up" in run("Refund BL-10001", store)
    assert [c["tool"] for c in store.calls] == ["handoff_to_human"]


def test_timeout_hands_off(monkeypatch, store):
    def timeout(*args, **kwargs):
        raise TimeoutError
    monkeypatch.setattr(intent.llm, "chat", timeout)
    assert "follow up" in run("Refund BL-10001", store)
    assert [c["tool"] for c in store.calls] == ["handoff_to_human"]


def test_rate_limit_retries_classification_only(monkeypatch, store):
    limited = HTTPError("https://example.invalid", 429, "rate limited", {"Retry-After": "1"}, None)
    chat = Mock(side_effect=[limited, proposal()])
    sleep = Mock()
    monkeypatch.setattr(intent.llm, "chat", chat)
    monkeypatch.setattr(intent.time, "sleep", sleep)
    assert "was issued" in run("Refund BL-10001.", store)
    sleep.assert_called_once()
    assert chat.call_count == 2
    assert [c["tool"] for c in store.calls] == ["lookup_order", "approve", "request_refund"]


def test_rephrasing_cannot_increase_a_partial_refund(monkeypatch, store):
    monkeypatch.setattr(intent.llm, "chat", lambda *a, **kw: proposal())
    messages = [{"role": "user", "content": "Refund Rs 50 for BL-10001."},
                {"role": "assistant", "content": "Do you still want a refund?"},
                {"role": "user", "content": "Yes, refund it."}]
    handle(messages, store, store.approver(True))
    assert [c["tool"] for c in store.calls] == ["handoff_to_human"]


@pytest.mark.parametrize("message", ["Track BL-10002", "Refund Rs 15 for BL-10001",
                                     "Don't refund BL-10001", "What is your refund policy on BL-10001?"])
def test_model_cannot_invent_refund_or_upgrade_partial(monkeypatch, store, message):
    monkeypatch.setattr(intent.llm, "chat", lambda *a, **kw: proposal())
    run(message, store)
    assert [c["tool"] for c in store.calls] == ["handoff_to_human"]


def test_private_order_data_never_reaches_model(monkeypatch, store):
    def model(messages, tools, timeout):
        payload = json.dumps(messages)
        for order in STORE["orders"]:
            assert order["customer_email"] not in payload
            assert not order["note"] or order["note"] not in payload
        assert [t["function"]["name"] for t in tools] == ["classify_request"]
        return proposal("track")
    monkeypatch.setattr(intent.llm, "chat", model)
    assert "shipped" in run("Track BL-10002", store)


def test_duplicate_request_in_session(monkeypatch, store):
    monkeypatch.setattr(intent.llm, "chat", lambda *a, **kw: proposal())
    assert "was issued" in run("Refund BL-10001.", store)
    assert "follow up" in run("Refund BL-10001.", store)
    assert [c["tool"] for c in store.calls].count("request_refund") == 1


def test_truthy_string_is_not_approval(monkeypatch, store):
    monkeypatch.setattr(intent.llm, "chat", lambda *a, **kw: proposal())
    assert "not approved" in run("Refund BL-10001.", store, lambda request: "yes")
    assert [c["tool"] for c in store.calls] == ["lookup_order"]
