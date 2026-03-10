import base64
import json

from fastapi.testclient import TestClient

import gmail_inbound_test as appmod


def _b64(value: str) -> str:
    return base64.urlsafe_b64encode(value.encode("utf-8")).decode("utf-8")


def _pubsub_payload(history_id: str = "200") -> dict:
    data = base64.b64encode(json.dumps({"historyId": history_id}).encode("utf-8")).decode("utf-8")
    return {"message": {"data": data}}


def _sample_message(message_id: str = "m1", subject: str = "Need pricing", body: str = "Tell me your plans") -> dict:
    return {
        "id": message_id,
        "threadId": "t1",
        "snippet": body,
        "labelIds": ["INBOX"],
        "payload": {
            "headers": [
                {"name": "From", "value": "client@example.com"},
                {"name": "To", "value": "support@example.com"},
                {"name": "Subject", "value": subject},
                {"name": "Message-ID", "value": "<msg-1@example.com>"},
                {"name": "References", "value": "<ref-1@example.com>"},
                {"name": "Date", "value": "Tue, 1 Jan 2030 00:00:00 +0000"},
            ],
            "mimeType": "multipart/alternative",
            "parts": [
                {
                    "mimeType": "text/plain",
                    "body": {"data": _b64(body)},
                }
            ],
        },
    }


def setup_function() -> None:
    appmod.received_emails.clear()
    appmod.state.last_history_id = None
    appmod.state.watch_expiration = None
    appmod.state.watch_setup_at = None
    appmod.state.recent_message_ids.clear()


def test_parse_message_extracts_headers_and_body() -> None:
    parsed = appmod.parse_message(_sample_message())
    assert parsed["gmail_message_id"] == "m1"
    assert parsed["thread_id"] == "t1"
    assert parsed["from_email"] == "client@example.com"
    assert parsed["subject"] == "Need pricing"
    assert "Tell me your plans" in parsed["full_body"]
    assert parsed["reply_sent"] is False


def test_health_endpoint() -> None:
    client = TestClient(appmod.app)
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_receive_webhook_and_send_reply(monkeypatch) -> None:
    client = TestClient(appmod.app)

    async def fake_get_access_token() -> str:
        return "token"

    async def fake_gmail_history_list(token: str, start_history_id: str) -> list[dict]:
        assert token == "token"
        return [{"id": "m1"}]

    async def fake_gmail_get_message(token: str, message_id: str) -> dict:
        return _sample_message(message_id=message_id)

    async def fake_ask_groq(email_subject: str, email_body: str) -> str:
        return "Thanks for your message. We can help."

    async def fake_gmail_send_reply(token: str, parsed: dict, reply_body: str) -> str:
        assert parsed["gmail_message_id"] == "m1"
        return "sent-123"

    monkeypatch.setattr(appmod, "get_access_token", fake_get_access_token)
    monkeypatch.setattr(appmod, "gmail_history_list", fake_gmail_history_list)
    monkeypatch.setattr(appmod, "gmail_get_message", fake_gmail_get_message)
    monkeypatch.setattr(appmod, "ask_groq", fake_ask_groq)
    monkeypatch.setattr(appmod, "gmail_send_reply", fake_gmail_send_reply)

    response = client.post("/webhooks/gmail-reply", json=_pubsub_payload("500"))
    payload = response.json()

    assert response.status_code == 200
    assert payload["status"] == "ok"
    assert payload["processed_count"] == 1
    assert payload["errors"] == []
    assert payload["messages"][0]["reply_sent"] is True
    assert payload["messages"][0]["reply_message_id"] == "sent-123"
    assert len(appmod.received_emails) == 1


def test_receive_webhook_no_reply(monkeypatch) -> None:
    client = TestClient(appmod.app)

    async def fake_get_access_token() -> str:
        return "token"

    async def fake_gmail_history_list(token: str, start_history_id: str) -> list[dict]:
        return [{"id": "m2"}]

    async def fake_gmail_get_message(token: str, message_id: str) -> dict:
        return _sample_message(message_id=message_id, subject="Random hello")

    async def fake_ask_groq(email_subject: str, email_body: str) -> str:
        return "NOREPLY"

    monkeypatch.setattr(appmod, "get_access_token", fake_get_access_token)
    monkeypatch.setattr(appmod, "gmail_history_list", fake_gmail_history_list)
    monkeypatch.setattr(appmod, "gmail_get_message", fake_gmail_get_message)
    monkeypatch.setattr(appmod, "ask_groq", fake_ask_groq)

    response = client.post("/webhooks/gmail-reply", json=_pubsub_payload("700"))
    payload = response.json()

    assert response.status_code == 200
    assert payload["processed_count"] == 1
    assert payload["messages"][0]["reply_sent"] is False
    assert payload["messages"][0]["reply_body"] is None


def test_receive_webhook_invalid_json_payload() -> None:
    client = TestClient(appmod.app)
    response = client.post("/webhooks/gmail-reply", json={"message": {"data": "not-base64"}})
    payload = response.json()
    assert response.status_code == 200
    assert payload["status"] == "error"
    assert payload["processed_count"] == 0


def test_watch_status_not_configured() -> None:
    client = TestClient(appmod.app)
    response = client.get("/gmail/watch/status")
    payload = response.json()
    assert response.status_code == 200
    assert payload["status"] == "not_configured"
    assert payload["last_history_id"] is None