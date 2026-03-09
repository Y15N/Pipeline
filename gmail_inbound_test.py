"""
gmail_inbound_test.py
---------------------
Standalone FastAPI module for handling Gmail inbound email replies
via Gmail API watch + Google Pub/Sub push webhooks.
Now includes Groq LLM auto-reply for service-related emails.

For testing only — no database, in-memory state only.
"""

import base64
import email as email_lib
import json
import logging
import os
from collections import deque
from datetime import datetime, timezone
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from typing import Any

import httpx
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request, status
from fastapi.responses import JSONResponse
from pydantic import BaseModel

# ---------------------------------------------------------------------------
# Bootstrap
# ---------------------------------------------------------------------------

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
    datefmt="%Y-%m-%dT%H:%M:%S",
)
log = logging.getLogger("gmail_inbound")

app = FastAPI(
    title="Gmail Inbound Webhook Tester",
    description="Receive Gmail reply notifications via Google Pub/Sub push + Groq LLM auto-reply.",
    version="2.0.0",
)

# ---------------------------------------------------------------------------
# Config from environment
# ---------------------------------------------------------------------------

GMAIL_CLIENT_ID     = os.getenv("GMAIL_CLIENT_ID", "")
GMAIL_CLIENT_SECRET = os.getenv("GMAIL_CLIENT_SECRET", "")
GMAIL_REFRESH_TOKEN = os.getenv("GMAIL_REFRESH_TOKEN", "")
GMAIL_TARGET_EMAIL  = os.getenv("GMAIL_TARGET_EMAIL", "me")
GMAIL_PUBSUB_TOPIC  = os.getenv("GMAIL_PUBSUB_TOPIC", "")
GROQ_API_KEY        = os.getenv("GROQ_API_KEY", "")

GMAIL_TOKEN_URL = "https://oauth2.googleapis.com/token"
GMAIL_API_BASE  = "https://gmail.googleapis.com/gmail/v1"
GROQ_API_URL    = "https://api.groq.com/openai/v1/chat/completions"
GROQ_MODEL      = "llama-3.3-70b-versatile"

# ---------------------------------------------------------------------------
# Generic services context for the bot
# ---------------------------------------------------------------------------

BOT_CONTEXT = """
You are a professional email assistant for a technology services company.

Our services include:
- Web Development (custom websites, e-commerce, landing pages)
- Mobile App Development (iOS and Android)
- Cloud Solutions (setup, migration, management)
- IT Consulting (tech strategy, system audits)
- AI & Automation (chatbots, workflow automation, data pipelines)
- Digital Marketing (SEO, social media, email campaigns)
- UI/UX Design (wireframes, prototypes, user research)
- Software Maintenance & Support (bug fixes, updates, monitoring)

Pricing:
- Web Development: starting from $500
- Mobile Apps: starting from $2000
- Cloud Solutions: starting from $300/month
- IT Consulting: $100/hour
- AI & Automation: starting from $1000
- Digital Marketing: starting from $200/month
- UI/UX Design: starting from $300
- Maintenance & Support: starting from $150/month

Your job:
1. Read the incoming email carefully
2. Decide if it is asking about our services, pricing, availability, or anything business related
3. If YES — write a professional, friendly, helpful reply
4. If NO (spam, random, irrelevant) — respond with exactly: NOREPLY

Rules:
- Keep replies concise and professional
- Always offer to schedule a call or meeting if they seem interested
- Sign off as: "Best regards, Support Team"
- Never make up services we don't offer
- If unsure about specific pricing, say "contact us for a custom quote"
"""

# ---------------------------------------------------------------------------
# In-memory state
# ---------------------------------------------------------------------------

class _State:
    last_history_id: str | None = None
    watch_expiration: int | None = None
    watch_setup_at: datetime | None = None
    recent_message_ids: deque = deque(maxlen=500)

state = _State()

# Store all received emails and sent replies in memory
received_emails: list[dict] = []

# ---------------------------------------------------------------------------
# OAuth helpers
# ---------------------------------------------------------------------------

async def get_access_token() -> str:
    """Exchange refresh token for a short-lived access token."""
    if not all([GMAIL_CLIENT_ID, GMAIL_CLIENT_SECRET, GMAIL_REFRESH_TOKEN]):
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Missing Gmail OAuth env vars.",
        )
    async with httpx.AsyncClient() as client:
        resp = await client.post(
            GMAIL_TOKEN_URL,
            data={
                "client_id":     GMAIL_CLIENT_ID,
                "client_secret": GMAIL_CLIENT_SECRET,
                "refresh_token": GMAIL_REFRESH_TOKEN,
                "grant_type":    "refresh_token",
            },
        )
    if resp.status_code != 200:
        log.error("Token exchange failed: %s", resp.text)
        raise HTTPException(status_code=502, detail=f"OAuth token error: {resp.text}")
    return resp.json()["access_token"]


def _auth_headers(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}


# ---------------------------------------------------------------------------
# Gmail API helpers
# ---------------------------------------------------------------------------

async def gmail_watch_setup(token: str) -> dict:
    if not GMAIL_PUBSUB_TOPIC:
        raise HTTPException(status_code=500, detail="GMAIL_PUBSUB_TOPIC env var is not set.")
    payload = {
        "topicName": GMAIL_PUBSUB_TOPIC,
        "labelIds": ["INBOX"],
    }
    async with httpx.AsyncClient() as client:
        resp = await client.post(
            f"{GMAIL_API_BASE}/users/{GMAIL_TARGET_EMAIL}/watch",
            headers=_auth_headers(token),
            json=payload,
        )
    if resp.status_code != 200:
        log.error("Watch setup failed: %s", resp.text)
        raise HTTPException(status_code=502, detail=f"Gmail watch error: {resp.text}")
    return resp.json()


async def gmail_history_list(token: str, start_history_id: str) -> list[dict]:
    params = {
        "startHistoryId": start_history_id,
        "historyTypes":   "messageAdded",
        "labelId":        "INBOX",
    }
    all_messages: list[dict] = []
    page_token: str | None = None

    async with httpx.AsyncClient() as client:
        while True:
            if page_token:
                params["pageToken"] = page_token
            resp = await client.get(
                f"{GMAIL_API_BASE}/users/{GMAIL_TARGET_EMAIL}/history",
                headers=_auth_headers(token),
                params=params,
            )
            if resp.status_code == 404:
                log.warning("historyId %s not found. Skipping.", start_history_id)
                return []
            if resp.status_code != 200:
                log.error("History API error: %s", resp.text)
                raise HTTPException(status_code=502, detail=f"Gmail history error: {resp.text}")

            data = resp.json()
            for record in data.get("history", []):
                for msg_added in record.get("messagesAdded", []):
                    all_messages.append(msg_added["message"])

            page_token = data.get("nextPageToken")
            if not page_token:
                break

    return all_messages


async def gmail_get_message(token: str, message_id: str) -> dict:
    async with httpx.AsyncClient() as client:
        resp = await client.get(
            f"{GMAIL_API_BASE}/users/{GMAIL_TARGET_EMAIL}/messages/{message_id}",
            headers=_auth_headers(token),
            params={"format": "full"},
        )
    if resp.status_code != 200:
        log.error("Message fetch error (%s): %s", message_id, resp.text)
        raise HTTPException(status_code=502, detail=f"Gmail message error: {resp.text}")
    return resp.json()


async def gmail_send_reply(token: str, parsed: dict, reply_body: str) -> str:
    """
    Send a reply email using Gmail API.
    Maintains thread by setting In-Reply-To and References headers.
    Returns the sent message ID.
    """
    # Build the reply email
    msg = MIMEMultipart("alternative")
    msg["To"]         = parsed["from_email"]
    msg["Subject"]    = f"Re: {parsed['subject']}" if not parsed["subject"].startswith("Re:") else parsed["subject"]
    msg["In-Reply-To"] = parsed["message_id"]
    msg["References"]  = f"{parsed['references']} {parsed['message_id']}".strip()

    # Attach plain text body
    msg.attach(MIMEText(reply_body, "plain"))

    # Encode to base64 for Gmail API
    raw = base64.urlsafe_b64encode(msg.as_bytes()).decode("utf-8")

    payload = {
        "raw":      raw,
        "threadId": parsed["thread_id"],
    }

    async with httpx.AsyncClient() as client:
        resp = await client.post(
            f"{GMAIL_API_BASE}/users/{GMAIL_TARGET_EMAIL}/messages/send",
            headers=_auth_headers(token),
            json=payload,
        )

    if resp.status_code not in (200, 201):
        log.error("Failed to send reply: %s", resp.text)
        raise HTTPException(status_code=502, detail=f"Gmail send error: {resp.text}")

    sent_id = resp.json().get("id", "")
    log.info("Reply sent successfully. message_id=%s", sent_id)
    return sent_id


# ---------------------------------------------------------------------------
# Groq LLM helper
# ---------------------------------------------------------------------------

async def ask_groq(email_subject: str, email_body: str) -> str:
    """
    Send email content to Groq LLM.
    Returns either a reply string or 'NOREPLY' if not relevant.
    """
    if not GROQ_API_KEY:
        log.warning("GROQ_API_KEY not set. Skipping LLM.")
        return "NOREPLY"

    user_message = f"""
Incoming email:

Subject: {email_subject}

Body:
{email_body}

---
Based on the context provided, should you reply to this email?
If yes, write the reply.
If no, respond with exactly: NOREPLY
"""

    payload = {
        "model": GROQ_MODEL,
        "messages": [
            {"role": "system", "content": BOT_CONTEXT},
            {"role": "user",   "content": user_message},
        ],
        "temperature": 0.7,
        "max_tokens":  500,
    }

    async with httpx.AsyncClient() as client:
        resp = await client.post(
            GROQ_API_URL,
            headers={
                "Authorization": f"Bearer {GROQ_API_KEY}",
                "Content-Type":  "application/json",
            },
            json=payload,
            timeout=30.0,
        )

    if resp.status_code != 200:
        log.error("Groq API error: %s", resp.text)
        return "NOREPLY"

    reply = resp.json()["choices"][0]["message"]["content"].strip()
    log.info("Groq response: %s", reply[:100])
    return reply


# ---------------------------------------------------------------------------
# Message parsing helpers
# ---------------------------------------------------------------------------

def _header(headers: list[dict], name: str) -> str:
    name_lower = name.lower()
    for h in headers:
        if h.get("name", "").lower() == name_lower:
            return h.get("value", "")
    return ""


def _decode_body_part(part: dict) -> str:
    mime = part.get("mimeType", "")
    if mime == "text/plain":
        data = part.get("body", {}).get("data", "")
        if data:
            try:
                return base64.urlsafe_b64decode(data + "==").decode("utf-8", errors="replace")
            except Exception:
                return ""
    for sub in part.get("parts", []):
        result = _decode_body_part(sub)
        if result:
            return result
    return ""


def _body_preview(raw_body: str, chars: int = 500) -> str:
    lines = [l for l in raw_body.splitlines() if not l.startswith(">")]
    cleaned = "\n".join(lines).strip()
    return cleaned[:chars] + ("…" if len(cleaned) > chars else "")


def parse_message(msg: dict) -> dict:
    headers  = msg.get("payload", {}).get("headers", [])
    raw_body = _decode_body_part(msg.get("payload", {}))

    return {
        "gmail_message_id": msg.get("id"),
        "thread_id":        msg.get("threadId"),
        "from_email":       _header(headers, "From"),
        "to_email":         _header(headers, "To"),
        "subject":          _header(headers, "Subject"),
        "message_id":       _header(headers, "Message-ID"),
        "in_reply_to":      _header(headers, "In-Reply-To"),
        "references":       _header(headers, "References"),
        "date":             _header(headers, "Date"),
        "snippet":          msg.get("snippet", ""),
        "body_preview":     _body_preview(raw_body),
        "full_body":        raw_body,
        "label_ids":        msg.get("labelIds", []),
        "received_at":      datetime.now(timezone.utc).isoformat(),
        "reply_sent":       False,
        "reply_body":       None,
        "reply_message_id": None,
    }


# ---------------------------------------------------------------------------
# Pydantic models
# ---------------------------------------------------------------------------

class WebhookResponse(BaseModel):
    status: str
    processed_count: int
    errors: list[str]
    messages: list[dict[str, Any]]


class WatchStatusResponse(BaseModel):
    status: str
    last_history_id: str | None
    watch_expiration_ms: int | None
    watch_setup_at: str | None
    dedup_buffer_size: int


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

# ── 1. See all received emails ───────────────────────────────────────────────

@app.get(
    "/emails",
    summary="View all emails received so far",
)
async def get_received_emails():
    return {
        "total":        len(received_emails),
        "replied":      sum(1 for e in received_emails if e["reply_sent"]),
        "not_replied":  sum(1 for e in received_emails if not e["reply_sent"]),
        "emails":       received_emails,
    }


# ── 2. Clear email history ───────────────────────────────────────────────────

@app.delete(
    "/emails",
    summary="Clear all stored emails from memory",
)
async def clear_received_emails():
    received_emails.clear()
    return {"status": "ok", "message": "All emails cleared."}


# ── 3. Receive Pub/Sub push ──────────────────────────────────────────────────

@app.post(
    "/webhooks/gmail-reply",
    response_model=WebhookResponse,
    summary="Receive Pub/Sub push, process email, auto-reply via Groq if relevant",
)
async def receive_gmail_push(request: Request) -> WebhookResponse:
    errors: list[str] = []
    processed_messages: list[dict] = []

    # ── Parse envelope ──────────────────────────────────────────────────────
    try:
        body = await request.json()
    except Exception as exc:
        log.error("Failed to parse request body: %s", exc)
        raise HTTPException(status_code=400, detail="Invalid JSON body.")

    pubsub_message = body.get("message")
    if not pubsub_message:
        return WebhookResponse(status="ignored", processed_count=0, errors=["No message field."], messages=[])

    # ── Decode Pub/Sub data ─────────────────────────────────────────────────
    raw_data = pubsub_message.get("data", "")
    try:
        decoded      = base64.b64decode(raw_data + "==").decode("utf-8")
        notification = json.loads(decoded)
    except Exception as exc:
        return WebhookResponse(status="error", processed_count=0, errors=[f"Decode error: {exc}"], messages=[])

    log.info("Pub/Sub notification: %s", notification)

    incoming_history_id: str = str(notification.get("historyId", ""))
    if not incoming_history_id:
        return WebhookResponse(status="ignored", processed_count=0, errors=["No historyId."], messages=[])

    start_id = state.last_history_id or incoming_history_id

    # ── Get OAuth token ─────────────────────────────────────────────────────
    try:
        token = await get_access_token()
    except HTTPException as exc:
        return WebhookResponse(status="error", processed_count=0, errors=[exc.detail], messages=[])

    # ── Fetch history ───────────────────────────────────────────────────────
    try:
        new_message_stubs = await gmail_history_list(token, start_id)
    except HTTPException as exc:
        return WebhookResponse(status="error", processed_count=0, errors=[exc.detail], messages=[])

    log.info("History returned %d message stub(s)", len(new_message_stubs))

    # ── Process each message ────────────────────────────────────────────────
    for stub in new_message_stubs:
        msg_id = stub.get("id")
        if not msg_id:
            continue
        if msg_id in state.recent_message_ids:
            log.debug("Skipping duplicate message %s", msg_id)
            continue

        try:
            full_msg = await gmail_get_message(token, msg_id)
            parsed   = parse_message(full_msg)

            log.info(
                "Received email id=%s from=%s subject=%r",
                msg_id, parsed["from_email"], parsed["subject"],
            )

            # ── Ask Groq if this email deserves a reply ─────────────────────
            llm_reply = await ask_groq(
                email_subject = parsed["subject"],
                email_body    = parsed["full_body"] or parsed["snippet"],
            )

            if llm_reply.strip().upper() == "NOREPLY":
                log.info("Groq decided no reply needed for message %s", msg_id)
                parsed["reply_sent"] = False
                parsed["reply_body"] = None
            else:
                # ── Send the reply via Gmail ────────────────────────────────
                log.info("Groq generated a reply — sending...")
                try:
                    sent_id = await gmail_send_reply(token, parsed, llm_reply)
                    parsed["reply_sent"]       = True
                    parsed["reply_body"]       = llm_reply
                    parsed["reply_message_id"] = sent_id
                    log.info("Reply sent for message %s", msg_id)
                except HTTPException as exc:
                    err = f"Failed to send reply for {msg_id}: {exc.detail}"
                    log.error(err)
                    errors.append(err)
                    parsed["reply_sent"] = False

            # ── Store and deduplicate ───────────────────────────────────────
            received_emails.append(parsed)
            processed_messages.append(parsed)
            state.recent_message_ids.append(msg_id)

        except HTTPException as exc:
            err = f"Error processing message {msg_id}: {exc.detail}"
            log.error(err)
            errors.append(err)

    state.last_history_id = incoming_history_id

    return WebhookResponse(
        status="ok",
        processed_count=len(processed_messages),
        errors=errors,
        messages=processed_messages,
    )


# ── 4. Register Gmail watch ──────────────────────────────────────────────────

@app.post(
    "/gmail/watch/setup",
    summary="Register a Gmail API watch",
)
async def setup_gmail_watch() -> JSONResponse:
    try:
        token  = await get_access_token()
        result = await gmail_watch_setup(token)
    except HTTPException as exc:
        raise

    state.last_history_id  = str(result.get("historyId", ""))
    state.watch_expiration  = result.get("expiration")
    state.watch_setup_at    = datetime.now(timezone.utc)

    log.info("Watch registered. historyId=%s", state.last_history_id)

    return JSONResponse(
        status_code=200,
        content={
            "status":        "ok",
            "history_id":    state.last_history_id,
            "expiration_ms": state.watch_expiration,
            "topic":         GMAIL_PUBSUB_TOPIC,
        },
    )


# ── 5. Watch status ──────────────────────────────────────────────────────────

@app.get(
    "/gmail/watch/status",
    response_model=WatchStatusResponse,
    summary="Show current watch state",
)
async def get_watch_status() -> WatchStatusResponse:
    return WatchStatusResponse(
        status              = "active" if state.last_history_id else "not_configured",
        last_history_id     = state.last_history_id,
        watch_expiration_ms = state.watch_expiration,
        watch_setup_at      = state.watch_setup_at.isoformat() if state.watch_setup_at else None,
        dedup_buffer_size   = len(state.recent_message_ids),
    )


# ── Health check ─────────────────────────────────────────────────────────────

@app.get("/health", include_in_schema=False)
async def health() -> dict:
    return {"status": "ok", "service": "gmail_inbound_test"}


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("gmail_inbound_test:app", host="0.0.0.0", port=8000, reload=True)