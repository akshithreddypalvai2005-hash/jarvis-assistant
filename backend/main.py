import os
import json
import re
from typing import Optional, Dict, Any
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

app = FastAPI(title="JARVIS AI Assistant Backend", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class CommandRequest(BaseModel):
    text: str
    device_id: Optional[str] = "realme-narzo-60"


class CommandResponse(BaseModel):
    action: str
    params: Dict[str, Any]
    reply: str


SYSTEM_PROMPT = """You are JARVIS, an AI phone assistant.
Convert the user's voice command into a JSON object with:
- "action": one of ["lock_screen", "call", "send_sms", "open_app", "open_payment", "toggle_setting", "chat"]
- "params": dictionary of parameters:
  - for "call": {"contact": "<name or number>"}
  - for "send_sms": {"contact": "<name or number>", "message": "<text>"}
  - for "open_app": {"app_name": "<app>"}
  - for "open_payment": {"app_name": "<gpay|phonepe|paytm>", "amount": "<optional>", "recipient": "<optional>"}
  - for "toggle_setting": {"setting": "<wifi|bluetooth|flashlight|dnd>", "state": "<on|off>"}
  - for "lock_screen": {}
  - for "chat": {}
- "reply": short spoken response for JARVIS to say back.
Return ONLY valid JSON."""


def parse_with_gemini(text: str, api_key: str) -> Optional[CommandResponse]:
    try:
        import urllib.request
        url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.0-flash:generateContent?key={api_key}"
        payload = {
            "contents": [{"parts": [{"text": f"{SYSTEM_PROMPT}\n\nUser command: {text}"}]}],
            "generationConfig": {"responseMimeType": "application/json"}
        }
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=10) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            raw = data["candidates"][0]["content"]["parts"][0]["text"]
            parsed = json.loads(raw)
            return CommandResponse(**parsed)
    except Exception:
        return None


def parse_fallback(text: str) -> CommandResponse:
    t = text.lower().strip()

    if any(k in t for k in ["lock phone", "lock screen", "lock my phone", "lock it"]):
        return CommandResponse(
            action="lock_screen",
            params={},
            reply="Locking your phone now."
        )

    call_match = re.search(r"call\s+(.+)", t)
    if call_match:
        target = call_match.group(1).strip()
        return CommandResponse(
            action="call",
            params={"contact": target},
            reply=f"Calling {target}."
        )

    sms_match = re.search(r"(?:text|sms|message)\s+([^\s]+)\s+(?:saying|that|:)?\s*(.+)", t)
    if sms_match:
        contact, msg = sms_match.group(1).strip(), sms_match.group(2).strip()
        return CommandResponse(
            action="send_sms",
            params={"contact": contact, "message": msg},
            reply=f"Sending message to {contact}."
        )

    if any(k in t for k in ["pay ", "payment", "gpay", "phonepe", "paytm", "upi"]):
        app_name = "gpay"
        if "phonepe" in t:
            app_name = "phonepe"
        elif "paytm" in t:
            app_name = "paytm"
        return CommandResponse(
            action="open_payment",
            params={"app_name": app_name},
            reply=f"Opening {app_name}. Please confirm the payment with your PIN or biometric."
        )

    open_match = re.search(r"open\s+(.+)", t)
    if open_match:
        app_name = open_match.group(1).strip()
        return CommandResponse(
            action="open_app",
            params={"app_name": app_name},
            reply=f"Opening {app_name}."
        )

    return CommandResponse(
        action="chat",
        params={},
        reply=f"I heard: {text}. How can I help?"
    )


@app.get("/health")
def health():
    return {"status": "ok", "service": "jarvis-backend"}


@app.post("/command", response_model=CommandResponse)
def handle_command(req: CommandRequest):
    if not req.text.strip():
        raise HTTPException(status_code=400, detail="Empty command text")

    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if api_key:
        result = parse_with_gemini(req.text, api_key)
        if result:
            return result

    return parse_fallback(req.text)
