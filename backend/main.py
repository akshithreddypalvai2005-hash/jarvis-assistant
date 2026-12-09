import os
import json
import re
from typing import Optional, Dict, Any
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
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


@app.get("/", response_class=HTMLResponse)
def home():
    return """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>JARVIS AI Assistant</title>
  <style>
    body { margin: 0; font-family: system-ui, sans-serif; background: #070b14; color: #e2e8f0; display: flex; justify-content: center; align-items: center; min-height: 100vh; }
    .card { width: 90%; max-width: 540px; background: #0f172a; border: 1px solid #1e3a5f; border-radius: 16px; padding: 28px; box-shadow: 0 0 40px rgba(14, 165, 233, 0.15); }
    h1 { margin: 0 0 6px; color: #38bdf8; font-size: 1.6rem; letter-spacing: 1px; }
    p { margin: 0 0 20px; color: #94a3b8; font-size: 0.92rem; }
    .row { display: flex; gap: 8px; }
    input { flex: 1; padding: 12px 14px; border-radius: 10px; border: 1px solid #334155; background: #020617; color: #f8fafc; font-size: 1rem; outline: none; }
    input:focus { border-color: #38bdf8; }
    button { padding: 12px 16px; border: none; border-radius: 10px; background: #0284c7; color: white; font-weight: 600; cursor: pointer; }
    button:hover { background: #0ea5e9; }
    .mic { background: #1e293b; border: 1px solid #334155; }
    .out { margin-top: 20px; background: #020617; border: 1px solid #1e293b; border-radius: 10px; padding: 14px; min-height: 80px; white-space: pre-wrap; font-family: ui-monospace, monospace; font-size: 0.9rem; color: #7dd3fc; }
  </style>
</head>
<body>
  <div class="card">
    <h1>J.A.R.V.I.S.</h1>
    <p>Type or speak a command (e.g. "lock my phone", "call Mom", "open gpay")</p>
    <div class="row">
      <input id="cmd" type="text" placeholder="Enter command..." onkeydown="if(event.key==='Enter')send()" />
      <button class="mic" onclick="listen()" title="Speak">🎤</button>
      <button onclick="send()">Send</button>
    </div>
    <div id="out" class="out">Ready.</div>
  </div>
  <script>
    async function send() {
      const text = document.getElementById('cmd').value.trim();
      if (!text) return;
      document.getElementById('out').textContent = 'Processing...';
      const res = await fetch('/command', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ text })
      });
      const data = await res.json();
      document.getElementById('out').textContent =
        'Reply: ' + data.reply + '\\nAction: ' + data.action + '\\nParams: ' + JSON.stringify(data.params);
      if ('speechSynthesis' in window) {
        speechSynthesis.speak(new SpeechSynthesisUtterance(data.reply));
      }
    }
    function listen() {
      const SR = window.SpeechRecognition || window.webkitSpeechRecognition;
      if (!SR) { alert('Speech recognition not supported in this browser.'); return; }
      const r = new SR();
      r.onresult = (e) => { document.getElementById('cmd').value = e.results[0][0].transcript; send(); };
      r.start();
    }
  </script>
</body>
</html>"""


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
