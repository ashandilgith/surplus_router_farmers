"""Webhooks for the non-web channels.   Run:  uvicorn channels.api:app --port 8080

  POST /sms             generic inbound SMS  (form or JSON: from, text) -> {"reply": ...}
  GET  /messenger       Meta webhook verification
  POST /messenger       Meta Messenger inbound -> reply via Send API
  POST /voice           voice call entry: keypad (DTMF) menu, TwiML-style XML
  POST /voice/menu      handles the first key press
  POST /voice/crop      reads out the price outlook for the chosen crop

Provider notes: the SMS and voice handlers use the field names most gateways
send (`from`/`text`, `From`/`Digits`). Each provider gets a 10-line adapter in
front of these; the conversation logic never changes.
"""
import os
from xml.sax.saxutils import escape

import httpx
from fastapi import FastAPI, Request, Response
from fastapi.responses import PlainTextResponse

from core import db
from core.assistant import CROP_ALIASES, handle, price_text

app = FastAPI(title="AniCast channels")
VERIFY_TOKEN = os.getenv("MESSENGER_VERIFY_TOKEN", "dev-verify")
PAGE_TOKEN = os.getenv("MESSENGER_PAGE_TOKEN")          # unset => replies go to the outbox
GRAPH = "https://graph.facebook.com/v19.0/me/messages"
VOICE_LANG = os.getenv("VOICE_LANG", "fil-PH")


async def _fields(req: Request) -> dict:
    if req.headers.get("content-type", "").startswith("application/json"):
        return await req.json()
    return dict(await req.form())


# ---------------- SMS ----------------
@app.post("/sms")
async def sms(req: Request):
    f = await _fields(req)
    sender = f.get("from") or f.get("From") or f.get("number")
    text = f.get("text") or f.get("Body") or f.get("message") or ""
    reply = handle(text, "sms", str(sender))
    return {"to": sender, "reply": reply.text}


# ---------------- Messenger ----------------
@app.get("/messenger")
async def messenger_verify(request: Request):
    q = request.query_params
    if q.get("hub.mode") == "subscribe" and q.get("hub.verify_token") == VERIFY_TOKEN:
        return PlainTextResponse(q.get("hub.challenge", ""))
    return Response(status_code=403)


@app.post("/messenger")
async def messenger(req: Request):
    body = await req.json()
    for entry in body.get("entry", []):
        for ev in entry.get("messaging", []):
            psid = ev.get("sender", {}).get("id")
            msg = ev.get("message", {})
            if not psid or msg.get("is_echo"):
                continue
            if "text" in msg:
                out = handle(msg["text"], "messenger", psid).text
            elif any(a.get("type") == "audio" for a in msg.get("attachments", [])):
                # Phase 2: send the voice note to speech-to-text, then handle().
                out = "Salamat! Hindi pa namin naiintindihan ang voice message. I-type: PRESYO REPOLYO"
            else:
                out = handle("", "messenger", psid).text
            await _send_messenger(psid, out)
    return {"status": "ok"}


async def _send_messenger(psid: str, text: str):
    if not PAGE_TOKEN:
        db.queue_message("messenger", psid, text)
        return
    async with httpx.AsyncClient(timeout=10) as c:
        await c.post(GRAPH, params={"access_token": PAGE_TOKEN},
                     json={"recipient": {"id": psid}, "messaging_type": "RESPONSE", "message": {"text": text}})


# ---------------- Voice (keypad IVR) ----------------
# Keypad menus, not speech recognition: works on any phone, for any caller,
# and avoids weak ASR for Ilocano/Kankanaey. Production should <Play> prompts
# recorded by native speakers instead of <Say>.
CROP_KEYS_BY_DIGIT = {"1": "cabbage", "2": "carrot", "3": "potato", "4": "pechay"}


def _xml(inner: str) -> Response:
    return Response(f'<?xml version="1.0" encoding="UTF-8"?><Response>{inner}</Response>',
                    media_type="application/xml")


def _say(text: str) -> str:
    return f'<Say language="{VOICE_LANG}">{escape(text)}</Say>'


@app.post("/voice")
async def voice_entry(req: Request):
    return _xml('<Gather numDigits="1" action="/voice/menu" method="POST">'
                + _say("Magandang araw, ito ang AniCast. Pindutin ang 1 para sa presyo. "
                       "Pindutin ang 2 para sa payo kung ano ang itatanim. "
                       "Pindutin ang 3 para sa babala sa inyong ani.")
                + '</Gather>' + _say("Wala kaming natanggap. Paalam."))


@app.post("/voice/menu")
async def voice_menu(req: Request):
    f = await _fields(req)
    d, caller = f.get("Digits"), str(f.get("From", ""))
    if d == "1":
        return _xml('<Gather numDigits="1" action="/voice/crop" method="POST">'
                    + _say("Para sa repolyo, pindutin ang 1. Karot, 2. Patatas, 3. Pechay, 4.") + '</Gather>')
    if d == "2":
        return _xml(_say(_speakable(handle("PAYO", "voice", caller).text)))
    if d == "3":
        return _xml(_say(_speakable(handle("ALERTO", "voice", caller).text)))
    return _xml('<Redirect method="POST">/voice</Redirect>')


@app.post("/voice/crop")
async def voice_crop(req: Request):
    f = await _fields(req)
    crop = CROP_KEYS_BY_DIGIT.get(f.get("Digits"))
    if not crop:
        return _xml('<Redirect method="POST">/voice</Redirect>')
    return _xml(_say(_speakable(price_text(crop, "fil"))) + _say("Salamat. Paalam."))


def _speakable(t: str) -> str:
    """'P21-P59/kg' reads badly aloud; make it 'mula 21 hanggang 59 piso bawat kilo'."""
    import re
    t = re.sub(r"P(\d[\d,]*)-P(\d[\d,]*)(/kg)?", r"mula \1 hanggang \2 piso bawat kilo", t)
    t = re.sub(r"P(\d[\d,]*)/kg", r"\1 piso bawat kilo", t)
    t = re.sub(r"P(\d[\d,]*)", r"\1 piso", t)
    return t.replace("wk", " linggo").replace("~", "mga ")
