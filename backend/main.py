
import os
from typing import List

import httpx
from fastapi import FastAPI, HTTPException, Header, Depends
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

app = FastAPI(title="APEX AI Companion API", version="1.1.0")

SYSTEM_PROMPT = (
    "You are APEX AI, a concise gaming coach. Interpret only supplied text or images; "
    "state uncertainty, avoid pretending to see a live screen unless an image is supplied, "
    "and coach rather than automate or control gameplay."
)

class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=4000)
    history: List[dict] = Field(default_factory=list, max_length=16)

class VisionRequest(BaseModel):
    prompt: str = Field(
        default="Evaluate this gameplay and suggest the next priorities.",
        max_length=1200
    )
    image_data_url: str = Field(min_length=20, max_length=6_000_000)
    history: List[dict] = Field(default_factory=list)

def authorize(authorization: str | None = Header(default=None)):
    expected = os.getenv("APEX_ACCESS_TOKEN", "").strip()
    if not expected:
        raise HTTPException(503, "APEX_ACCESS_TOKEN is not configured")
    if authorization != f"Bearer {expected}":
        raise HTTPException(401, "Unauthorized")

@app.get("/")
def root():
    return {
        "service": "APEX AI Companion API",
        "status": "ready",
        "endpoints": ["/health", "/chat", "/vision"]
    }

@app.get("/health")
def health():
    return {"status": "ok", "service": "APEX AI Companion API"}

def config():
    key = os.getenv("AI_API_KEY", "").strip()
    if not key:
        raise HTTPException(503, "AI provider credentials are not configured")
    model = os.getenv("AI_MODEL", "gpt-4o-mini")
    url = os.getenv(
        "AI_API_URL",
        "https://api.openai.com/v1/chat/completions"
    )
    return key, model, url

def clean_history(history):
    out = []
    for item in history[-10:]:
        role = item.get("role")
        content = item.get("content")
        if role in ("user", "assistant") and isinstance(content, str) and content.strip():
            out.append({"role": role, "content": content[:2500]})
    return out

async def call_provider(messages):
    key, model, url = config()
    try:
        async with httpx.AsyncClient(timeout=45) as client:
            response = await client.post(
                url,
                headers={
                    "Authorization": f"Bearer {key}",
                    "Content-Type": "application/json"
                },
                json={
                    "model": model,
                    "messages": messages,
                    "temperature": 0.4
                }
            )
        if response.is_error:
            raise HTTPException(502, f"AI provider error ({response.status_code})")
        answer = response.json().get("choices", [{}])[0].get("message", {}).get("content")
        if not isinstance(answer, str) or not answer.strip():
            raise HTTPException(502, "Provider returned an empty response")
        return answer.strip()
    except httpx.TimeoutException:
        raise HTTPException(504, "AI provider timed out")
    except httpx.HTTPError:
        raise HTTPException(502, "Provider connection failed")

@app.post("/chat")
async def chat(req: ChatRequest, _=Depends(authorize)):
    messages = (
        [{"role": "system", "content": SYSTEM_PROMPT}]
        + clean_history(req.history)
        + [{"role": "user", "content": req.message.strip()}]
    )
    return {"reply": await call_provider(messages)}

@app.post("/vision")
async def vision(req: VisionRequest, _=Depends(authorize)):
    if not req.image_data_url.startswith("data:image/") or "," not in req.image_data_url:
        raise HTTPException(400, "Image must be supplied as a data:image URL")

    config()
    messages = [
        {
            "role": "system",
            "content": SYSTEM_PROMPT + " Identify visible facts first, then give concise priorities and caveats."
        }
    ] + clean_history(req.history)

    messages.append({
        "role": "user",
        "content": [
            {"type": "text", "text": req.prompt},
            {"type": "image_url", "image_url": {"url": req.image_data_url}}
        ]
    })
    return {"reply": await call_provider(messages)}
