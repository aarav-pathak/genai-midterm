import os
import re
import asyncio
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel
from langchain_core.messages import HumanMessage, AIMessage

from ask import ask_hr_with_metadata
from evaluation import run_evaluation
from offline_runtime import (
    DEFAULT_LOCAL_RERANKER_MODEL,
    DEFAULT_OLLAMA_MODEL,
    is_offline_mode,
    synthesize_speech_offline,
    transcribe_audio_bytes,
)

app = FastAPI(
    title="Enso Group HR Policy Assistant API",
    description="Grounded HR Assistant powered by LangChain, ChromaDB, and local/cloud LLMs",
    version="2.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ponytail: single in-memory session; key by session_id for multi-user concurrency
chat_history: list = []
last_evaluation: dict | None = None

_STT_EXT_BY_MIME = {
    "wav": ".wav",
    "mp4": ".mp4",
    "m4a": ".mp4",
    "aac": ".mp4",
    "ogg": ".ogg",
}


def clean_for_tts(text: str) -> str:
    """Strip markdown and citation tags so TTS reads naturally."""
    spoken = re.sub(r'\[Source:[^\]]*\]', '', text, flags=re.IGNORECASE)
    spoken = re.sub(r'\bReference:.*$', '', spoken, flags=re.IGNORECASE | re.DOTALL)
    for pattern in (r'\*+', r'#+\s*', r'_+', r'`+', r'-\s+'):
        spoken = re.sub(pattern, '', spoken)
    spoken = re.sub(r'\s+', ' ', spoken).strip()
    return spoken or re.sub(r'\s+', ' ', text).strip()


class QuestionRequest(BaseModel):
    question: str


class TTSRequest(BaseModel):
    text: str


# ── POST /ask ─────────────────────────────────────────────────────────────────
@app.post("/ask")
def ask_endpoint(payload: QuestionRequest):
    question = payload.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question cannot be empty.")
    try:
        result = ask_hr_with_metadata(question, history=chat_history)
        answer = result["answer"]
        chat_history.append(HumanMessage(content=question))
        chat_history.append(AIMessage(content=answer))
        return {
            "answer": answer,
            "top_score": result["top_score"],
            "sources": result["sources"],
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ── POST /stt ─────────────────────────────────────────────────────────────────
@app.post("/stt")
async def stt_endpoint(request: Request):
    """Offline Speech-to-Text via local Faster-Whisper."""
    audio_bytes = await request.body()
    if not audio_bytes:
        raise HTTPException(status_code=400, detail="Audio payload cannot be empty.")

    content_type = request.headers.get("content-type", "").lower()
    ext = next((suffix for key, suffix in _STT_EXT_BY_MIME.items() if key in content_type), ".webm")

    try:
        transcript = await asyncio.to_thread(transcribe_audio_bytes, audio_bytes, f"audio{ext}")
        return {"text": transcript}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Offline STT failed: {e}")


# ── POST /tts ─────────────────────────────────────────────────────────────────
@app.post("/tts")
async def tts_endpoint(payload: TTSRequest):
    """Speech synthesis: local macOS offline TTS in offline mode; cloud neural TTS in online mode."""
    text = clean_for_tts(payload.text)
    if not text:
        raise HTTPException(status_code=400, detail="Text cannot be empty.")

    # Spoken form for "Not found"
    if text.strip().lower() == "not found":
        text = "Not found."

    if is_offline_mode():
        try:
            audio_bytes, media_type = await asyncio.to_thread(synthesize_speech_offline, text)
            return Response(content=audio_bytes, media_type=media_type)
        except Exception as off_err:
            raise HTTPException(status_code=500, detail=f"Offline TTS unavailable: {off_err}")

    api_key = os.getenv("ELEVENLABS_API_KEY")

    # PRIMARY (online): ElevenLabs neural TTS
    if api_key:
        try:
            from elevenlabs.client import ElevenLabs
            voice_id = os.getenv("ELEVENLABS_VOICE_ID", "EXAVITQu4vr4xnSDxMaL")
            client = ElevenLabs(api_key=api_key)
            audio_generator = client.text_to_speech.convert(
                voice_id=voice_id,
                text=text,
                model_id="eleven_flash_v2_5",
                output_format="mp3_44100_128",
            )
            audio_bytes = b"".join(audio_generator)
            return Response(content=audio_bytes, media_type="audio/mpeg")
        except Exception as el_err:
            print(f"[TTS] ElevenLabs failed ({el_err}), falling back to edge-tts")

    # FALLBACK (online): edge-tts (Microsoft Neural, free)
    try:
        import edge_tts
        communicate = edge_tts.Communicate(text, voice="en-IN-NeerjaNeural")
        audio_bytes = b""
        async for chunk in communicate.stream():
            if chunk["type"] == "audio":
                audio_bytes += chunk["data"]
        return Response(content=audio_bytes, media_type="audio/mpeg")
    except Exception as et_err:
        print(f"[TTS] edge-tts failed ({et_err}), falling back to gTTS")

    # FALLBACK 2 (online): gTTS (Google TTS)
    try:
        import io
        from gtts import gTTS
        tts = gTTS(text=text, lang="en", tld="co.in")
        fp = io.BytesIO()
        tts.write_to_fp(fp)
        fp.seek(0)
        return Response(content=fp.read(), media_type="audio/mpeg")
    except Exception as gtts_err:
        raise HTTPException(status_code=500, detail=f"TTS unavailable: {gtts_err}")


# ── GET / POST /evaluate ──────────────────────────────────────────────────────
@app.get("/evaluate")
def get_evaluation():
    """Return the latest cached RAG evaluation report."""
    return last_evaluation or {"results": [], "summary": None}


@app.post("/evaluate")
async def trigger_evaluation():
    """Run offline retrieval, refusal, and 0-1 groundedness/correctness evaluation."""
    global last_evaluation
    try:
        report = await asyncio.to_thread(run_evaluation)
        last_evaluation = report
        return report
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Evaluation failed: {e}")


# ── GET /health ───────────────────────────────────────────────────────────────
@app.get("/health")
def health_check():
    return {
        "status": "ok",
        "offline": is_offline_mode(),
        "model": os.getenv("OLLAMA_MODEL", DEFAULT_OLLAMA_MODEL) if is_offline_mode() else os.getenv("MODEL_NAME", "gemini-3.1-flash-lite"),
        "reranker": os.getenv("LOCAL_RERANKER_MODEL", DEFAULT_LOCAL_RERANKER_MODEL),
    }


# ── POST /reset ────────────────────────────────────────────────────────────────
@app.post("/reset")
def reset_history():
    global chat_history
    chat_history.clear()
    return {"status": "success", "message": "Conversation history cleared."}


# ── GET / ─────────────────────────────────────────────────────────────────────
@app.get("/")
def get_index():
    if os.path.exists("index.html"):
        return FileResponse("index.html")
    return {"status": "online", "docs": "/docs"}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("server:app", host="0.0.0.0", port=8000, reload=True)

