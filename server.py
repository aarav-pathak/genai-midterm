import os
import re
import asyncio
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel
from langchain_core.messages import HumanMessage, AIMessage

from ask import ask_hr_question

app = FastAPI(
    title="Enso Group HR Policy Assistant API",
    description="Grounded HR Assistant powered by LangChain, ChromaDB, and Google Gemini",
    version="2.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

chat_history: list = []


def clean_for_tts(text: str) -> str:
    """Strip markdown symbols so TTS reads naturally."""
    text = re.sub(r'\*+', '', text)
    text = re.sub(r'#+\s*', '', text)
    text = re.sub(r'_+', '', text)
    text = re.sub(r'`+', '', text)
    text = re.sub(r'-\s+', '', text)
    text = re.sub(r'\s+', ' ', text)
    return text.strip()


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
        answer = ask_hr_question(question, history=chat_history)
        chat_history.append(HumanMessage(content=question))
        chat_history.append(AIMessage(content=answer))
        return {"answer": answer}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ── POST /tts ─────────────────────────────────────────────────────────────────
@app.post("/tts")
async def tts_endpoint(payload: TTSRequest):
    """Neural TTS: ElevenLabs primary → edge-tts fallback."""
    text = clean_for_tts(payload.text)
    if not text:
        raise HTTPException(status_code=400, detail="Text cannot be empty.")

    # Spoken form for "Not found"
    if text.strip().lower() == "not found":
        text = "Not found."

    api_key = os.getenv("ELEVENLABS_API_KEY")

    # PRIMARY: ElevenLabs neural TTS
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

    # FALLBACK: edge-tts (Microsoft Neural, free)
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

    # FALLBACK 2: gTTS (Google TTS)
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

