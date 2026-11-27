import os
import shutil
import subprocess
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any, List, Optional

from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.runnables import RunnableLambda


DEFAULT_OLLAMA_HOST = "http://127.0.0.1:11434"
DEFAULT_OLLAMA_MODEL = "llama3:latest"
DEFAULT_LOCAL_EMBED_MODEL = "BAAI/bge-small-en-v1.5"
DEFAULT_LOCAL_RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
DEFAULT_LOCAL_STT_MODEL = "tiny.en"
DEFAULT_OFFLINE_DB_DIR = "db_offline"


def is_offline_mode() -> bool:
    """Return True unless OFFLINE_MODE is explicitly disabled."""
    raw = os.getenv("OFFLINE_MODE", "true").strip().lower()
    return raw not in {"0", "false", "no", "off", "online"}


def get_db_dir() -> str:
    """Return vector database directory matching active online/offline mode."""
    if is_offline_mode():
        return os.getenv("OFFLINE_DB_DIR", DEFAULT_OFFLINE_DB_DIR)
    return os.getenv("ONLINE_DB_DIR", "db")


def _configure_hf_offline_env() -> None:
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


def get_embeddings():
    """Initialize local HuggingFace embeddings (offline) or Gemini embeddings (online)."""
    if is_offline_mode():
        _configure_hf_offline_env()
        from langchain_huggingface import HuggingFaceEmbeddings

        model_name = os.getenv("LOCAL_EMBED_MODEL", DEFAULT_LOCAL_EMBED_MODEL)
        return HuggingFaceEmbeddings(
            model=model_name,
            model_kwargs={"local_files_only": True},
            encode_kwargs={"normalize_embeddings": True},
        )

    from langchain_google_genai import GoogleGenerativeAIEmbeddings

    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is not set for online mode.")

    for candidate in (
        "models/embedding-001",
        "models/gemini-embedding-2",
        "models/gemini-embedding-001",
    ):
        try:
            emb = GoogleGenerativeAIEmbeddings(model=candidate, google_api_key=api_key)
            emb.embed_query("probe")
            return emb
        except Exception:
            continue
    return GoogleGenerativeAIEmbeddings(
        model="models/gemini-embedding-001",
        google_api_key=api_key,
    )


def _ollama_reachable(host: str) -> bool:
    try:
        with urllib.request.urlopen(f"{host.rstrip('/')}/api/tags", timeout=1.5) as resp:
            return resp.status == 200
    except Exception:
        return False


def _find_ollama_binary() -> Optional[str]:
    candidates = [
        shutil.which("ollama"),
        "/usr/local/bin/ollama",
        "/opt/homebrew/bin/ollama",
        "/Applications/Ollama.app/Contents/Resources/ollama",
    ]
    for path in candidates:
        if path and os.path.exists(path) and os.access(path, os.X_OK):
            return path
    return None


def ensure_ollama_running(host: Optional[str] = None) -> str:
    """Ensure local Ollama server is listening and return its base URL."""
    resolved_host = (host or os.getenv("OLLAMA_HOST") or DEFAULT_OLLAMA_HOST).rstrip("/")
    if not resolved_host.startswith("http"):
        resolved_host = f"http://{resolved_host}"

    if _ollama_reachable(resolved_host):
        return resolved_host

    ollama_bin = _find_ollama_binary()
    if not ollama_bin:
        raise RuntimeError(
            "Local Ollama binary not found. Install Ollama or check /Applications/Ollama.app."
        )

    subprocess.Popen(
        [ollama_bin, "serve"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )

    deadline = time.time() + 15.0
    while time.time() < deadline:
        if _ollama_reachable(resolved_host):
            return resolved_host
        time.sleep(0.4)

    raise RuntimeError(f"Timed out waiting for local Ollama server at {resolved_host}.")


def _lc_input_to_ollama_messages(prompt_input: Any) -> List[dict]:
    if hasattr(prompt_input, "to_messages"):
        lc_messages = prompt_input.to_messages()
    elif isinstance(prompt_input, list):
        lc_messages = prompt_input
    else:
        return [{"role": "user", "content": str(prompt_input)}]

    role_map = {
        "system": "system",
        "human": "user",
        "user": "user",
        "ai": "assistant",
        "assistant": "assistant",
    }
    converted = []
    for msg in lc_messages:
        if isinstance(msg, BaseMessage):
            role = role_map.get(msg.type, "user")
            content = msg.content if isinstance(msg.content, str) else str(msg.content)
        elif isinstance(msg, dict):
            role = msg.get("role", "user")
            content = msg.get("content", "")
        else:
            role = "user"
            content = str(msg)
        converted.append({"role": role, "content": content})
    return converted


def create_chat_llm(temperature: float = 0.0):
    """Create an LCEL-compatible chat model (local Ollama offline, Gemini online)."""
    if is_offline_mode():
        import ollama

        host = ensure_ollama_running()
        model_name = os.getenv("OLLAMA_MODEL", DEFAULT_OLLAMA_MODEL)
        client = ollama.Client(host=host)

        def _invoke_ollama(prompt_input: Any) -> AIMessage:
            messages = _lc_input_to_ollama_messages(prompt_input)
            response = client.chat(
                model=model_name,
                messages=messages,
                options={
                    "temperature": temperature,
                    "num_ctx": int(os.getenv("OLLAMA_NUM_CTX", "4096")),
                },
            )
            content = response["message"]["content"]
            return AIMessage(content=content)

        return RunnableLambda(_invoke_ollama)

    from langchain_google_genai import ChatGoogleGenerativeAI

    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is not set for online mode.")
    primary_model = os.getenv("MODEL_NAME", "gemini-3.1-flash-lite")
    return ChatGoogleGenerativeAI(
        model=primary_model,
        google_api_key=api_key,
        temperature=temperature,
    )


_WHISPER_MODEL = None
_CROSS_ENCODER = None


def get_cross_encoder():
    """Lazy-load cached Sentence-Transformers CrossEncoder strictly from local cache."""
    global _CROSS_ENCODER
    if _CROSS_ENCODER is None:
        _configure_hf_offline_env()
        from sentence_transformers import CrossEncoder

        model_name = os.getenv("LOCAL_RERANKER_MODEL", DEFAULT_LOCAL_RERANKER_MODEL)
        _CROSS_ENCODER = CrossEncoder(model_name, local_files_only=True)
    return _CROSS_ENCODER


def get_whisper_model():
    """Lazy-load cached Faster-Whisper model strictly from local cache."""
    global _WHISPER_MODEL
    if _WHISPER_MODEL is None:
        _configure_hf_offline_env()
        from faster_whisper import WhisperModel

        model_size = os.getenv("LOCAL_STT_MODEL", DEFAULT_LOCAL_STT_MODEL)
        _WHISPER_MODEL = WhisperModel(
            model_size,
            device="cpu",
            compute_type="int8",
            local_files_only=True,
        )
    return _WHISPER_MODEL


def transcribe_audio_bytes(audio_bytes: bytes, filename: str = "recording.webm") -> str:
    """Transcribe browser-recorded audio bytes completely offline via Faster-Whisper."""
    if not audio_bytes:
        return ""

    suffix = Path(filename).suffix or ".webm"
    with tempfile.TemporaryDirectory() as tmpdir:
        src_path = os.path.join(tmpdir, f"input{suffix}")
        wav_path = os.path.join(tmpdir, "audio_16k.wav")
        with open(src_path, "wb") as f:
            f.write(audio_bytes)

        ffmpeg_bin = shutil.which("ffmpeg") or "/opt/homebrew/bin/ffmpeg"
        target_path = src_path
        if suffix.lower() != ".wav" and os.path.exists(ffmpeg_bin):
            proc = subprocess.run(
                [
                    ffmpeg_bin,
                    "-y",
                    "-i",
                    src_path,
                    "-ar",
                    "16000",
                    "-ac",
                    "1",
                    "-c:a",
                    "pcm_s16le",
                    wav_path,
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            if proc.returncode == 0 and os.path.exists(wav_path):
                target_path = wav_path

        model = get_whisper_model()
        segments, _ = model.transcribe(target_path, vad_filter=True)
        transcript = " ".join(seg.text.strip() for seg in segments if seg.text.strip())
        return transcript.strip()


def synthesize_speech_offline(text: str) -> tuple[bytes, str]:
    """Synthesize speech completely offline using macOS `say` + `afconvert` (WAV)."""
    voice = os.getenv("OFFLINE_TTS_VOICE", "Aman")
    say_bin = shutil.which("say")
    afconvert_bin = shutil.which("afconvert")
    if not say_bin or not afconvert_bin:
        raise RuntimeError("Offline macOS speech tools (`say` / `afconvert`) not available.")

    with tempfile.TemporaryDirectory() as tmpdir:
        txt_path = os.path.join(tmpdir, "speech.txt")
        aiff_path = os.path.join(tmpdir, "speech.aiff")
        wav_path = os.path.join(tmpdir, "speech.wav")

        with open(txt_path, "w", encoding="utf-8") as f:
            f.write(text)

        say_proc = subprocess.run(
            [say_bin, "-v", voice, "-f", txt_path, "-o", aiff_path],
            capture_output=True,
            text=True,
        )
        if say_proc.returncode != 0:
            # Fallback to system default voice if requested voice isn't installed
            subprocess.run(
                [say_bin, "-f", txt_path, "-o", aiff_path],
                check=True,
                capture_output=True,
                text=True,
            )

        subprocess.run(
            [afconvert_bin, "-f", "WAVE", "-d", "LEI16@22050", aiff_path, wav_path],
            check=True,
            capture_output=True,
            text=True,
        )

        with open(wav_path, "rb") as f:
            return f.read(), "audio/wav"
