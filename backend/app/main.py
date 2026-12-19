import os
import subprocess
import tempfile
from pathlib import Path
from typing import Optional
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

app = FastAPI(title="ClipClair Backend", version="1.0.0")

allowed_origins = os.environ.get(
    "ALLOWED_ORIGINS",
    "http://localhost:3000,http://localhost:8000,http://localhost:5500,http://127.0.0.1:3000,http://127.0.0.1:8000,http://127.0.0.1:5500",
).split(",")

app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in allowed_origins],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

WHISPER_MODEL = os.environ.get("WHISPER_MODEL", "small")
TEXT_MODEL = os.environ.get("TEXT_MODEL", "Qwen/Qwen2.5-0.5B-Instruct")
MAX_FILE_SIZE = 250 * 1024 * 1024

ALLOWED_VIDEO_TYPES = {
    "video/mp4", "video/webm", "video/avi", "video/quicktime",
    "video/x-msvideo", "video/x-matroska", "video/mpeg",
    "video/ogg", "video/mov", "video/x-flv", "video/3gpp",
}

ALLOWED_VIDEO_EXTENSIONS = {".mp4", ".webm", ".avi", ".mov", ".mkv", ".mpeg", ".mpg", ".ogv", ".flv", ".3gp"}

SUPPORTED_LANGUAGES = {"fr", "en", "es", "pt"}

_whisper_model = None
_text_pipeline = None

def get_whisper_model():
    global _whisper_model
    if _whisper_model is None:
        try:
            from faster_whisper import WhisperModel
            _whisper_model = WhisperModel(WHISPER_MODEL, device="cpu", compute_type="int8")
        except Exception as e:
            raise HTTPException(status_code=503, detail=f"Whisper model unavailable: {str(e)}")
    return _whisper_model

def get_text_pipeline():
    global _text_pipeline
    if _text_pipeline is None:
        try:
            from transformers import pipeline
            _text_pipeline = pipeline("text-generation", model=TEXT_MODEL, device="cpu")
        except Exception as e:
            raise HTTPException(status_code=503, detail=f"Text model unavailable: {str(e)}")
    return _text_pipeline


class AnalysisResult(BaseModel):
    transcript: str
    summary: str
    simplified: str
    translation: str
    detected_language: str

def validate_video_file(filename: str, content_type: Optional[str]):
    ext = Path(filename).suffix.lower()
    if content_type and content_type not in ALLOWED_VIDEO_TYPES:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid video type: {content_type}",
        )
    if ext not in ALLOWED_VIDEO_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid file extension: {ext}",
        )


@app.get("/health")
async def health_check():
    return {"status": "ok", "service": "clipclair-backend"}


@app.post("/api/analyze", response_model=AnalysisResult)
async def analyze_video(file: UploadFile = File(...), target_language: str = "fr"):
    if target_language not in SUPPORTED_LANGUAGES:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported language: {target_language}",
        )

    validate_video_file(file.filename or "", file.content_type)

    temp_file_path = None
    audio_path = None
    try:
        chunk_size = 1024 * 1024
        total_size = 0
        suffix = Path(file.filename or "video").suffix or ".mp4"
        temp_file = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
        temp_file_path = temp_file.name

        while chunk := await file.read(chunk_size):
            total_size += len(chunk)
            if total_size > MAX_FILE_SIZE:
                raise HTTPException(status_code=413, detail="File too large. Max 250 MB")
            temp_file.write(chunk)
        temp_file.close()

        audio_path = temp_file_path + ".wav"
        cmd = ["ffmpeg", "-i", temp_file_path, "-vn", "-acodec", "pcm_s16le", "-ar", "16000", "-ac", "1", audio_path, "-y"]
        try:
            result = subprocess.run(cmd, capture_output=True, timeout=300)
            if result.returncode != 0:
                raise HTTPException(status_code=500, detail="Audio extraction failed")
        except FileNotFoundError:
            raise HTTPException(status_code=503, detail="ffmpeg not installed")
        except subprocess.TimeoutExpired:
            raise HTTPException(status_code=500, detail="Audio extraction timed out")

        model = get_whisper_model()
        segments, info = model.transcribe(audio_path)
        transcript = " ".join([s.text for s in segments])
        detected_language = info.language if info.language else "unknown"

        try:
            os.unlink(audio_path)
        except OSError:
            pass
        audio_path = None

        pipe = get_text_pipeline()
        t = transcript[:4000]

        sp = f"Résume en {target_language}:\n\n{t}"
        sr = pipe(sp, max_new_tokens=256, do_sample=False)
        summary = sr[0]["generated_text"].replace(sp, "").strip()

        fp = f"Simplifie en {target_language}:\n\n{t}"
        fr = pipe(fp, max_new_tokens=512, do_sample=False)
        simplified = fr[0]["generated_text"].replace(fp, "").strip()

        tp = f"Traduis en {target_language}:\n\n{t}"
        tr = pipe(tp, max_new_tokens=1024, do_sample=False)
        translation = tr[0]["generated_text"].replace(tp, "").strip()

        return AnalysisResult(
            transcript=transcript, summary=summary, simplified=simplified,
            translation=translation, detected_language=detected_language,
        )

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Analysis failed: {str(e)}")
    finally:
        for p in [temp_file_path, audio_path]:
            if p and os.path.exists(p):
                try:
                    os.unlink(p)
                except OSError:
                    pass
