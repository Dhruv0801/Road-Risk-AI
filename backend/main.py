from contextlib import asynccontextmanager
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware

import os
import shutil
import threading
import uuid

from src.live_risk_analyzer import analyze_video, load_models, get_model_status


APP_VERSION = "1.1.0"
MAX_FILE_SIZE_MB = int(os.getenv("MAX_FILE_SIZE_MB", "50"))
MAX_FILE_SIZE_BYTES = MAX_FILE_SIZE_MB * 1024 * 1024
TEMP_ROOT = os.getenv("TEMP_ROOT", "tmp")
TEMP_UPLOAD_FOLDER = os.path.join(TEMP_ROOT, "uploaded_videos")
TEMP_CAPTURE_FOLDER = os.path.join(TEMP_ROOT, "captured")
TEMP_PLATE_FOLDER = os.path.join(TEMP_CAPTURE_FOLDER, "plates")
TEMP_LIFETIME_SECONDS = int(os.getenv("TEMP_LIFETIME_SECONDS", "1800"))

CORS_ALLOW_ORIGIN_REGEX = os.getenv(
    "CORS_ALLOW_ORIGIN_REGEX",
    r"https://.*\.pages\.dev$|http://localhost:\d+|http://127\.0\.0\.1:\d+"
)


# ==========================================
# DABAS LABS - ROAD RISK AI
# ==========================================

@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        load_models()
        status = get_model_status()
        app.state.model_status = status
        app.state.models_loaded = status["loaded"]
        app.state.model_error = status["error"]
    except Exception as exc:
        app.state.model_status = {"loaded": False, "error": str(exc)}
        app.state.models_loaded = False
        app.state.model_error = str(exc)
    yield


app = FastAPI(
    title="Dabas Labs Road Risk AI",
    description="AI-powered road risk video analysis",
    version=APP_VERSION,
    lifespan=lifespan,
)


# ==========================================
# CORS
# ==========================================

app.add_middleware(

    CORSMiddleware,

    allow_origin_regex=CORS_ALLOW_ORIGIN_REGEX,

    allow_credentials=True,

    allow_methods=["*"],

    allow_headers=["*"]

)


# ==========================================
# TEMP FILE STORAGE
# ==========================================

os.makedirs(TEMP_UPLOAD_FOLDER, exist_ok=True)
os.makedirs(TEMP_CAPTURE_FOLDER, exist_ok=True)
os.makedirs(TEMP_PLATE_FOLDER, exist_ok=True)


def cleanup_temp_files(paths):
    if not paths:
        return

    def _delete():
        for path in paths:
            try:
                if path and os.path.exists(path):
                    os.remove(path)
            except Exception:
                continue

    timer = threading.Timer(TEMP_LIFETIME_SECONDS, _delete)
    timer.daemon = True
    timer.start()


UPLOAD_FOLDER = TEMP_UPLOAD_FOLDER


# ==========================================
# HOME
# ==========================================

@app.get("/")
def home():

    return {
        "status": "online",
        "service": "Dabas Labs Road Risk AI",
        "version": APP_VERSION,
        "models_loaded": getattr(app.state, "models_loaded", False),
    }


@app.get("/health")
def health():
    return {
        "status": "ok" if getattr(app.state, "models_loaded", False) else "degraded",
        "service": "Dabas Labs Road Risk AI",
        "version": APP_VERSION,
        "models_loaded": getattr(app.state, "models_loaded", False),
        "error": getattr(app.state, "model_error", None),
    }


# ==========================================
# ANALYZE VIDEO
# ==========================================

@app.post("/analyze-video")
async def analyze_uploaded_video(
    video: UploadFile = File(...)
):
    allowed_extensions = [".mp4", ".avi", ".mov", ".mkv"]
    extension = os.path.splitext(video.filename or "")[1].lower()

    if extension not in allowed_extensions:
        raise HTTPException(status_code=400, detail="Unsupported video format")

    if video.size and video.size > MAX_FILE_SIZE_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"File exceeds {MAX_FILE_SIZE_MB}MB limit",
        )

    file_id = str(uuid.uuid4())
    filename = file_id + extension
    video_path = os.path.join(UPLOAD_FOLDER, filename)

    try:
        with open(video_path, "wb") as buffer:
            shutil.copyfileobj(video.file, buffer)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Could not save uploaded video: {str(exc)}")

    print("\n================================")
    print("VIDEO RECEIVED")
    print("================================")
    print("File:", video.filename)

    try:
        analysis = analyze_video(video_path)
    except Exception as error:
        print("AI ERROR:", error)
        raise HTTPException(status_code=500, detail=str(error))

    return {
        "status": "completed",
        "filename": video.filename,
        "analysis": analysis,
        "version": APP_VERSION,
    }