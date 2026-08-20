from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware

import os
import shutil
import uuid

from src.live_risk_analyzer import analyze_video


CORS_ALLOW_ORIGIN_REGEX = os.getenv(
    "CORS_ALLOW_ORIGIN_REGEX",
    r"https://.*\.pages\.dev$|http://localhost:\d+|http://127\.0\.0\.1:\d+"
)


# ==========================================
# DABAS LABS - ROAD RISK AI
# ==========================================

app = FastAPI(

    title="Dabas Labs Road Risk AI",

    description=
        "AI-powered road risk video analysis",

    version="1.0"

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
# UPLOAD FOLDER
# ==========================================

UPLOAD_FOLDER = "uploaded_videos"


os.makedirs(

    UPLOAD_FOLDER,

    exist_ok=True

)


# ==========================================
# HOME
# ==========================================

@app.get("/")
def home():

    return {

        "status":
            "online",

        "service":
            "Dabas Labs Road Risk AI",

        "version":
            "1.0"

    }


@app.get("/health")
def health():
    return {
        "status": "ok",
        "service": "Dabas Labs Road Risk AI",
        "models_loaded": True,
    }


# ==========================================
# ANALYZE VIDEO
# ==========================================

@app.post("/analyze-video")
async def analyze_uploaded_video(

    video: UploadFile = File(...)

):


    # --------------------------------------
    # Allowed formats
    # --------------------------------------

    allowed_extensions = [

        ".mp4",

        ".avi",

        ".mov",

        ".mkv"

    ]


    extension = os.path.splitext(

        video.filename

    )[1].lower()


    if extension not in allowed_extensions:

        return {

            "status":
                "error",

            "message":
                "Unsupported video format"

        }


    # --------------------------------------
    # Unique filename
    # --------------------------------------

    file_id = str(
        uuid.uuid4()
    )


    filename = (

        file_id

        +

        extension

    )


    video_path = os.path.join(

        UPLOAD_FOLDER,

        filename

    )


    # --------------------------------------
    # Save video
    # --------------------------------------

    with open(

        video_path,

        "wb"

    ) as buffer:

        shutil.copyfileobj(

            video.file,

            buffer

        )


    print(
        "\n================================"
    )

    print(
        "VIDEO RECEIVED"
    )

    print(
        "================================"
    )

    print(
        "File:",
        video.filename
    )


    # --------------------------------------
    # RUN AI
    # --------------------------------------

    try:

        analysis = analyze_video(

            video_path

        )

    except Exception as error:

        print(
            "AI ERROR:",
            error
        )


        return {

            "status":
                "error",

            "message":
                str(error)

        }


    # --------------------------------------
    # RETURN RESULTS
    # --------------------------------------

    return {

        "status":
            "completed",

        "filename":
            video.filename,

        "analysis":
            analysis

    }