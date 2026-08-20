# Dabas Labs Road Risk AI

AI-powered road risk video analysis that detects vehicles, tracks motion, and flags risky driving patterns from uploaded video footage.

## Project structure

- `backend/` – FastAPI API backend
- `src/` – training and inference logic
- `dataset/` – datasets used for training
- `models/` – trained ML artifacts
- `yolo26n.pt` – YOLO object detection weights
- `requirements.txt` – Python dependencies

## Local run

1. Create and activate a virtual environment
   ```bash
   python -m venv venv
   .\venv\Scripts\activate
   ```

2. Install dependencies
   ```bash
   pip install -r requirements.txt
   ```

3. Start the API
   ```bash
   uvicorn backend.main:app --host 0.0.0.0 --port 8000 --reload
   ```

4. Health check
   ```bash
   curl http://localhost:8000/health
   ```

## Frontend integration

The frontend must call the backend API, not the static Pages site directly.

Example API URL to store in the frontend:

```js
const API_URL = 'https://your-backend-url.onrender.com';
```

Upload endpoint:

```txt
POST /analyze-video
FormData field: video
```

## Public deployment architecture

Cloudflare Pages hosts the frontend only. The AI backend must run on a public server such as:

- Render
- Railway
- Fly.io
- Azure Container Apps
- Google Cloud Run

The backend is configured to accept requests from Pages domains through CORS rules in [backend/main.py](backend/main.py).

## GitHub push

```bash
git init
git add .
git commit -m "Initial Road Risk AI backend"
git branch -M main
git remote add origin https://github.com/<your-user>/<your-repo>.git
git push -u origin main
```

## Notes

- This project requires a Python environment with OpenCV, Ultralytics, EasyOCR, and scikit-learn installed.
- The public backend should be kept separate from the static frontend because Cloudflare Pages does not execute Python server code.
