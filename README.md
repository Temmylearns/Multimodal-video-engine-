# Multimodal Video Engine

A local video transcription and context search platform built around FastAPI, whisper.cpp, Vosk, YOLO, BLIP, and PostgreSQL with pgvector.

## Problem

A full-time student needs about 15 credits to stay on track for graduation. For STEM disciplines, this translates to 45–60 hours of study per week. Most students do not have time to watch long lecture videos where professors often read from textbooks or slides and only occasionally highlight exam-relevant information. This creates extra work for students because they are being asked to consume the same material twice: once in video form and again in the textbook.

## Solution

This project implements an AI agent system that automates the processing of instructional videos. It converts lecture audio to text using Speech-to-Text (STT), analyzes video frames with object detection and Vision-Language Models (VLMs), stores the extracted knowledge in a searchable database, and connects it with a Large Language Model (LLM). Students can then query course content naturally instead of passively watching long videos, enabling access to targeted information more efficiently. This makes it easier for students to get the details they need for studying, review, and exam preparation.

## What it does

- Accepts video uploads via a FastAPI endpoint
- Extracts audio from uploaded video files and transcribes speech using `whisper.cpp`
- Extracts frames from the video with FFmpeg
- Runs image captioning and object detection on extracted frames
- Builds a JSON manifest with frame metadata, descriptions, detected objects, and vector embeddings
- Stores manifest data in PostgreSQL + `pgvector`
- Answers text questions by searching the stored video semantics and querying a local LLM service

## Repository structure

- `backend/app.py` - FastAPI server with upload, transcribe, and ask endpoints
- `backend/config.py` - model and path configuration for local whisper.cpp and folders
- `backend/utils/paths.py` - path management and directory creation for uploads, outputs, and models
- `backend/utils/audio.py` - video audio extraction helper
- `backend/stt/whispercpp.py` - whisper.cpp wrapper plus Vosk/Nemo ASR helpers
- `backend/videoframe/frameExtraction.py` - frame extraction, image captioning, object detection, manifest generation, and embedding creation
- `backend/scripts/jsonTable.py` - PostgreSQL/pgvector upload and semantic query functions
- `backend/scripts/run_pipeline.py` - standalone pipeline script for local test runs
- `docker-compose.yml` - PostgreSQL service with `pgvector` extension for the local database
- `models/` - local model files directory
- `backend/data/` - runtime storage for uploads and outputs

## Requirements

The project depends on several Python packages and system tools, including but not limited to:

- Python 3.10+
- FastAPI
- Uvicorn
- requests
- ffmpeg-python
- torch
- transformers
- sentence-transformers
- onnxruntime
- pillow
- ultralytics
- matplotlib
- vosk
- nemo-toolkit (`nemo.collections.asr`)
- psycopg2-binary
- python-multipart
- PostgreSQL with `pgvector`

Also install FFmpeg and make sure it is available on the system path.

## Setup

1. Create a Python environment and install dependencies.

```bash
python -m venv .venv
source .venv/Scripts/activate
pip install -r requirements.txt
```

2. Start PostgreSQL with Docker Compose:

```bash
docker compose up -d
```

3. Create required directories if they do not already exist:

```bash
python -c "from backend.utils.paths import ensure_dirs; ensure_dirs()"
```

4. Place local `whisper.cpp` model binaries in `models/` and ensure `backend/config.py` points to the correct `WHISPER_EXE` executable path.

5. Add any additional model files you want to use, for example:

- `models/ggml-small.bin`
- `models/ggml-medium.bin`
- `models/ggml-large.bin`

## Running the API

Start the FastAPI server from the repo root:

```bash
uvicorn backend.app:app --reload --host 0.0.0.0 --port 8000
```

Or use the Python module directly:

```bash
python backend/app.py
```

## API Endpoints

### Health check

- `GET /health`
- Returns `{"status": "ok"}`

### List available models

- `GET /models`
- Lists `.bin` model files inside `models/`

### Upload a video

- `POST /upload`
- Form field: `file` (video file)
- Returns JSON with `video_id` and saved path

### Transcribe a video

- `POST /transcribe/{video_id}`
- Query params:
  - `model` (default: `ggml-small.bin`)
  - `language` (default: `auto`)
- Process:
  1. Finds the uploaded video by ID
  2. Extracts audio to `backend/data/outputs/{video_id}/audio.wav`
  3. Runs `whisper.cpp` transcription
  4. Extracts video frames and generates a manifest
  5. Uploads manifest records to PostgreSQL

### Ask about video content

- `POST /ask`
- JSON body requires `question` or `query`
- Searches `video_manifest` by embedding similarity
- Sends the query plus video context to a local LLM at `http://127.0.0.1:1234/v1/chat/completions`

## API usage examples

Upload a video:

```bash
curl -X POST "http://127.0.0.1:8000/upload" \
  -F "file=@/path/to/video.mp4"
```

Transcribe the uploaded video:

```bash
curl -X POST "http://127.0.0.1:8000/transcribe/{video_id}?model=ggml-small.bin&language=auto"
```

Ask a question about the video:

```bash
curl -X POST "http://127.0.0.1:8000/ask" \
  -H "Content-Type: application/json" \
  -d '{"question":"What is happening in the video?"}'
```

## Standalone pipeline

`backend/scripts/run_pipeline.py` can be used as a local pipeline driver for a hardcoded video name.

```bash
python backend/scripts/run_pipeline.py
```

Update the `video_name` variable in the script to point to an uploaded file in `backend/data/uploads/`.

## Database

The project uses PostgreSQL and expects a `video_manifest` table with these columns:

- `frame_idx`
- `timestamp_sec`
- `file_path`
- `transcript`
- `objects`
- `description`
- `embedding VECTOR(768)`

The table is created automatically by `backend/scripts/jsonTable.py` when `upload_json_to_db()` runs.

## Notes

- Large video and audio files should not be committed to Git.
- The repo already ignores `backend/data/` and common model/media file extensions.
- The `ask` endpoint expects a remote or local LLM service running on `127.0.0.1:1234`.
- Update `backend/config.py` if your `whisper.cpp` binary path differs.

## Recommended next steps

- Add a `requirements.txt` or `pyproject.toml` for reproducible dependency management
- Add a simple frontend or Postman collection to interact with the API
- Secure the FastAPI endpoints before exposing the service publicly
