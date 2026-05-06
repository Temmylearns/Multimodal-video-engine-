import uuid
from pathlib import Path
from fastapi import FastAPI, UploadFile, File, HTTPException, requests
from fastapi.middleware.cors import CORSMiddleware
import requests
from backend.utils.paths import ensure_dirs, UPLOADS_DIR, OUTPUTS_DIR, MODELS_DIR
from backend.utils.audio import extract_audio_wav
from backend.stt.whispercpp import run_Canary_nvidia, run_whispercpp, run_vosk
from backend.videoframe.frameExtraction import extract_frames, parse_srt
from backend.scripts.jsonTable import getVideoContext, ask_remote_llm   
from backend.scripts.jsonTable import upload_json_to_db


# This is the fastAPI server wrapper

app = FastAPI(title="Lecture Video Transcriber (local)")
DB_URL = "postgresql+psycopg://myuser:mypassword@localhost:5432/mydatabase"

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],   # dev
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


# starts with the server starts and starts up thr folders structure 
@app.on_event("startup")
def startup():
    ensure_dirs()
    print(f"Server started. Upload videos to: {UPLOADS_DIR}")

@app.get("/health")
def health():
    return {"status": "ok"}

@app.get("/models")
def list_models():
    # Lists available ggml model files you put in /models
    models = [p.name for p in MODELS_DIR.glob("*.bin")]
    return {"models": models}

@app.post("/upload")
async def upload_video(file: UploadFile = File(...)):
    ensure_dirs()
    #normalaizes the filepath to .mp4 or defaults it to .mp4 
    ext = Path(file.filename).suffix.lower() or ".mp4"
    base = "whisper-ll-gitbase"
    # its creating the uuid for the audio 
    sub = file.filename.replace(".mp4", "")
    print(sub)
    #run_id = sub + str(uuid.uuid4())[:8] 
    video_id = str(uuid.uuid4())[:8]
    #this is basically "uploads/a3f91c2b.mp4"
    save_path = UPLOADS_DIR / f"{video_id}{ext}"

    with save_path.open("wb") as f:
        # this is basically saying read it small small
        while chunk := await file.read(1024 * 1024):
            f.write(chunk)
# then it returns the video ID and the saved path. 
    return {"video_id": video_id, "path": str(save_path)}

@app.post("/transcribe/{video_id}")
def transcribe_video(video_id: str, model: str = "ggml-small.bin", language: str = "auto"):
    ensure_dirs()

    # Find the uploaded video by     prefix
    matches = list(UPLOADS_DIR.glob(f"{video_id}.*"))
    print("These are the matches in a list", matches)
    if not matches:
        raise HTTPException(status_code=404, detail="Video not found. Upload first.")
    video_path = matches[0]
    # this is looking for the model path 
    model_path = MODELS_DIR / model
    if not model_path.exists():
        raise HTTPException(status_code=400, detail=f"Model not found in /models: {model}")

    run_dir = OUTPUTS_DIR / video_id

    wav_path = run_dir / "audio.wav"

    # 1) Extract audio only when someone calls the transcribe endpoint
    extract_audio_wav(video_path, wav_path)

    # 2) Run whisper.cpp audio turns into text!
    outputs = run_whispercpp(
        model_path=model_path,
        wav_path=wav_path,
        out_dir=run_dir,
        language=language,
        threads=4,
    )

   # outputs = run_vosk(wav_path, out_dir=run_dir)
    print("we are using the vosk model for transcription")
    subtitle_segments = parse_srt(Path(outputs["srt"]))
#then it extracts the frames and creates the manifest file
    manifest, manifest_path = extract_frames(
        video_path,  
        run_dir, 
        video_path.name, 
        subtitle_segments= subtitle_segments,
        scale_width=640
    )

    print("this is the json path ", manifest_path)
    #then it uploads the manifest file to the database
    try:
        upload_json_to_db(manifest_path)
    except Exception as e:
        print(f"Database Upload Failed: {e}")
        raise HTTPException(status_code=500, detail="Manifest generated but DB upload failed")

    return {
        "video_id": video_id,
        "audio_wav": str(wav_path),
        "outputs": {k: str(v) for k, v in outputs.items() if k != "stdout"},
        "manifest_path": str(manifest_path),
        "manifest": manifest,  
    }


# --- 4. THE API ENDPOINT FOR INSOMNIA ---
@app.post("/ask")
async def ask_video(payload: dict):
    user_query = payload.get("question") or payload.get("query")
    if not user_query:
        raise HTTPException(status_code=400, detail="Missing 'question' in json body.")
    
    try:
        context_data = getVideoContext(user_query)
        answer = ask_remote_llm(user_query)
        return {
            "query": user_query,
            "answer": answer,
            "debug_context": context_data
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))