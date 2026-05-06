from re import sub
import uuid
from pathlib import Path

from backend.utils.paths import ensure_dirs, UPLOADS_DIR, OUTPUTS_DIR, MODELS_DIR
from backend.utils.audio import extract_audio_wav
from backend.videoframe.frameExtraction import extract_frames
from backend.stt.whispercpp import run_whispercpp

def main():
    ensure_dirs()

    # 1) Choose input video (put it in data/uploads/)
    video_name = "tarab.mp4"  # change this
    video_path = UPLOADS_DIR / video_name
    if not video_path.exists():
        raise FileNotFoundError(f"Video not found: {video_path}")

    # 2) Create a run folder
    sub = video_name.replace(".mp4", "")
    print(sub)
    run_id = sub + str(uuid.uuid4())[:8] 
    run_dir = OUTPUTS_DIR / run_id 
    run_dir.mkdir(parents=True, exist_ok=True)
    # extract_frames(video_path,  run_id, video_name, scale_width=640)
    # print(f"[OK] frames  extracted")
    # 3) Extract audio
    wav_path = run_dir / "audio.wav"
    extract_audio_wav(video_path, wav_path)
    print(f"[OK] Audio extracted: {wav_path}")



    # # 4) Run whisper.cpp
    # transcript = run_canary_qwen(wav_path, out_dir=run_dir)
    # print(f"[OK] ASR finished. transcript: {transcript}")

    model_path = MODELS_DIR / "ggml-small.bin"               # <- ensure exists

    outputs = run_whispercpp(
        model_path=model_path,
        wav_path=wav_path,
        out_dir=run_dir,
        language="auto",
        threads=4,
    )

    print("[OK] Whisper.cpp finished.")
    print("Expected outputs:")
    for k, v in outputs.items():
        if k != "stdout":
            print(f" - {k}: {v}")

    print(f"\nRun folder: {run_dir}")

if __name__ == "__main__":
    main()
