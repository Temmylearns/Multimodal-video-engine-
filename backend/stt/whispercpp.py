from pathlib import Path
import subprocess
from backend.config import MODELS_DIR, WHISPER_EXE
import wave
import json
from vosk import Model, KaldiRecognizer, SetLogLevel
import nemo.collections.asr as nemo_asr
# print("Loading Canary Model...")
# CANARY_MODEL = nemo_asr.models.ASRModel.from_pretrained("nvidia/parakeet-ctc-0.6b")
# print("Canary Model Ready.")
#this is a wrapper around the whisper.cpp CLi that runs transcription and returns 
#where the transcript files were written. 
def run_whispercpp(
    model_path: Path,
    wav_path: Path,
    out_dir: Path,
    language: str = "auto",
    threads: int = 4,
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)

    # IMPORTANT: flags vary by whisper.cpp build.
    # This is a starter; we may tweak after you confirm the working CLI flags.
    cmd = [
        str(WHISPER_EXE),
        "-m", str(model_path),
        "-f", str(wav_path),
        "-t", str(threads),
        "-of", str(out_dir / "transcript"),
        "-otxt",
        "-osrt",
        "-ovtt",
    ]

    if language != "auto":
        cmd += ["-l", language]

    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        msg = (proc.stderr or "").strip()  #cleaned error output
        out = (proc.stdout or "").strip()  #cleaned normal output 
        raise RuntimeError(
            "whisper.cpp failed.\n"
            f"Return code: {proc.returncode}\n"
            f"Command: {' '.join(cmd)}\n\n"
            f"STDERR:\n{msg[:4000]}\n\n"
            f"STDOUT:\n{out[:4000]}"
        )

    expected = [
        out_dir / "transcript.txt",
        out_dir / "transcript.srt",
        out_dir / "transcript.vtt",
    ]

    missing = [p for p in expected if not p.exists()]
    if missing:
        raise RuntimeError(f"Missing output files: {missing}")

    return {
        "txt": out_dir / "transcript.txt",
        "srt": out_dir / "transcript.srt",
        "vtt": out_dir / "transcript.vtt",
        "stdout": proc.stdout,
    }


def run_vosk(wav_path: Path, out_dir: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    SetLogLevel(-1) 
    model_path = MODELS_DIR / "vosk-model-small-en-us-0.15"
    model = Model(str(model_path))

    with wave.open(str(wav_path), "rb") as wf:
        rec = KaldiRecognizer(model, wf.getframerate())
        rec.SetWords(True)

        all_words = []
        while True:
            data = wf.readframes(4000)
            if len(data) == 0:
                break
            if rec.AcceptWaveform(data):
                res = json.loads(rec.Result())
                if "result" in res:
                    all_words.extend(res["result"])

        final_res = json.loads(rec.FinalResult())
        if "result" in final_res:
            all_words.extend(final_res["result"])

    # --- Sentence Grouping Logic ---
    sentences = []
    if all_words:
        current_sentence = [all_words[0]]
        
        for i in range(1, len(all_words)):
            prev_word = all_words[i-1]
            curr_word = all_words[i]
            
            # Group if: 
            # 1. Silence gap < 0.7s AND 2. Current group < 15 words
            gap = curr_word["start"] - prev_word["end"]
            if gap > 0.7 or len(current_sentence) >= 15:
                sentences.append({
                    "start": current_sentence[0]["start"],
                    "end": current_sentence[-1]["end"],
                    "text": " ".join([w["word"] for w in current_sentence])
                })
                current_sentence = [curr_word]
            else:
                current_sentence.append(curr_word)
        
        # Catch the final group
        if current_sentence:
            sentences.append({
                "start": current_sentence[0]["start"],
                "end": current_sentence[-1]["end"],
                "text": " ".join([w["word"] for w in current_sentence])
            })

    # --- Generate TXT ---
    full_transcript = " ".join([s["text"] for s in sentences])
    txt_path = out_dir / "transcript.txt"
    txt_path.write_text(full_transcript, encoding="utf-8")

    # --- Generate SRT ---
    def _fmt_srt(seconds):
        h = int(seconds // 3600)
        m = int((seconds % 3600) // 60)
        s = seconds % 60
        # SRT uses comma for milliseconds: HH:MM:SS,mmm
        return f"{h:02}:{m:02}:{s:06.3f}".replace(".", ",")

    srt_path = out_dir / "transcript.srt"
    srt_lines = []
    for i, s in enumerate(sentences, 1):
        srt_lines.append(str(i))
        srt_lines.append(f"{_fmt_srt(s['start'])} --> {_fmt_srt(s['end'])}")
        srt_lines.append(s['text'])
        srt_lines.append("") # Blank line separator
    
    srt_path.write_text("\n".join(srt_lines), encoding="utf-8")

    return {
        "txt": txt_path,
        "srt": srt_path,
        "stdout": f"Successfully created TXT and SRT with {len(sentences)} segments."
    }

def run_Canary_nvidia(wav_path: Path, out_dir: Path) -> dict:
    # results is a list. For Parakeet, each item in the list is a Hypothesis object.
    results = CANARY_MODEL.transcribe([str(wav_path)], verbose=True)
    
    # 1. Extract the text string from the Hypothesis object
    # If it's a Hypothesis object, get .text. If it's already a string, use it as is.
    result_obj = results[0]
    if hasattr(result_obj, 'text'):
        transcript_text = result_obj.text
    else:
        transcript_text = str(result_obj)

    # 2. Save the TXT file (This will now work because it's a string!)
    txt_path = out_dir / "transcript.txt"
    txt_path.write_text(transcript_text, encoding="utf-8")

    # 3. Handle SRT segments
    # Parakeet CTC doesn't give timestamps by default. 
    # We'll create one big segment so 
    # ur 'parse_srt' doesn't crash.
    srt_path = out_dir / "transcript.srt"
    
    # Check if timestamps exist (usually they won't in basic CTC mode)
    if hasattr(result_obj, 'timestamp') and result_obj.timestamp:
        segments = result_obj.timestamp['segment']
        # ... your existing SRT formatting loop ...
    else:
        # Fallback: Create a single subtitle for the whole video
        srt_content = f"1\n00:00:00,000 --> 00:00:30,000\n{transcript_text}\n\n"
        srt_path.write_text(srt_content, encoding="utf-8")

    return {
        "txt": txt_path,
        "srt": srt_path,
        "stdout": "Successfully transcribed using Parakeet."
    }