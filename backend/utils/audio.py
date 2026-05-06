from pathlib import Path
import subprocess

#it is used to extract the audio track from the video and converting it to wav 
FFMPEG_EXE = r"C:\Users\Flbte\AppData\Local\Microsoft\WinGet\Packages\Gyan.FFmpeg_Microsoft.Winget.Source_8wekyb3d8bbwe\ffmpeg-8.0.1-full_build\bin\ffmpeg.exe"

def extract_audio_wav(video_path: Path, out_wav_path: Path) -> Path:
    # its ensuring that the path to save the wav exists. 
    out_wav_path.parent.mkdir(parents=True, exist_ok=True)

    cmd = [
        FFMPEG_EXE, "-y",
        "-i", str(video_path),
        "-ar", "16000", # whisper expects 16khz
        "-ac", "1", # whisper require mono
        str(out_wav_path),
    ]
    # it runs ffmpeg command as if from the command line
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg failed:\n{proc.stderr[:4000]}")

    return out_wav_path

import subprocess

def get_frame_rate(video_path):
    cmd = [
        'ffprobe', '-v', 'error',
        '-select_streams', 'v:0',
        '-show_entries', 'stream=avg_frame_rate',
        '-of', 'default=noprint_wrappers=1:nokey=1',
        video_path
    ]
    result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    rate = result.stdout.strip()
    if '/' in rate:
        num, denom = map(float, rate.split('/'))
        return num / denom if denom != 0 else 0
    return float(rate)