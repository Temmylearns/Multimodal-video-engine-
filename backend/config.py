from pathlib import Path

# CHANGE THIS to your actual whisper.cpp exe path
WHISPER_EXE = Path(r"C:\msys64\ucrt64\bin\whisper-cli.exe")

# Your whisper.cpp models folder
BACKEND_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BACKEND_DIR.parent

MODELS_DIR = PROJECT_DIR / "models"

DATA_DIR = BACKEND_DIR / "data"
UPLOADS_DIR = DATA_DIR / "uploads"
OUTPUTS_DIR = DATA_DIR / "outputs"
