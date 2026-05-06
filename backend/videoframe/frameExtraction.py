import ffmpeg
from pathlib import Path
import json
import re

import torch
import numpy as np
import onnxruntime as ort
from PIL import Image
from sentence_transformers import SentenceTransformer
from transformers import BlipProcessor, BlipForConditionalGeneration
from transformers import pipeline
from transformers import AutoImageProcessor, AutoModelForObjectDetection
#import cv2
from ultralytics import YOLO
import matplotlib.pyplot as plt
from backend.stt.whispercpp import run_whispercpp
from backend.utils.audio import extract_audio_wav
from backend.utils.paths import MODELS_DIR, OUTPUTS_DIR, UPLOADS_DIR 
from backend.config import WHISPER_EXE
from transformers import Blip2Processor, Blip2ForConditionalGeneration
from transformers import AutoProcessor, AutoModelForCausalLM
from transformers import AutoModelForImageTextToText
from transformers import AutoModelForCausalLM
from transformers import CLIPProcessor, CLIPModel
from transformers import AutoProcessor, SiglipVisionModel
from transformers import VisionEncoderDecoderModel, ViTImageProcessor, AutoTokenizer

VIT_GPT2_MODEL = None
VIT_GPT2_PROCESSOR = None
VIT_GPT2_TOKENIZER = None


vectormodel = SentenceTransformer('all-MiniLM-L6-v2')
BLIP_MODEL = None
BLIP_PROCESSOR = None
PIPE_PROCESSOR = None
PIPE_MODEL = None
DETECTION_SESSION = None
BLIP2_MODEL = None
BLIP2_PROCESSOR = None
GIT_MODEL = None
GIT_PROCESSOR = None
MOLMO_MODEL = None
MOLMO_PROCESSOR = None
SIGLIP_MODEL = None
SIGLIP_PROCESSOR = None
CLIP_MODEL = None
CLIP_PROCESSOR = None
YOLO_MODEL = None
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

def load_blip():
    global BLIP_MODEL, BLIP_PROCESSOR
    if BLIP_MODEL is None:
        print("Initializing BLIP model...")
        BLIP_PROCESSOR = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
        BLIP_MODEL = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base")
        device = "cuda" if torch.cuda.is_available() else "cpu"
        BLIP_MODEL.to(device)
    return BLIP_MODEL, BLIP_PROCESSOR, BLIP_MODEL.device



def use_blip_batch(imgs):
    model, processor, device = load_blip()
    inputs = processor(images=imgs, return_tensors="pt").to(device)
    with torch.no_grad():
        generated_ids = model.generate(**inputs)
    return processor.batch_decode(generated_ids, skip_special_tokens=True)


def load_git():
    global GIT_MODEL, GIT_PROCESSOR
    if GIT_MODEL is None:
        print("Loading GIT model...")
        model_id = "microsoft/git-base"
        GIT_PROCESSOR = AutoProcessor.from_pretrained(model_id)
        GIT_MODEL = AutoModelForCausalLM.from_pretrained(model_id)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        GIT_MODEL.to(device)
    return GIT_MODEL, GIT_PROCESSOR

def use_git_batch(imgs):
    print("Running GIT batch captioning...")
    model, processor = load_git()
    device = next(model.parameters()).device
    inputs = processor(images=imgs, return_tensors="pt").to(device)
    with torch.no_grad():
        generated_ids = model.generate(**inputs, max_new_tokens=50)
    return processor.batch_decode(generated_ids, skip_special_tokens=True)

def load_vit_gpt2():
    global VIT_GPT2_MODEL, VIT_GPT2_PROCESSOR, VIT_GPT2_TOKENIZER
    if VIT_GPT2_MODEL is None:
        print("Loading ViT-GPT2 (Standard VLM)...")
        model_id = "nlpconnect/vit-gpt2-image-captioning"
        
        VIT_GPT2_PROCESSOR = ViTImageProcessor.from_pretrained(model_id)
        VIT_GPT2_TOKENIZER = AutoTokenizer.from_pretrained(model_id)
        VIT_GPT2_MODEL = VisionEncoderDecoderModel.from_pretrained(model_id).to(DEVICE)
        
    return VIT_GPT2_MODEL, VIT_GPT2_PROCESSOR, VIT_GPT2_TOKENIZER

def use_vit_gpt2_batch(imgs):
    model, processor, tokenizer = load_vit_gpt2()
    
    # Preprocess images
    pixel_values = processor(images=imgs, return_tensors="pt").pixel_values.to(DEVICE)

    with torch.no_grad():
        # Set generation parameters for better results
        output_ids = model.generate(
            pixel_values, 
            max_length=16, 
            num_beams=4, 
            return_dict_in_generate=True
        ).sequences

    # Decode the IDs back into text
    preds = tokenizer.batch_decode(output_ids, skip_special_tokens=True)
    return [p.strip() for p in preds]

def load_yolo():
    global YOLO_MODEL
    if YOLO_MODEL is None:
        print("Loading YOLO model into memory...")
        YOLO_MODEL = YOLO("yolo11n.pt") 
    return YOLO_MODEL

def load_pipe():
    global PIPE_PROCESSOR, PIPE_MODEL
    if PIPE_MODEL is None:
        # Using a high-performance SSD variant (MobileNetV2 backbone)
        model_id = "facebook/detr-resnet-50"
        PIPE_PROCESSOR = AutoImageProcessor.from_pretrained(model_id)
        PIPE_MODEL = AutoModelForObjectDetection.from_pretrained(model_id, torch_dtype="auto")
        device = "cuda" if torch.cuda.is_available() else "cpu"
        PIPE_MODEL.to(device)
    return PIPE_PROCESSOR, PIPE_MODEL

#Object detection models &&&&&&&&&&&&&
def use_yolo_batch(imgs):
    # Now it pulls from the global variable instead of re-reading the .pt file
    model = load_yolo() 
    
    print("Running YOLO batch inference...")
    results = model(imgs, verbose=False, conf=0.25)
    batch_output = []
    for r in results:
        dets = []
        for box in r.boxes:
            cls_id = int(box.cls[0])
            dets.append({
                "label": r.names[cls_id],
                "confidence": round(float(box.conf[0]), 2),
                "box": [round(x, 1) for x in box.xyxy[0].tolist()]
            })
        batch_output.append(dets)
    return batch_output

def use_pipe_batch(imgs):
    print("Running DETr batch inference...")
    proc, model = load_pipe()
    device = next(model.parameters()).device
    inputs = proc(images=imgs, return_tensors="pt").to(device)
    with torch.no_grad():
        outputs = model(**inputs)
    target_sizes = torch.tensor([img.size[::-1] for img in imgs]).to(device)
    results = proc.post_process_object_detection(outputs, target_sizes=target_sizes, threshold=0.25)
    
    batch_output = []
    for res in results:
        dets = []
        for score, label, box in zip(res["scores"], res["labels"], res["boxes"]):
            dets.append({
                "label": model.config.id2label[label.item()],
                "confidence": round(float(score), 2),
                "box": [round(float(x), 1) for x in box.tolist()]
            })
        batch_output.append(dets)
    return batch_output

def parse_srt(srt_path: Path):
    """Simple parser to get start, end, and text from SRT."""
    if not srt_path.exists():
        return []
    
    content = srt_path.read_text(encoding='utf-8')
    segments = []
    # Regex to find timestamp blocks and the text following them
    pattern = re.compile(r'(\d{2}:\d{2}:\d{2},\d{3}) --> (\d{2}:\d{2}:\d{2},\d{3})\n(.*?)(?=\n\n|\Z)', re.DOTALL)
    
    def to_sec(ts):
        h, m, s = ts.replace(',', '.').split(':')
        return int(h) * 3600 + int(m) * 60 + float(s)

    for match in pattern.finditer(content):
        segments.append({
            "start": to_sec(match.group(1)),
            "end": to_sec(match.group(2)),
            "text": match.group(3).replace('\n', ' ').strip()
        })
    return segments

import time # Add this at the top of your file

def extract_all_frames(video_path, frames_dir, scale_width: int | None = 640, fps=0.1):
    """Fastest extraction: one FFmpeg pass with a small wait for disk sync."""
    if frames_dir.exists():
        # Optional: Clear old frames to avoid mixing videos
        for f in frames_dir.glob("*.jpg"):
            f.unlink()
    else:
        frames_dir.mkdir(parents=True, exist_ok=True)

    try:
        (
            ffmpeg
            .input(str(video_path))
            .filter('fps', fps=fps)
            .filter('scale', scale_width, -2)
            .output(str(frames_dir / "frame_%06d.jpg"), q=2)
            .run(overwrite_output=True, quiet=True)
        )
        # Small delay to ensure Windows OS has finalized the files on disk
        time.sleep(0.5) 
        
    except ffmpeg.Error as e:
        print(f"FFmpeg Error: {e}")
        return []

    # Get the actual files that exist on disk
    extracted = sorted(list(frames_dir.glob("*.jpg")))
    print(f"FFmpeg extraction complete. Found {len(extracted)} frames.")
    return extracted


def extract_frames(video_path, run_dir, video_name, subtitle_segments=None, scale_width=640, fps=0.1, batch_size=4):
    subtitle_segments = subtitle_segments or []
    frames_dir = run_dir / "frames"
    
    print(f"--- Starting extraction for: {video_name} ---")
    
    # 1. Extract images using FFmpeg
    frame_paths = extract_all_frames(video_path, frames_dir, scale_width=scale_width, fps=fps)
    
    if not frame_paths:
        print("Error: No frames extracted. Check FFmpeg logs.")
        return [], None

    manifest = []
    num_frames = len(frame_paths)
    print(f"Processing {num_frames} frames in batches of {batch_size}...")
    
    # 2. Process in batches
    for i in range(0, num_frames, batch_size):
        end_idx = min(i + batch_size, num_frames)
        chunk_paths = frame_paths[i : end_idx]
        
        # Load and convert images once per batch
        imgs = [Image.open(p).convert("RGB") for p in chunk_paths]
        
        try:
            # Run Inference
            all_objects = use_yolo_batch(imgs)
            all_descriptions = use_blip_batch(imgs)

            
            # Zip results together with the original chunk paths
            for j, (objs, description) in enumerate(zip(all_objects, all_descriptions)):
                curr_frame_idx = i + j
                ts = curr_frame_idx / fps
                
                # Sync Transcript (Window of 3 seconds)
                nearby_text = " ".join([
                    s["text"] for s in subtitle_segments 
                    if s["start"] <= (ts + 1.5) and s["end"] >= (ts - 1.5)
                ]).strip()
                
                
                # Create relative path for the manifest
                relative_path = str(chunk_paths[j].relative_to(run_dir))
                obj_labels = ", ".join([o['label'] for o in objs]) if isinstance(objs, list) else ""
                combined_text = f"{description}; Objects: {obj_labels}; Transcript: {nearby_text}"
                vector = vectormodel.encode(combined_text).tolist()
                
                manifest.append({
                    "frame_idx": curr_frame_idx,
                    "timestamp_sec": round(ts, 2),
                    "file_path": relative_path,
                    "transcript": nearby_text,
                    "objects": objs,
                    "description": description,
                    "embedding": vector  # Must be a list, not a torch.Tensor
                })
                
        except Exception as e:
            print(f"Error during inference at frame {i}: {e}")
            # Continue to next batch or break depending on your preference
            continue

    # 3. Final Save
    manifest_path = run_dir / "video_manifest.json"
    print(f"Saving manifest to {manifest_path}...")
    
    try:
        with open(manifest_path, 'w', encoding='utf-8') as f:
            json.dump(manifest, f, indent=4)
        print("Successfully saved manifest.")
    except TypeError as e:
        print(f"JSON Serialization Error: {e}")
        print("Tip: Check if 'embedding' is still a Tensor. It must be a list.")
    
    return manifest, manifest_path