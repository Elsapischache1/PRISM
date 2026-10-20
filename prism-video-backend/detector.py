# detector.py — REPLACE ENTIRE FILE

import torch
import torch.nn.functional as F
from utils.frame_extractor import extract_frames
from utils.face_cropper import crop_faces
from model_loader import MODEL, DEVICE


def analyze_video(video_path: str) -> dict:
    frames = extract_frames(video_path, max_frames=20)
    if not frames:
        return {"error": "Could not read video file"}

    face_tensors = crop_faces(frames)
    if not face_tensors:
        return {"error": "No faces detected in video"}

    fake_scores = []

    with torch.no_grad():
        for face_tensor in face_tensors:
            inp = face_tensor.unsqueeze(0).to(DEVICE)
            logits = MODEL(inp)                        # (1, 2)
            probs = F.softmax(logits, dim=1)
            fake_prob = probs[0][1].item()             # index 1 = FAKE
            fake_scores.append(fake_prob)

    avg_fake_score = sum(fake_scores) / len(fake_scores)
    confidence = round(avg_fake_score * 100, 2)
    is_fake = avg_fake_score >= 0.5

    return {
        "verdict": "DEEPFAKE" if is_fake else "AUTHENTIC",
        "confidence": confidence,
        "frames_analyzed": len(face_tensors),
        "total_frames_sampled": len(frames),
        "raw_score": round(avg_fake_score, 4)
    }