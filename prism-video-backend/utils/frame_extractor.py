import cv2
import numpy as np

def extract_frames(video_path: str, max_frames: int = 20) -> list:
    """
    Extract up to max_frames evenly spaced frames from a video.
    Returns a list of BGR numpy arrays.
    """
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    if total_frames == 0:
        cap.release()
        return []

    # Pick evenly spaced frame indices
    indices = np.linspace(0, total_frames - 1, min(max_frames, total_frames), dtype=int)
    
    frames = []
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if ret:
            frames.append(frame)
    
    cap.release()
    return frames