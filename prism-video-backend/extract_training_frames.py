# save as extract_training_frames.py and run it once

import cv2, os

def extract(video_path, out_folder, max_frames=200):
    os.makedirs(out_folder, exist_ok=True)
    cap = cv2.VideoCapture(video_path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    import numpy as np
    indices = np.linspace(0, total-1, min(max_frames, total), dtype=int)
    for i, idx in enumerate(indices):
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if ret:
            cv2.imwrite(f"{out_folder}/frame_{i:04d}.jpg", frame)
    cap.release()
    print(f"Extracted {i+1} frames → {out_folder}")

extract('fake.mp4', 'data/fake')
extract('real.mp4', 'data/real')