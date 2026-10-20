# face_cropper.py — REPLACE ENTIRE FILE

from facenet_pytorch import MTCNN
from torchvision import transforms
from PIL import Image
import torch
import cv2

mtcnn = MTCNN(
    image_size=299,        # Xception native size
    margin=30,
    keep_all=False,
    post_process=False,    # Returns [0,255] uint8 tensor
    device='cpu'
)

# Xception normalization (different from ImageNet!)
XCEPTION_NORM = transforms.Compose([
    transforms.Normalize(
        mean=[0.5, 0.5, 0.5],
        std=[0.5, 0.5, 0.5]
    )
])

def crop_faces(frames: list) -> list:
    """
    Returns list of normalized (C,H,W) float tensors ready for Xception.
    """
    face_tensors = []

    for frame in frames:
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb)

        face = mtcnn(pil_img)
        if face is not None:
            face_float = face.float() / 255.0     # [0,1]
            face_norm = XCEPTION_NORM(face_float)  # [-1,1]
            face_tensors.append(face_norm)

    return face_tensors