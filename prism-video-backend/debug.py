# save as debug.py in your project root, run: python debug.py
import torch
from transformers import AutoImageProcessor, SiglipForImageClassification
from PIL import Image
import numpy as np

MODEL_NAME = "prithivMLmods/deepfake-detector-model-v1"
processor = AutoImageProcessor.from_pretrained(MODEL_NAME)
model = SiglipForImageClassification.from_pretrained(MODEL_NAME)
model.eval()

# Print the actual label mapping the model was trained with
print("=== id2label ===")
print(model.config.id2label)
print("=== label2id ===")
print(model.config.label2id)