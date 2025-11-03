import os
import torch
from transformers import BlipProcessor, BlipForConditionalGeneration
from PIL import Image

# Device setup
device = "cuda" if torch.cuda.is_available() else "cpu"

# Local model path
model_dir = r"D:\AIDS\cv_job_assignment\cctv\models\blip"

# Load model + processor
processor = BlipProcessor.from_pretrained(model_dir, local_files_only=True)
model = BlipForConditionalGeneration.from_pretrained(model_dir, local_files_only=True).to(device)

# === Image path ===
image_path = r"D:\AIDS\cv_job_assignment\cctv\input\image.png"
image = Image.open(image_path).convert("RGB")

# === No prompt ===
inputs = processor(image, return_tensors="pt").to(device)

# Generate caption
output = model.generate(**inputs, max_new_tokens=80)
caption = processor.decode(output[0], skip_special_tokens=True)

print("\n🧠 Caption:\n", caption)
