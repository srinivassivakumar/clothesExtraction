import torch
import numpy as np
import cv2
from PIL import Image
from segment_anything import sam_model_registry, SamAutomaticMaskGenerator
import os

# ---------- CONFIG ----------
image_path = "input/outfit1.jpg"           # your full outfit image
output_dir = "output_items"
checkpoint = "sam_vit_h_4b8939.pth"        # your model file
device = "cuda" if torch.cuda.is_available() else "cpu"

# Check if model file exists, if not try alternative location
import os
if not os.path.exists(checkpoint):
    if os.path.exists("models/sam_vit_h_4b8939.pth"):
        checkpoint = "models/sam_vit_h_4b8939.pth"
    else:
        print(f"[ERROR] SAM model not found at {checkpoint}")
        print("Please ensure sam_vit_h_4b8939.pth is in the current directory or models/ folder")
        exit(1)

# ---------- LOAD MODEL ----------
print("[INFO] Loading SAM model...")
sam = sam_model_registry["vit_h"](checkpoint=checkpoint).to(device)
mask_generator = SamAutomaticMaskGenerator(
    model=sam,
    points_per_side=32,
    pred_iou_thresh=0.86,
    stability_score_thresh=0.92,
    min_mask_region_area=5000,  # filter tiny bits
)

# ---------- LOAD IMAGE ----------
image = cv2.imread(image_path)
image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

# ---------- GENERATE MASKS ----------
print("[INFO] Generating masks...")
masks = mask_generator.generate(image_rgb)
print(f"[INFO] Found {len(masks)} segments")

os.makedirs(output_dir, exist_ok=True)

# ---------- SAVE EACH SEGMENT ----------
for i, mask in enumerate(masks):
    seg = mask["segmentation"].astype(np.uint8) * 255
    extracted = cv2.bitwise_and(image_rgb, image_rgb, mask=seg)
    white_bg = np.ones_like(image_rgb, np.uint8) * 255
    white_bg[seg == 255] = extracted[seg == 255]
    out_path = os.path.join(output_dir, f"item_{i+1}.png")
    Image.fromarray(white_bg).save(out_path)

print(f"[DONE] Extracted {len(masks)} clothing items to '{output_dir}/'")
