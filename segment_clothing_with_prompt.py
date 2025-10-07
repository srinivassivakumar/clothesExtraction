import os
import cv2
import torch
import numpy as np
from PIL import Image
from tqdm import tqdm
import clip
import json
from segment_anything import sam_model_registry, SamPredictor

# ---------------- CONFIG ----------------
IMAGE_PATH = "input/outfit2.jpg"
OUTPUT_DIR = "output_items"
SAM_CHECKPOINT = "sam_vit_h_4b8939.pth"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Check if model file exists, if not try alternative location
if not os.path.exists(SAM_CHECKPOINT):
    if os.path.exists("models/sam_vit_h_4b8939.pth"):
        SAM_CHECKPOINT = "models/sam_vit_h_4b8939.pth"
    else:
        print(f"[ERROR] SAM model not found at {SAM_CHECKPOINT}")
        print("Please ensure sam_vit_h_4b8939.pth is in the current directory or models/ folder")
        exit(1)

PATCH_SIZE = 256
STRIDE = 128
DILATION = 30   # expands CLIP box before sending to SAM for better coverage

# ---------------- LOAD MODELS ----------------
print("[INFO] Loading CLIP model...")
clip_model, preprocess = clip.load("ViT-B/32", device=DEVICE)
clip_model.eval()

print("[INFO] Loading SAM model...")
sam = sam_model_registry["vit_h"](checkpoint=SAM_CHECKPOINT).to(DEVICE)
predictor = SamPredictor(sam)

# ---------------- TEXT PROMPTS ----------------
prompts = ["a top clothing item", "a bottom clothing item"]
text_tokens = clip.tokenize(prompts).to(DEVICE)
with torch.no_grad():
    text_features = clip_model.encode_text(text_tokens)
    text_features /= text_features.norm(dim=-1, keepdim=True)

# ---------------- LOAD IMAGE ----------------
image_bgr = cv2.imread(IMAGE_PATH)
if image_bgr is None:
    raise FileNotFoundError(f"Image not found: {IMAGE_PATH}")
image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
H, W, _ = image_rgb.shape
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ---------------- STEP 1: CLIP REGION SCANNING ----------------
print("[INFO] Scanning image with CLIP to locate clothing regions...")

regions = []
for y in range(0, H - PATCH_SIZE, STRIDE):
    for x in range(0, W - PATCH_SIZE, STRIDE):
        crop = image_rgb[y:y+PATCH_SIZE, x:x+PATCH_SIZE]
        clip_in = preprocess(Image.fromarray(crop)).unsqueeze(0).to(DEVICE)
        with torch.no_grad():
            img_feat = clip_model.encode_image(clip_in)
            img_feat /= img_feat.norm(dim=-1, keepdim=True)
            sim = (img_feat @ text_features.T).softmax(dim=-1).cpu().numpy()[0]
        regions.append((x, y, x+PATCH_SIZE, y+PATCH_SIZE, sim[0], sim[1]))

# sort by confidence
regions_sorted_top = sorted(regions, key=lambda r: r[4], reverse=True)
regions_sorted_bottom = sorted(regions, key=lambda r: r[5], reverse=True)

# pick top 3 for each (helps merge multiple garments)
top_boxes = [r[:4] for r in regions_sorted_top[:3]]
bottom_boxes = [r[:4] for r in regions_sorted_bottom[:3]]

print(f"[INFO] CLIP suggested {len(top_boxes)} top regions, {len(bottom_boxes)} bottom regions")

# ---------------- STEP 2: MERGE BOXES ----------------
def merge_boxes(boxes):
    if not boxes: return None
    x1 = min(b[0] for b in boxes)
    y1 = min(b[1] for b in boxes)
    x2 = max(b[2] for b in boxes)
    y2 = max(b[3] for b in boxes)
    return [max(0, x1 - DILATION), max(0, y1 - DILATION),
            min(W, x2 + DILATION), min(H, y2 + DILATION)]

top_box = merge_boxes(top_boxes)
bottom_box = merge_boxes(bottom_boxes)
print(f"[INFO] Final TOP box: {top_box}")
print(f"[INFO] Final BOTTOM box: {bottom_box}")

# ---------------- STEP 3: SAM SEGMENTATION ----------------
predictor.set_image(image_rgb)

def run_sam_on_box(box, label):
    if box is None:
        print(f"[WARN] No {label} box found.")
        return None
    box = np.array(box)
    masks, scores, _ = predictor.predict(box=box, multimask_output=True)
    best_mask = masks[np.argmax(scores)].astype(np.uint8)
    mask_u8 = (best_mask * 255).astype(np.uint8)
    extracted = cv2.bitwise_and(image_rgb, image_rgb, mask=mask_u8)
    white_bg = np.ones_like(image_rgb, np.uint8) * 255
    white_bg[mask_u8 == 255] = extracted[mask_u8 == 255]
    out_path = os.path.join(OUTPUT_DIR, f"{label}_clothing.png")
    Image.fromarray(white_bg).save(out_path)
    print(f"[DONE] Saved {label} clothing → {out_path}")
    return box.tolist()

top_coords = run_sam_on_box(top_box, "top")
bottom_coords = run_sam_on_box(bottom_box, "bottom")

# ---------------- SAVE COORDINATES ----------------
coords = {
    "top_box": top_coords,
    "bottom_box": bottom_coords,
    "image_size": [W, H]
}
json_path = os.path.join(OUTPUT_DIR, "clothing_boxes.json")
with open(json_path, "w") as f:
    json.dump(coords, f, indent=2)

print("\n✅ [COMPLETE] CLIP-guided SAM segmentation finished successfully.")
print(f"Results saved in '{OUTPUT_DIR}/'")
