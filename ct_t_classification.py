import os
import cv2
import numpy as np
import pandas as pd
from ultralytics import YOLO

# Paths
# images_dir = "cs2_dataset/images/train"
# output_labels_dir = "cs2_dataset/labels_ctt"   # new clean folder
unlabeled_dir = "cs2_dataset/unlabeled_val_crops"
images_dir = "cs2_dataset/images/val"      # validation images
output_labels_dir = "cs2_dataset/labels/val"  # validation labels
os.makedirs(output_labels_dir, exist_ok=True)
os.makedirs(unlabeled_dir, exist_ok=True)

# Clean old labels if any
for f in os.listdir(output_labels_dir):
    if f.endswith(".txt"):
        os.remove(os.path.join(output_labels_dir, f))

# Load YOLO (person detection only)
model = YOLO("yolov8s.pt")
results = model.predict(source=images_dir, save_crop=False, classes=[0])

rows = []

def brighten_crop(crop):
    """Brighten crop using CLAHE on HSV value channel"""
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)

    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8,8))
    v = cv2.add(v, 20)  # Increase brightness by adding a constant
    v = np.clip(v, 0, 255).astype(np.uint8)  # Ensure values stay in valid range

    hsv = cv2.merge([h, s, v])
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)

def classify_team_hsv(crop):
    crop = brighten_crop(crop)  # brighten + enhance contrast first

    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)

    # Check brightness after enhancement
    if np.median(v) < 30:   # lower threshold now
        return -1, 0.0, crop

    mask = s > 50
    hues = h[mask]
    if len(hues) == 0:
        return -1, 0.0, crop

    # Blue = CT
    ct_mask = ((hues >= 90) & (hues <= 140))
    # Warm tones = T
    t_mask = ((hues <= 40) | (hues >= 160))

    ct_ratio = np.sum(ct_mask) / len(hues)
    t_ratio = np.sum(t_mask) / len(hues)

    if ct_ratio > t_ratio:
        return 0, ct_ratio, crop
    else:
        return 1, t_ratio, crop

for r in results:
    img_name = os.path.basename(r.path)
    img_h, img_w = r.orig_shape

    label_file = os.path.join(output_labels_dir, img_name.replace(".jpg", ".txt"))
    with open(label_file, "w") as f:  # overwrite, not append
        for i, box in enumerate(r.boxes):
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            conf = float(box.conf)

            crop = r.orig_img[y1:y2, x1:x2]
            team, team_conf, bright_crop = classify_team_hsv(crop)

            # Save uncertain crops (brightened)
            if team == -1:
                cv2.imwrite(os.path.join(unlabeled_dir, f"{img_name}_p{i}.jpg"), bright_crop)
            else:
                # Save YOLO label (CT=0, T=1 only)
                cx = (x1 + x2) / 2 / img_w
                cy = (y1 + y2) / 2 / img_h
                w = (x2 - x1) / img_w
                h = (y2 - y1) / img_h
                f.write(f"{team} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}\n")

            rows.append([img_name, i, team, team_conf, conf])

# Save CSV log
df = pd.DataFrame(rows, columns=["image", "player_idx", "team", "team_conf", "yolo_conf"])
df.to_csv("team_labels.csv", index=False)
print("✅ Dataset prepared: CT=0, T=1, uncertain=-1 (brightened crops saved)")
