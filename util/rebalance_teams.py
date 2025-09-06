import os, shutil, random

root = r"D:\project\cs_object_detection\cs2_dataset"
images_root = os.path.join(root, "images")
labels_root = os.path.join(root, "labels")

train_images = os.path.join(images_root, "train")
val_images   = os.path.join(images_root, "val")
train_labels = os.path.join(labels_root, "train")
val_labels   = os.path.join(labels_root, "val")

# Output folders
new_train_images = os.path.join(images_root, "train_balanced")
new_val_images   = os.path.join(images_root, "val_balanced")
new_train_labels = os.path.join(labels_root, "train_balanced")
new_val_labels   = os.path.join(labels_root, "val_balanced")

# Reset output dirs
for p in [new_train_images, new_val_images, new_train_labels, new_val_labels]:
    os.makedirs(p, exist_ok=True)
    for f in os.listdir(p):
        os.remove(os.path.join(p, f))

# Collect all pairs
def collect_pairs(img_dir, lbl_dir):
    pairs = []
    for file in os.listdir(lbl_dir):
        if not file.endswith(".txt"):
            continue
        img_file = file.replace(".txt", ".jpg")
        img_path = os.path.join(img_dir, img_file)
        lbl_path = os.path.join(lbl_dir, file)
        if os.path.exists(img_path):
            pairs.append((img_path, lbl_path))
    return pairs

pairs = collect_pairs(train_images, train_labels) + collect_pairs(val_images, val_labels)

# Separate by class
ct_pairs, t_pairs = [], []
for img, lbl in pairs:
    with open(lbl, "r") as f:
        classes = {int(line.split()[0]) for line in f if line.strip()}
    if 0 in classes: ct_pairs.append((img, lbl))
    if 1 in classes: t_pairs.append((img, lbl))

# Balance globally (undersample larger class)
min_size = min(len(ct_pairs), len(t_pairs))
random.shuffle(ct_pairs)
random.shuffle(t_pairs)
ct_pairs = ct_pairs[:min_size]
t_pairs = t_pairs[:min_size]

balanced = ct_pairs + t_pairs
random.shuffle(balanced)

# Split 80/20 into train/val
split_idx = int(0.8 * len(balanced))
train_set, val_set = balanced[:split_idx], balanced[split_idx:]

def copy_pairs(pairs, img_dst, lbl_dst):
    for img, lbl in pairs:
        shutil.copy(img, os.path.join(img_dst, os.path.basename(img)))
        shutil.copy(lbl, os.path.join(lbl_dst, os.path.basename(lbl)))

copy_pairs(train_set, new_train_images, new_train_labels)
copy_pairs(val_set, new_val_images, new_val_labels)

print(f"✅ Balanced dataset created!")
print(f"Train: {len(train_set)} images (CT+T)")
print(f"Val:   {len(val_set)} images (CT+T)")
