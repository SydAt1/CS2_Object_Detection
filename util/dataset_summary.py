import os
from collections import Counter

root = r"D:\project\cs_object_detection\cs2_dataset"
splits = {
    "train_balanced": os.path.join(root, "labels", "train_balanced"),
    "val_balanced": os.path.join(root, "labels", "val_balanced"),
}

for split, lbl_path in splits.items():
    counter = Counter()
    total_files = 0
    for file in os.listdir(lbl_path):
        if not file.endswith(".txt"):
            continue
        with open(os.path.join(lbl_path, file), "r") as f:
            lines = f.readlines()
            for line in lines:
                if not line.strip():
                    continue
                cls_id = int(line.split()[0])
                counter[cls_id] += 1
        total_files += 1

    print(f"\n📊 {split}:")
    print(f" - Images with labels: {total_files}")
    print(f" - CT (0): {counter[0]}")
    print(f" - T  (1): {counter[1]}")
