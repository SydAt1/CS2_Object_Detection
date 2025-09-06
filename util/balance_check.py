import os

# Update these paths for your dataset
train_labels = r"D:\project\cs_object_detection\cs2_dataset\labels\train"
val_labels   = r"D:\project\cs_object_detection\cs2_dataset\labels\val"

ct_count, t_count, empty_files = 0, 0, 0

def scan_labels(path):
    global ct_count, t_count, empty_files
    if not os.path.exists(path):
        print(f"⚠️ Path not found: {path}")
        return
    for file in os.listdir(path):
        if not file.endswith(".txt"):
            continue
        with open(os.path.join(path, file), "r") as f:
            lines = f.readlines()
            if not lines:
                empty_files += 1
            for line in lines:
                parts = line.strip().split()
                if not parts:
                    continue
                cls_id = int(parts[0])
                if cls_id == 0:
                    ct_count += 1
                elif cls_id == 1:
                    t_count += 1

# Scan both train and val
scan_labels(train_labels)
scan_labels(val_labels)

print(f"CT count (0): {ct_count}")
print(f"T count  (1): {t_count}")
print(f"Empty label files: {empty_files}")
