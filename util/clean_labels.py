import os

# Paths to your labels
train_labels = r"D:\project\cs_object_detection\cs2_dataset\labels\train"
val_labels   = r"D:\project\cs_object_detection\cs2_dataset\labels\val"

def clean_labels(path):
    fixed, removed = 0, 0
    for file in os.listdir(path):
        if not file.endswith(".txt"):
            continue
        file_path = os.path.join(path, file)
        with open(file_path, "r") as f:
            lines = f.readlines()

        new_lines = []
        for line in lines:
            parts = line.strip().split()
            if not parts:
                continue
            cls_id = int(parts[0])
            if cls_id in [0, 1]:   # keep only CT/T
                new_lines.append(line)
            else:
                removed += 1

        # overwrite the file with only valid labels
        with open(file_path, "w") as f:
            f.writelines(new_lines)

        if len(new_lines) < len(lines):
            fixed += 1

    print(f"✅ Cleaned {fixed} files. Removed {removed} invalid labels.")

# Run for both train and val
clean_labels(train_labels)
clean_labels(val_labels)
