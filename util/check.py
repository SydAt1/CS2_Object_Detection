import os
from collections import Counter

# Update these paths
train_labels = r"D:\project\cs_object_detection\cs2_dataset\labels\train"
val_labels   = r"D:\project\cs_object_detection\cs2_dataset\labels\val"

def scan_labels(path):
    counter = Counter()
    invalid_files = []
    if not os.path.exists(path):
        print(f"⚠️ Path not found: {path}")
        return counter, invalid_files

    for file in os.listdir(path):
        if not file.endswith(".txt"):
            continue
        with open(os.path.join(path, file), "r") as f:
            lines = f.readlines()
            for line in lines:
                parts = line.strip().split()
                if not parts:
                    continue
                try:
                    cls_id = int(parts[0])
                except:
                    continue
                counter[cls_id] += 1
                if cls_id > 1:   # invalid class
                    invalid_files.append(file)
    return counter, invalid_files

ct_train, bad_train = scan_labels(train_labels)
ct_val, bad_val = scan_labels(val_labels)

print("Train label class distribution:", ct_train)
print("Val label class distribution:  ", ct_val)

if bad_train or bad_val:
    print("\n⚠️ Invalid class IDs found in files:")
    for f in bad_train + bad_val:
        print(" -", f)
else:
    print("\n✅ All labels are clean (only 0=CT and 1=T).")
