
import pandas as pd
import hashlib
from pathlib import Path
from collections import defaultdict

base_path = Path("data/ultrasound/updated train dataset")
image_folder = base_path / "images"

df = pd.read_excel(base_path / "class_label.xlsx")

filename_col = "imagePath"
appearance_col = df.columns[1]
visibility_col = df.columns[2]

# Map Excel filenames to their labels
label_lookup = {}

for _, row in df.iterrows():
    if pd.isna(row[filename_col]):
        continue

    filename = str(row[filename_col]).strip().casefold()

    label_lookup[filename] = (
        row[appearance_col],
        row[visibility_col]
    )

# Group exact duplicate images by SHA-256 hash
hash_groups = defaultdict(list)

for path in image_folder.rglob("*"):
    if path.is_file() and path.suffix.lower() in {
        ".jpg", ".jpeg", ".png"
    }:
        file_hash = hashlib.sha256(path.read_bytes()).hexdigest()
        hash_groups[file_hash].append(path)

duplicate_groups = [
    paths for paths in hash_groups.values()
    if len(paths) > 1
]

print("\n========== DUPLICATE LABEL AUDIT ==========")

consistent = 0
conflicting = 0
unmatched = 0

for paths in duplicate_groups:
    records = []

    for path in paths:
        filename = path.name.casefold()
        labels = label_lookup.get(filename)

        if labels is None:
            unmatched += 1
        else:
            records.append((path.name, labels))

    if len(records) != len(paths):
        print("\nUNMATCHED FILE:", [p.name for p in paths])
        continue

    unique_labels = set(labels for _, labels in records)

    if len(unique_labels) == 1:
        consistent += 1
    else:
        conflicting += 1
        print("\nLABEL CONFLICT:")
        for filename, labels in records:
            print(filename, "->", labels)

print("\n========== SUMMARY ==========")
print("Duplicate groups:", len(duplicate_groups))
print("Groups with matching labels:", consistent)
print("Groups with conflicting labels:", conflicting)
print("Unmatched duplicate files:", unmatched)
