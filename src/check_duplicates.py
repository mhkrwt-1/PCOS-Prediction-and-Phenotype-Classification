
from pathlib import Path
from PIL import Image
import hashlib
from collections import defaultdict

image_folder = Path(
    "data/ultrasound/updated train dataset/images"
)

valid_extensions = {".jpg", ".jpeg", ".png"}

image_files = [
    p for p in image_folder.rglob("*")
    if p.is_file() and p.suffix.lower() in valid_extensions
]

# Group images by their SHA-256 hash
hash_groups = defaultdict(list)

print("Checking images...")

for index, path in enumerate(image_files, start=1):
    try:
        with Image.open(path) as img:
            img.verify()

        # Hash the actual file contents
        file_hash = hashlib.sha256(path.read_bytes()).hexdigest()
        hash_groups[file_hash].append(path.name)

    except Exception as error:
        print(f"Could not process {path.name}: {error}")

    if index % 500 == 0:
        print(f"Processed {index}/{len(image_files)} images")

# Keep only groups containing duplicates
duplicates = {
    file_hash: names
    for file_hash, names in hash_groups.items()
    if len(names) > 1
}

duplicate_file_count = sum(
    len(names) for names in duplicates.values()
)

print("\n========== DUPLICATE IMAGE REPORT ==========")
print("Total images checked:", len(image_files))
print("Unique image contents:", len(hash_groups))
print("Duplicate groups:", len(duplicates))
print("Images belonging to duplicate groups:", duplicate_file_count)

if duplicates:
    print("\nDuplicate filenames:")
    for names in duplicates.values():
        print(names)
else:
    print("\nNo exact duplicate images found.")
