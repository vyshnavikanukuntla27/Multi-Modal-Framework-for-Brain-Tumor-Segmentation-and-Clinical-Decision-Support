import os
import re

dataset_folder = "BraTS2020_training_data/content/data"

files = [
    f for f in os.listdir(dataset_folder)
    if f.endswith(".h5")
]

volumes = set()

for file_name in files:
    match = re.match(r"(volume_\d+)_slice_\d+\.h5", file_name)

    if match:
        volumes.add(match.group(1))

print("Total H5 files:", len(files))
print("Total volumes:", len(volumes))

print("\nFirst 10 volumes:")
for volume in sorted(volumes)[:10]:
    print(volume)