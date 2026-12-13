import h5py
import numpy as np
import os

dataset_folder = "BraTS2020_training_data/content/data"

files = [
    f for f in os.listdir(dataset_folder)
    if f.endswith(".h5")
]

print("Total H5 files:", len(files))

# Check only first 20 files
sample_files = files[:20]

tumor_slices = 0
empty_slices = 0

for file_name in sample_files:

    file_path = os.path.join(dataset_folder, file_name)

    with h5py.File(file_path, "r") as file:

        image = file["image"][:]
        mask = file["mask"][:]

    if np.sum(mask) > 0:
        tumor_slices += 1
    else:
        empty_slices += 1

print("\nSample checked:", len(sample_files))
print("Tumor slices:", tumor_slices)
print("Empty slices:", empty_slices)