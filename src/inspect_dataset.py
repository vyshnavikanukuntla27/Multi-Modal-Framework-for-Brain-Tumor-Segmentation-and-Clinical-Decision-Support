import h5py
import os
import numpy as np

dataset_folder = "BraTS2020_training_data/content/data"

for file_name in sorted(os.listdir(dataset_folder)):
    if file_name.endswith(".h5"):

        file_path = os.path.join(dataset_folder, file_name)

        with h5py.File(file_path, "r") as file:
            image = file["image"][:]
            mask = file["mask"][:]

            image_max = np.max(image)
            mask_values = np.unique(mask)

            if image_max > 0 and len(mask_values) > 1:

                print("\nFound useful slice!")
                print("File:", file_name)

                print("Image shape:", image.shape)
                print("Image dtype:", image.dtype)
                print("Image min:", np.min(image))
                print("Image max:", np.max(image))

                print("\nMask shape:", mask.shape)
                print("Mask dtype:", mask.dtype)
                print("Mask unique values:", mask_values)

                break