"""Calculate mean and std for the dataset."""
import os
import numpy as np
from PIL import Image
from tqdm import tqdm

def calculate_mean_std(data_path):
    """
    Calculate mean and std for all images in the dataset.
    Handles grayscale images converted to RGB (3 identical channels).
    """
    image_paths = []

    # Collect all image paths
    for root, dirs, files in os.walk(data_path):
        for file in files:
            if file.lower().endswith(('.jpg', '.jpeg', '.png')):
                # Skip ground truth masks
                if 'ground_truth' not in root:
                    image_paths.append(os.path.join(root, file))

    print(f"Found {len(image_paths)} images")

    # Calculate mean and std
    pixel_sum = np.zeros(3)
    pixel_squared_sum = np.zeros(3)
    num_pixels = 0

    for img_path in tqdm(image_paths, desc="Processing images"):
        img = Image.open(img_path)

        # Convert to RGB if grayscale
        if img.mode == 'L':
            img = img.convert('RGB')
        elif img.mode != 'RGB':
            img = img.convert('RGB')

        # Convert to numpy array and normalize to [0, 1]
        img_array = np.array(img).astype(np.float32) / 255.0

        # Sum pixel values for each channel
        pixel_sum += img_array.sum(axis=(0, 1))
        pixel_squared_sum += (img_array ** 2).sum(axis=(0, 1))
        num_pixels += img_array.shape[0] * img_array.shape[1]

    # Calculate mean and std
    mean = pixel_sum / num_pixels
    std = np.sqrt(pixel_squared_sum / num_pixels - mean ** 2)

    return mean, std


if __name__ == "__main__":
    data_path = "mySEMdata_gray_680/carpet"

    print(f"Calculating mean and std for: {data_path}")
    mean, std = calculate_mean_std(data_path)

    print("\n" + "="*60)
    print("Results:")
    print("="*60)
    print(f"Mean: [{mean[0]:.3f}, {mean[1]:.3f}, {mean[2]:.3f}]")
    print(f"Std:  [{std[0]:.3f}, {std[1]:.3f}, {std[2]:.3f}]")
    print("\nImageNet values for comparison:")
    print("Mean: [0.485, 0.456, 0.406]")
    print("Std:  [0.229, 0.224, 0.225]")
    print("="*60)
