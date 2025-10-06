import os
import sys
import torch
import numpy as np
from torch.utils.data import DataLoader
from torchvision import transforms
from PIL import Image
import logging
import matplotlib.pyplot as plt
import matplotlib

# Add patchcore to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'patchcore'))

import patchcore.backbones
import patchcore.common
import patchcore.patchcore_model
import patchcore.sampler
import patchcore.metrics

logging.basicConfig(level=logging.INFO)
LOGGER = logging.getLogger(__name__)

matplotlib.use('Agg')  # Non-interactive backend


def save_visualization(image_path, heatmap, gt_mask=None, save_dir="results", dataset_name="", backbone_name=""):
    """
    Save visualization with original image, heatmap, and optionally ground truth mask.

    Args:
        image_path: Path to original image
        heatmap: Predicted anomaly heatmap (HxW numpy array)
        gt_mask: Ground truth mask (HxW numpy array), optional
        save_dir: Directory to save results
        dataset_name: Name of dataset (for subfolder organization)
        backbone_name: Name of backbone (for subfolder organization)
    """
    # Load original image
    original_img = Image.open(image_path)
    if original_img.mode != 'RGB':
        original_img = original_img.convert('RGB')
    original_img = np.array(original_img)

    # Determine number of subplots
    has_gt = gt_mask is not None and np.sum(gt_mask) > 0
    n_cols = 3 if has_gt else 2

    # Create figure
    fig, axes = plt.subplots(1, n_cols, figsize=(6*n_cols, 6))
    if n_cols == 2:
        axes = [axes[0], axes[1]]

    # Plot original image
    axes[0].imshow(original_img)
    axes[0].set_title('Original Image', fontsize=14)
    axes[0].axis('off')

    # Plot heatmap overlay
    axes[1].imshow(original_img)
    im = axes[1].imshow(heatmap, cmap='jet', alpha=0.5, vmin=0, vmax=heatmap.max())
    axes[1].set_title('Anomaly Heatmap', fontsize=14)
    axes[1].axis('off')
    plt.colorbar(im, ax=axes[1], fraction=0.046, pad=0.04)

    # Plot ground truth if available
    if has_gt:
        axes[2].imshow(original_img)
        axes[2].imshow(gt_mask, cmap='Reds', alpha=0.5, vmin=0, vmax=1)
        axes[2].set_title('Ground Truth', fontsize=14)
        axes[2].axis('off')

    # Create save directory
    base_name = os.path.basename(image_path)
    defect_type = os.path.basename(os.path.dirname(image_path))
    save_path = os.path.join(save_dir, dataset_name, backbone_name, defect_type)
    os.makedirs(save_path, exist_ok=True)

    # Save figure
    output_file = os.path.join(save_path, base_name.replace('.jpg', '.png').replace('.png', '_viz.png'))
    plt.tight_layout()
    plt.savefig(output_file, dpi=100, bbox_inches='tight')
    plt.close(fig)

    return output_file

class SimpleDataset(torch.utils.data.Dataset):
    def __init__(self, data_dir, split='train', imagesize=224, resize=256):
        self.data_dir = data_dir
        self.split = split
        self.imagesize = imagesize
        self.resize = resize

        # Setup transforms (no CenterCrop to preserve full image)
        # Use resize parameter for processing size
        self.transform_img = transforms.Compose([
            transforms.Resize((self.resize, self.resize)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

        self.transform_mask = transforms.Compose([
            transforms.Resize((self.resize, self.resize)),
            transforms.ToTensor()
        ])

        # Load data paths
        self.data_to_iterate = []
        self._load_data()

    def _load_data(self):
        if self.split == 'train':
            good_dir = os.path.join(self.data_dir, 'train', 'good')
            if os.path.exists(good_dir):
                for img_name in os.listdir(good_dir):
                    img_path = os.path.join(good_dir, img_name)
                    self.data_to_iterate.append([self.data_dir, 'good', img_path, ''])
        else:  # test
            test_dir = os.path.join(self.data_dir, 'test')
            if os.path.exists(test_dir):
                for defect_type in os.listdir(test_dir):
                    defect_dir = os.path.join(test_dir, defect_type)
                    if os.path.isdir(defect_dir):
                        for img_name in os.listdir(defect_dir):
                            img_path = os.path.join(defect_dir, img_name)
                            # Check for ground truth mask
                            base_name = os.path.splitext(img_name)[0]
                            mask_name = base_name + '_mask.png'
                            mask_path = os.path.join(self.data_dir, 'ground_truth', defect_type, mask_name)
                            if not os.path.exists(mask_path):
                                mask_path = ''
                            self.data_to_iterate.append([self.data_dir, defect_type, img_path, mask_path])

    def __len__(self):
        return len(self.data_to_iterate)

    def __getitem__(self, idx):
        classname, anomaly, image_path, mask_path = self.data_to_iterate[idx]

        # Open image and convert to RGB (handles both grayscale and RGB)
        image = Image.open(image_path)
        if image.mode == 'L':  # Grayscale
            image = image.convert('RGB')
        elif image.mode != 'RGB':
            image = image.convert('RGB')
        image = self.transform_img(image)

        if mask_path and os.path.exists(mask_path):
            mask = Image.open(mask_path).convert('L')
            mask = self.transform_mask(mask)
        else:
            mask = torch.zeros([1, self.resize, self.resize])

        return {
            "image": image,
            "mask": mask,
            "is_anomaly": torch.tensor([0 if anomaly == 'good' else 1]),
            "image_path": image_path
        }


def test_patchcore():
    # Configuration
    DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    LOGGER.info(f"Using device: {DEVICE}")

    DATA_PATH = "mySEMdata_gray_680"
    CATEGORY = "carpet"

    # Backbone options and their corresponding layers:
    # - "wideresnet50": ["layer2", "layer3"]
    # - "convnext_base_dinov3": ["stages.2", "stages.3"]
    # - "convnextv2_base_fcmae": ["stages.2", "stages.3"]

    BACKBONE_NAME = "convnext_base_dinov3"
    LAYERS = ["stages.2", "stages.3"]
    RESIZE = 512  # Processing size (resize images to this for inference)
    IMAGESIZE = 680  # Original image size (heatmap will be resized to this)
    BATCH_SIZE = 4

    # Create datasets
    LOGGER.info(f"Loading dataset: {CATEGORY}")
    train_dataset = SimpleDataset(
        os.path.join(DATA_PATH, CATEGORY),
        split='train',
        imagesize=IMAGESIZE,
        resize=RESIZE
    )

    test_dataset = SimpleDataset(
        os.path.join(DATA_PATH, CATEGORY),
        split='test',
        imagesize=IMAGESIZE,
        resize=RESIZE
    )

    train_dataloader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=True
    )

    test_dataloader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=True
    )

    LOGGER.info(f"Train samples: {len(train_dataset)}, Test samples: {len(test_dataset)}")

    # Load backbone
    LOGGER.info(f"Loading backbone: {BACKBONE_NAME}")
    backbone = patchcore.backbones.load(BACKBONE_NAME)
    backbone.name = BACKBONE_NAME

    # Setup PatchCore
    LOGGER.info("Setting up PatchCore...")
    sampler = patchcore.sampler.ApproximateGreedyCoresetSampler(0.1, DEVICE)
    nn_method = patchcore.common.FaissNN(False, 4)

    patchcore_instance = patchcore.patchcore_model.PatchCore(DEVICE)
    patchcore_instance.load(
        backbone=backbone,
        layers_to_extract_from=LAYERS,
        device=DEVICE,
        input_shape=[3, IMAGESIZE, IMAGESIZE],  # Heatmap will be resized to this (original image size)
        pretrain_embed_dimension=1024,
        target_embed_dimension=1024,
        patchsize=3,
        featuresampler=sampler,
        anomaly_scorer_num_nn=1,
        nn_method=nn_method,
    )

    # Training (fit)
    LOGGER.info("Training PatchCore...")
    patchcore_instance.fit(train_dataloader)

    # Testing (predict) with visualization
    LOGGER.info("Testing PatchCore...")
    scores, masks, labels_gt, masks_gt = patchcore_instance.predict(test_dataloader)

    # Save visualizations
    LOGGER.info("Saving visualizations...")
    image_paths = [item[2] for item in test_dataset.data_to_iterate]  # item[2] is image_path
    dataset_name = os.path.basename(DATA_PATH)

    import cv2
    for idx, (img_path, heatmap, gt_mask) in enumerate(zip(image_paths, masks, masks_gt)):
        gt_mask_np = np.array(gt_mask).squeeze()
        # Resize gt_mask to match original image size (IMAGESIZE x IMAGESIZE)
        if gt_mask_np.shape[0] != IMAGESIZE or gt_mask_np.shape[1] != IMAGESIZE:
            gt_mask_np = cv2.resize(gt_mask_np, (IMAGESIZE, IMAGESIZE), interpolation=cv2.INTER_NEAREST)
        gt = gt_mask_np if np.sum(gt_mask_np) > 0 else None
        save_visualization(
            img_path,
            heatmap,
            gt_mask=gt,
            save_dir="results",
            dataset_name=dataset_name,
            backbone_name=BACKBONE_NAME
        )

    LOGGER.info(f"Saved {len(masks)} visualizations to results/{dataset_name}/{BACKBONE_NAME}/")

    # Compute metrics
    LOGGER.info("Computing metrics...")
    anomaly_labels = [label[0] for label in labels_gt]
    auroc = patchcore.metrics.compute_imagewise_retrieval_metrics(
        scores, anomaly_labels
    )["auroc"]

    LOGGER.info(f"Image-level AUROC: {auroc:.3f}")

    # Compute pixel-level metrics if masks available
    if any(np.sum(mask) > 0 for mask in masks_gt):
        # Resize masks_gt to match heatmap size (IMAGESIZE x IMAGESIZE)
        # masks_gt is list of lists from .tolist(), need to convert back to numpy
        import cv2
        masks_gt_resized = []
        for mask_gt in masks_gt:
            mask_gt_np = np.array(mask_gt)  # Convert list to numpy array
            if mask_gt_np.ndim == 3:
                mask_gt_np = mask_gt_np.squeeze()
            if mask_gt_np.ndim == 2 and (mask_gt_np.shape[0] != IMAGESIZE or mask_gt_np.shape[1] != IMAGESIZE):
                mask_resized = cv2.resize(mask_gt_np, (IMAGESIZE, IMAGESIZE), interpolation=cv2.INTER_NEAREST)
            else:
                mask_resized = mask_gt_np
            masks_gt_resized.append(mask_resized)

        pixel_metrics = patchcore.metrics.compute_pixelwise_retrieval_metrics(
            masks, masks_gt_resized
        )
        LOGGER.info(f"Pixel-level AUROC: {pixel_metrics['auroc']:.3f}")
    else:
        LOGGER.info("No pixel-level ground truth available, skipping pixel metrics")

    LOGGER.info("Test completed successfully!")
    return auroc


if __name__ == "__main__":
    test_patchcore()
