"""
Feature extraction using MobileNetV2 for Lego assembly quality control.

Extracts 1280-dimensional embeddings from images using the pre-trained
MobileNetV2 backbone (no classification head). Builds a reference database
of per-step feature vectors for similarity matching.
"""

import pickle
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision import models, transforms

# ImageNet normalization (required for MobileNetV2 pre-trained weights)
TRANSFORM = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])


def load_model():
    """Load MobileNetV2 with classification head removed."""
    weights = models.MobileNet_V2_Weights.IMAGENET1K_V1
    model = models.mobilenet_v2(weights=weights)
    # Remove classifier — keep only feature extraction layers
    model.classifier = torch.nn.Identity()
    model.eval()
    return model


def extract_features(model, image_path: str) -> np.ndarray:
    """Extract 1280-dim feature vector from a single image."""
    img = Image.open(image_path).convert("RGB")
    tensor = TRANSFORM(img).unsqueeze(0)  # add batch dim

    with torch.no_grad():
        features = model(tensor)

    return features.squeeze().numpy()


def build_reference_database(
    reference_dir: str = "data/reference",
    output_path: str = "models/reference_features.pkl",
):
    """
    Scan reference_dir for step_N/ subdirectories, extract features from
    every image in each, and save the database as a pickle file.

    Database format:
    {
        "step_1": {
            "features": np.ndarray of shape (num_images, 1280),
            "centroid": np.ndarray of shape (1280,),
            "files": [list of filenames],
        },
        ...
    }
    """
    ref_path = Path(reference_dir)
    model = load_model()
    database = {}

    step_dirs = sorted(ref_path.glob("step_*"))
    if not step_dirs:
        print(f"No step_* directories found in {ref_path}")
        return

    for step_dir in step_dirs:
        images = sorted(
            p for p in step_dir.iterdir()
            if p.suffix.lower() in (".jpg", ".jpeg", ".png")
        )
        if not images:
            print(f"  {step_dir.name}: no images found, skipping")
            continue

        features_list = []
        filenames = []
        for img_path in images:
            feat = extract_features(model, str(img_path))
            features_list.append(feat)
            filenames.append(img_path.name)

        features_array = np.stack(features_list)
        centroid = features_array.mean(axis=0)
        # L2-normalize centroid for cosine similarity later
        centroid = centroid / np.linalg.norm(centroid)

        database[step_dir.name] = {
            "features": features_array,
            "centroid": centroid,
            "files": filenames,
        }
        print(f"  {step_dir.name}: {len(images)} images processed")

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "wb") as f:
        pickle.dump(database, f)
    print(f"\nReference database saved to {out} ({len(database)} steps)")


if __name__ == "__main__":
    print("Building reference feature database...")
    build_reference_database()
