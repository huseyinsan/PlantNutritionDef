"""
inference.py - Standalone inference script.

Usage:
    python inference.py --image path/to/leaf.jpg
    python inference.py --image path/to/leaf.jpg --model weights/best_model.pth

Loads saved model weights, processes a single image, and returns a
structured JSON prediction with class probabilities.
"""

import argparse
import json
import os

import torch
from PIL import Image

import config
from dataset import get_eval_transforms
from model import build_model


def predict(image_path: str, model_path: str = None) -> dict:
    """
    Run inference on a single leaf image.

    Parameters
    ----------
    image_path : str
        Path to the input image file.
    model_path : str, optional
        Path to the saved checkpoint. Defaults to ``config.BEST_MODEL_PATH``.

    Returns
    -------
    dict
        Structured result with prediction, confidence, and all probabilities.
    """
    if model_path is None:
        model_path = config.BEST_MODEL_PATH

    device = config.DEVICE

    # --- Load checkpoint ---
    if not os.path.isfile(model_path):
        return {"error": f"Model file not found: {model_path}"}

    checkpoint = torch.load(model_path, map_location=device, weights_only=False)
    class_names = checkpoint["class_names"]

    # --- Rebuild model and load weights ---
    net = build_model(num_classes=len(class_names))
    net.load_state_dict(checkpoint["model_state_dict"])
    net = net.to(device)
    net.eval()

    # --- Preprocess image ---
    transform = get_eval_transforms()
    try:
        img = Image.open(image_path).convert("RGB")
    except Exception as exc:
        return {"error": f"Cannot open image: {exc}"}

    tensor = transform(img).unsqueeze(0).to(device)

    # --- Forward pass ---
    with torch.no_grad():
        with torch.amp.autocast(device_type=device.type, enabled=config.USE_AMP):
            logits = net(tensor)
            probs = torch.nn.functional.softmax(logits[0], dim=0)

    conf, idx = torch.max(probs, 0)

    result = {
        "image": os.path.basename(image_path),
        "prediction": class_names[idx.item()],
        "confidence": round(conf.item(), 4),
        "probabilities": {
            class_names[i]: round(probs[i].item(), 4)
            for i in range(len(class_names))
        },
    }
    return result


def main():
    parser = argparse.ArgumentParser(description="Nutrient Deficiency Inference")
    parser.add_argument("--image", required=True, help="Path to a leaf image")
    parser.add_argument("--model", default=None, help="Path to model checkpoint")
    args = parser.parse_args()

    result = predict(args.image, args.model)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()