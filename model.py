"""CPU inference for the frozen SurfaceGuard Model 3 ensemble."""

from pathlib import Path
from threading import Lock

import cv2
import numpy as np
from PIL import Image
import segmentation_models_pytorch as smp
import torch
from torch import nn


SIZE = (800, 128)
CLASSES = ("defect_a", "defect_b", "defect_c", "defect_d")
COLORS = ((230, 57, 70), (42, 157, 143), (69, 123, 255), (244, 162, 97))
# ResNet share, probability threshold, minimum component area, image-level gate.
# Source: model3-ensemble:v0, calibrated with ResNet-34 v2 and EfficientNet-B3 v0.
SETTINGS = ((0.4, 0.3, 50, 0.7), (0.4, 0.3, 50, 0.6),
            (0.4, 0.3, 50, 0.6), (0.5, 0.3, 100, 0.5))


class PretrainedUNet(nn.Module):
    def __init__(self, encoder):
        super().__init__()
        self.net = smp.Unet(encoder_name=encoder, encoder_weights=None,
                            in_channels=3, classes=len(CLASSES))
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, x):
        return self.net((x - self.mean) / self.std)


def tta_probs(model, image):
    probabilities = model(image).sigmoid()
    for axis in (-1, -2):
        probabilities += model(image.flip(axis)).sigmoid().flip(axis)
    return (probabilities / 3)[0].numpy()


def postprocess(prob, threshold, min_area, gate):
    if prob.max() < gate:
        return np.zeros(prob.shape, dtype=bool)
    mask = (prob > threshold).astype(np.uint8)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    keep = stats[:, cv2.CC_STAT_AREA] >= min_area
    keep[0] = False
    return keep[labels]


def prepare_image(image):
    width, height = image.size
    if width * SIZE[1] != height * SIZE[0]:
        raise ValueError("Upload a 25:4 surface strip, such as 800 × 128 or 1600 × 256 pixels.")
    rgb = np.asarray(image.convert("RGB"))
    if image.size != SIZE:
        interpolation = cv2.INTER_AREA if width > SIZE[0] else cv2.INTER_LINEAR
        rgb = cv2.resize(rgb, SIZE, interpolation=interpolation)
    return rgb


class Ensemble:
    def __init__(self, weights_path: Path):
        self.lock = Lock()
        torch.set_num_threads(2)
        weights = torch.load(weights_path, map_location="cpu", weights_only=True)
        self.resnet = PretrainedUNet("resnet34")
        self.resnet.load_state_dict(weights.pop("resnet34"), strict=True)
        self.resnet.eval()
        self.efficientnet = PretrainedUNet("efficientnet-b3")
        self.efficientnet.load_state_dict(weights.pop("efficientnet-b3"), strict=True)
        self.efficientnet.eval()

    @torch.inference_mode()
    def predict(self, rgb):
        image = torch.from_numpy(rgb.transpose(2, 0, 1).copy())[None].float() / 255
        with self.lock:
            resnet = tta_probs(self.resnet, image)
            efficientnet = tta_probs(self.efficientnet, image)
        masks = []
        overlay = rgb.astype(np.float32)
        for index, (weight, threshold, min_area, gate) in enumerate(SETTINGS):
            prob = weight * resnet[index] + (1 - weight) * efficientnet[index]
            mask = postprocess(prob, threshold, min_area, gate)
            overlay[mask] = 0.5 * overlay[mask] + 0.5 * np.asarray(COLORS[index])
            masks.append(mask)
        return Image.fromarray(overlay.astype(np.uint8)), masks
