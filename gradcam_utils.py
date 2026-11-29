import numpy as np
from PIL import Image
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

from model_utils import get_transform, get_target_layer


def looks_like_xray(image, max_saturation=0.15):
    """Une radio est en niveaux de gris : une photo en couleur est rejetée."""
    hsv = np.asarray(image.convert("RGB").convert("HSV"), dtype=np.float32) / 255.0
    return float(hsv[..., 1].mean()) < max_saturation


def gradcam_overlay(image, model, cfg, target_class=1, device="cpu"):
    """Carte de chaleur superposée à la radio (par défaut : classe PNEUMONIA)."""
    image = image.convert("RGB")
    x = get_transform(cfg)(image).unsqueeze(0).to(device)
    with GradCAM(model=model, target_layers=[get_target_layer(model, cfg)]) as cam:
        heat = cam(input_tensor=x, targets=[ClassifierOutputTarget(target_class)])[0]
    image.thumbnail((512, 512))
    heat = np.asarray(Image.fromarray((heat * 255).astype(np.uint8)).resize(image.size),
                      dtype=np.float32) / 255.0
    rgb = np.asarray(image, dtype=np.float32) / 255.0
    return show_cam_on_image(rgb, heat, use_rgb=True)