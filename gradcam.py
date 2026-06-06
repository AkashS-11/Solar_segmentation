# utils/gradcam.py
# Grad-CAM for U-Net: explains which regions influenced the prediction

import torch
import torch.nn.functional as F
import numpy as np
import cv2


class GradCAM:
    """
    Computes Grad-CAM heatmap for a given layer of the model.
    Usage:
        gcam = GradCAM(model, target_layer=model.bottleneck.block[-3])
        heatmap = gcam(input_tensor)
    """
    def __init__(self, model, target_layer):
        self.model        = model
        self.target_layer = target_layer
        self.gradients    = None
        self.activations  = None

        # Register hooks to capture forward activations and backward gradients
        target_layer.register_forward_hook(self._save_activation)
        target_layer.register_full_backward_hook(self._save_gradient)

    def _save_activation(self, module, input, output):
        self.activations = output.detach()

    def _save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0].detach()

    def __call__(self, x):
        """
        x: (1, 3, H, W) tensor, already normalized.
        Returns: numpy heatmap (H, W) in range [0, 1].
        """
        self.model.eval()
        output = self.model(x)               # forward pass

        # Use the mean of the output as the scalar to backprop from
        self.model.zero_grad()
        score = output.mean()
        score.backward()                     # compute gradients

        # Global average pool the gradients over spatial dims
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)  # (1, C, 1, 1)

        # Weighted sum of activation maps
        cam = (weights * self.activations).sum(dim=1, keepdim=True)  # (1, 1, h, w)
        cam = F.relu(cam)                    # keep only positive contributions

        # Resize to input resolution
        cam = F.interpolate(cam, size=(x.shape[2], x.shape[3]),
                            mode='bilinear', align_corners=False)

        # Normalize to [0, 1]
        cam = cam.squeeze().cpu().numpy()
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)

        return cam


def apply_heatmap(image_rgb, cam):
    """
    Overlay a Grad-CAM heatmap on the original image.
    image_rgb: (H, W, 3) numpy array, uint8.
    cam: (H, W) numpy array in [0, 1].
    Returns: blended numpy image (H, W, 3).
    """
    heatmap = cv2.applyColorMap(
        (cam * 255).astype(np.uint8), cv2.COLORMAP_JET
    )
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
    blended = cv2.addWeighted(image_rgb, 0.6, heatmap, 0.4, 0)
    return blended