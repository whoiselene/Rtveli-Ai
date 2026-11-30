import numpy as np
import torch
import torch.nn.functional as F
import timm
from PIL import Image
import io
import base64
from dataset import CLASSES, IMAGENET_MEAN, IMAGENET_STD


class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.gradients = None
        self.activations = None

        target_layer.register_forward_hook(self._save_activations)
        target_layer.register_backward_hook(self._save_gradients)

    def _save_activations(self, module, input, output):
        self.activations = output.detach()

    def _save_gradients(self, module, grad_input, grad_output):
        self.gradients = grad_output[0].detach()

    def generate(self, input_tensor, class_idx=None):
        self.model.eval()
        output = self.model(input_tensor)

        if class_idx is None:
            class_idx = output.argmax(dim=1).item()

        self.model.zero_grad()
        score = output[0, class_idx]
        score.backward()

        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = (weights * self.activations).sum(dim=1, keepdim=True)
        cam = F.relu(cam)
        cam = F.interpolate(cam, size=(224, 224), mode="bilinear", align_corners=False)
        cam = cam.squeeze().cpu().numpy()
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        return cam, class_idx


def preprocess(image_path: str) -> torch.Tensor:
    image = Image.open(image_path).convert("RGB").resize((224, 224))
    arr = np.array(image, dtype=np.float32) / 255.0
    arr = (arr - np.array(IMAGENET_MEAN)) / np.array(IMAGENET_STD)
    return torch.from_numpy(arr.transpose(2, 0, 1)).unsqueeze(0)


def overlay_heatmap(original_path: str, cam: np.ndarray) -> str:
    original = Image.open(original_path).convert("RGBA").resize((224, 224))

    heatmap = np.zeros((224, 224, 4), dtype=np.uint8)
    heatmap[..., 0] = (cam * 255).astype(np.uint8)
    heatmap[..., 1] = ((1 - cam) * 180).astype(np.uint8)
    heatmap[..., 3] = (cam * 180).astype(np.uint8)

    overlay = Image.fromarray(heatmap, mode="RGBA")
    result = Image.alpha_composite(original, overlay)

    buf = io.BytesIO()
    result.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def run_gradcam(checkpoint: str, image_path: str) -> dict:
    device = torch.device("cpu")
    model = timm.create_model("efficientnet_b0", pretrained=False, num_classes=len(CLASSES))
    model.load_state_dict(torch.load(checkpoint, map_location=device))
    model.eval()

    target_layer = model.blocks[-1][-1]
    gcam = GradCAM(model, target_layer)

    input_tensor = preprocess(image_path)
    cam, class_idx = gcam.generate(input_tensor)
    heatmap_b64 = overlay_heatmap(image_path, cam)

    return {
        "label": CLASSES[class_idx],
        "heatmap": heatmap_b64,
    }


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--image", required=True)
    args = parser.parse_args()
    result = run_gradcam(args.checkpoint, args.image)
    print(f"Predicted: {result['label']}")
    print("Heatmap data URL length:", len(result["heatmap"]))
