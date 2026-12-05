import io
import base64
import numpy as np
from PIL import Image
from flask import Flask, request, jsonify
from flask_cors import CORS

import torch
import torch.nn as nn
from torchvision import models, transforms

app = Flask(__name__)
CORS(app)

device = torch.device("cpu")
CLASS_NAMES = ["Paper", "Plastic and Metals", "Glass", "Other Waste"]

UMPSA_BIN_GUIDE = {
    "Paper": {
        "bin": "Blue Recycling Bin",
        "color": "#1D4ED8",
        "instruction": "Flatten cardboard boxes and ensure paper is clean and dry before placing in the Blue Bin."
    },
    "Plastic and Metals": {
        "bin": "Orange Recycling Bin",
        "color": "#EA580C",
        "instruction": "Empty and rinse plastic bottles or aluminium cans, then place in the Orange Bin."
    },
    "Glass": {
        "bin": "Brown Recycling Bin",
        "color": "#78350F",
        "instruction": "Rinse glass bottles/jars and remove metal caps before placing in the Brown Bin."
    },
    "Other Waste": {
        "bin": "General Waste Bin (Black/Green)",
        "color": "#374151",
        "instruction": "Dispose in General Waste. Note: Take batteries/e-waste or reusable clothes to UMPSA special collection points."
    }
}

ckpt = torch.load("best_efficientnet_b0_4class.pth", map_location=device, weights_only=False)
model = models.efficientnet_b0(weights=None)
model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, len(CLASS_NAMES))
model.load_state_dict(ckpt["state_dict"])
model.eval()

eval_tfms = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

activations, gradients = None, None
def forward_hook(module, inp, out):
    global activations
    activations = out.detach()
    out.register_hook(lambda grad: globals().update(gradients=grad.detach().clone()))

model.features[-1].register_forward_hook(forward_hook)

def run_prediction_with_gradcam(pil_img):
    model.zero_grad()
    inp = eval_tfms(pil_img).unsqueeze(0).to(device)
    logits = model(inp)
    probs = torch.softmax(logits, dim=1)[0]
    pred_idx = int(probs.argmax().item())
    confidence = float(probs[pred_idx].item())

    logits[0, pred_idx].backward()
    weights = gradients.mean(dim=(2, 3), keepdim=True)
    cam = (weights * activations).sum(dim=1).squeeze().numpy()
    cam = np.maximum(cam, 0)
    cam = cam / (cam.max() + 1e-8)

    # Pure PIL + NumPy Jet heatmap overlay (no OpenCV needed)
    cam_resized = Image.fromarray(np.uint8(255 * cam)).resize((224, 224), Image.BILINEAR)
    h = np.array(cam_resized, dtype=np.float32) / 255.0
    r = np.clip(1.5 - np.abs(4.0 * h - 3.0), 0.0, 1.0)
    g = np.clip(1.5 - np.abs(4.0 * h - 2.0), 0.0, 1.0)
    b = np.clip(1.5 - np.abs(4.0 * h - 1.0), 0.0, 1.0)
    heatmap_color = np.uint8(255 * np.stack([r, g, b], axis=-1))

    img_np = np.array(pil_img.resize((224, 224)), dtype=np.float32)
    overlay = np.uint8(0.55 * img_np + 0.45 * heatmap_color)

    buf = io.BytesIO()
    Image.fromarray(overlay).save(buf, format="PNG")
    gradcam_b64 = base64.b64encode(buf.getvalue()).decode("utf-8")

    all_probs = {CLASS_NAMES[i]: round(float(probs[i].item()) * 100, 2) for i in range(len(CLASS_NAMES))}
    return CLASS_NAMES[pred_idx], round(confidence * 100, 2), all_probs, gradcam_b64

@app.route("/", methods=["GET"])
def health():
    return jsonify({"status": "UMPSA Smart Waste API is running"})

@app.route("/predict", methods=["POST"])
def predict():
    if "image" not in request.files:
        return jsonify({"error": "No image uploaded"}), 400
    pil_img = Image.open(request.files["image"].stream).convert("RGB")
    waste_type, confidence, all_probs, gradcam_b64 = run_prediction_with_gradcam(pil_img)
    guide = UMPSA_BIN_GUIDE[waste_type]
    return jsonify({
        "waste_type": waste_type,
        "confidence": confidence,
        "probabilities": all_probs,
        "bin": guide["bin"],
        "bin_color": guide["color"],
        "instruction": guide["instruction"],
        "gradcam_image": f"data:image/png;base64,{gradcam_b64}"
    })

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=7860)