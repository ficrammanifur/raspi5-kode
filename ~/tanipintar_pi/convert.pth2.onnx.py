import json
import numpy as np
import onnxruntime as ort
from PIL import Image
import torch
import torch.nn as nn
from torchvision.models import efficientnet_b0

model = efficientnet_b0(weights=None)
model.classifier[1] = nn.Linear(model.classifier[1].in_features, 4)
state = torch.load("best_efficientnet_b0.pth", map_location="cpu")
model.load_state_dict(state)
model.eval()

dummy = torch.randn(1, 3, 224, 224, dtype=torch.float32)
torch.onnx.export(
    model,
    dummy,
    "efficientnet_b0_bawang.onnx",
    export_params=True,
    opset_version=14,
    do_constant_folding=True,
    dynamo=False,
    input_names=["input"],
    output_names=["output"],
)

with open("labels.json") as f:
    meta = json.load(f)
mean = np.array(meta["mean"], dtype=np.float32)
std = np.array(meta["std"], dtype=np.float32)
classes = [c["label"] for c in meta["classes"]]

sess = ort.InferenceSession("efficientnet_b0_bawang.onnx", providers=["CPUExecutionProvider"])
inp = sess.get_inputs()[0].name
img = Image.new("RGB", (224, 224), (80, 140, 60))
arr = (np.asarray(img, dtype=np.float32) / 255.0 - mean) / std
tensor = np.transpose(arr, (2, 0, 1))[np.newaxis, :].astype(np.float32)

logits = sess.run(None, {inp: tensor})[0][0]
probs = np.exp(logits - np.max(logits))
probs /= probs.sum()
idx = int(np.argmax(probs))
print("Prediksi dummy ONNX:", classes[idx], f"({probs[idx]:.4f})")
