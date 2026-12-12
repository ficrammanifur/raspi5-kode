import io
import os
import json
import base64
import numpy as np
from PIL import Image
import onnxruntime as ort
from http.server import HTTPServer, BaseHTTPRequestHandler

PORT = int(os.environ.get("PI_VISION_PORT", 26029))
MODEL_PATH = os.environ.get("MODEL_PATH", "efficientnet_b0_bawang.onnx").strip()
LABELS_PATH = os.environ.get("LABELS_PATH", "labels.json").strip()

with open(LABELS_PATH, "r", encoding="utf-8") as f:
    META = json.load(f)

IMG_SIZE = int(META.get("img_size", 224))
MEAN = np.array(META.get("mean", [0.485, 0.456, 0.406]), dtype=np.float32)
STD = np.array(META.get("std", [0.229, 0.224, 0.225]), dtype=np.float32)
CLASSES = META.get("classes", [])

session = ort.InferenceSession(MODEL_PATH, providers=["CPUExecutionProvider"])
INPUT_NAME = session.get_inputs()[0].name


def softmax(x: np.ndarray) -> np.ndarray:
    e_x = np.exp(x - np.max(x))
    return e_x / e_x.sum()


def preprocess_image(image_bytes: bytes) -> np.ndarray:
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    img = img.resize((IMG_SIZE, IMG_SIZE), Image.Resampling.BILINEAR)
    arr = np.asarray(img, dtype=np.float32) / 255.0
    arr = (arr - MEAN) / STD
    tensor = np.transpose(arr, (2, 0, 1))[np.newaxis, :].astype(np.float32)
    return tensor


def run_prediction(image_bytes: bytes) -> dict:
    tensor = preprocess_image(image_bytes)
    logits = session.run(None, {INPUT_NAME: tensor})[0][0]
    probs = softmax(logits)

    top_idx = int(np.argmax(probs))
    cls_info = CLASSES[top_idx] if top_idx < len(CLASSES) else {
        "index": top_idx,
        "label": f"Class_{top_idx}",
        "nama_id": f"Fase {top_idx + 1}",
        "hst_range": "N/A",
    }

    scores = {}
    for i, p in enumerate(probs):
        lbl = CLASSES[i]["label"] if i < len(CLASSES) else f"Class_{i}"
        scores[lbl] = round(float(p), 4)

    return {
        "model": META.get("model_name", "EfficientNetB0"),
        "variety": META.get("variety", "Bima Brebes"),
        "harvest_cycle_hst": META.get("harvest_cycle_hst", "55-65 HST"),
        "phase_number": top_idx + 1,
        "predicted_label": cls_info.get("label"),
        "phase_name_id": cls_info.get("nama_id"),
        "hst_range": cls_info.get("hst_range"),
        "confidence": round(float(probs[top_idx]), 4),
        "scores": scores,
    }


class VisionHandler(BaseHTTPRequestHandler):
    def _set_cors(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")

    def _send_json(self, code: int, payload: dict):
        raw = json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8")
        self.send_response(code)
        self._set_cors()
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_OPTIONS(self):
        self.send_response(204)
        self._set_cors()
        self.end_headers()

    def do_GET(self):
        if self.path in ("/", "/health"):
            self._send_json(200, {
                "status": "online",
                "device": "raspberry-pi",
                "model": MODEL_PATH,
                "img_size": IMG_SIZE,
                "classes_count": len(CLASSES),
            })
            return
        self._send_json(404, {"error": "Endpoint tidak ditemukan"})

    def do_POST(self):
        if self.path != "/predict":
            self._send_json(404, {"error": "Endpoint tidak ditemukan"})
            return

        try:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
        except Exception:
            self._send_json(400, {"error": "Format JSON tidak valid"})
            return

        img_b64 = str(body.get("image_base64", "")).strip()
        if not img_b64:
            self._send_json(400, {"error": "Field 'image_base64' wajib diisi"})
            return

        if "," in img_b64:
            img_b64 = img_b64.split(",", 1)[1]

        try:
            img_bytes = base64.b64decode(img_b64)
            result = run_prediction(img_bytes)
            self._send_json(200, {"status": "ok", "prediction": result})
        except Exception as e:
            self._send_json(500, {"error": f"Gagal inferensi: {e}"})

    def log_message(self, format, *args):
        print(f"[PI-VISION] {self.client_address[0]} - {format % args}", flush=True)


if __name__ == "__main__":
    print(f"Raspberry Pi Vision Server running on 0.0.0.0:{PORT}", flush=True)
    HTTPServer(("0.0.0.0", PORT), VisionHandler).serve_forever()
