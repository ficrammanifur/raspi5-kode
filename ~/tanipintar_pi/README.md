Berikut draf `README.md` khusus untuk bagian **Raspberry Pi 5 (Edge Vision Node)** proyek **Teman Petani Pintar** yang siap kamu pakai dan sesuaikan lagi:

```markdown
# Teman Petani Pintar — Raspberry Pi 5 Edge Vision Node

Dokumentasi ini membahas setup dan operasional *edge node* berbasis **Raspberry Pi 5 (`aarch64`)** untuk menjalankan inferensi model **EfficientNetB0 (`.onnx`)** guna mengklasifikasikan fase pertumbuhan bawang merah varietas **Bima Brebes** (siklus panen **55–65 HST**) dan mengekspos *endpoint* inferensi ke Cloudflare Worker.

## Gambaran Peran Raspberry Pi 5

Pada arsitektur **Teman Petani Pintar**, Raspberry Pi 5 bertugas sebagai mesin inferensi citra lokal (`edge inference`) agar pemrosesan model *computer vision* tidak membebani *serverless worker*:

- Menerima gambar terenkode base64 melalui HTTP endpoint (`POST /predict`) dan menyediakan pengecekan status (`GET /health`).
- Melakukan *preprocessing* gambar (`RGB`, *resize* ke ukuran input model `224x224`, normalisasi `mean`/`std`, serta konversi ke tensor `float32` berformat NCHW).
- Menjalankan inferensi menggunakan `onnxruntime` (`CPUExecutionProvider`) dengan model `efficientnet_b0_bawang.onnx` dan metadata dari `labels.json`.
- Mengembalikan hasil klasifikasi (fase, label, rentang HST, skor *confidence*, dan distribusi skor seluruh kelas) ke pemanggil (Cloudflare Worker / klien uji).

## Kelas & Fase Pertumbuhan Bawang Merah (Bima Brebes)

Model mengklasifikasikan tanaman ke dalam 4 fase pertumbuhan utama:

| No | Label Model | Nama Fase (ID) | Acuan Umur |
| :--- | :--- | :--- | :--- |
| 1 | `Germination` | Fase 1 - Pertumbuhan Awal / Perkecambahan | Sesuai `labels.json` |
| 2 | `Vegetative` | Fase 2 - Pertumbuhan Vegetatif | Sesuai `labels.json` |
| 3 | `Bulb Dev.` | Fase 3 - Pembentukan & Pembesaran Umbi | Sesuai `labels.json` |
| 4 | `Maturation` | Fase 4 - Pematangan & Siap Panen | Sesuai `labels.json` |

## Struktur Direktori Kerja

Berkas utama operasional di Raspberry Pi berada di `~/tanipintar_pi` dengan *virtual environment* Python di `~/venv_vision`:

```text
~/
├── venv_vision/                    # Virtual environment Python untuk inferensi
└── tanipintar_pi/
    ├── efficientnet_b0_bawang.onnx # Model EfficientNetB0 hasil export ONNX
    ├── labels.json                 # Metadata kelas, mean/std, ukuran gambar, dan varietas
    ├── pi_vision_server.py         # HTTP server inferensi (GET /health, POST /predict)
    └── pi_vision.log               # Log keluaran saat dijalankan di background dengan nohup

```

## Setup Lingkungan & Ekspor Model ONNX

### 1. Aktifkan `venv_vision` dan Masuk ke Direktori Proyek

```bash
cd ~/tanipintar_pi
source ~/venv_vision/bin/activate

```

### 2. Konversi Bobot PyTorch (`.pth`) ke ONNX (Sekali Pakai)

Jika memulai dari *checkpoint* PyTorch (`best_efficientnet_b0.pth` 4 kelas), pasang paket konversi sementara lalu ekspor ke `efficientnet_b0_bawang.onnx`:

```bash
pip install --index-url [https://download.pytorch.org/whl/cpu](https://download.pytorch.org/whl/cpu) --extra-index-url [https://pypi.org/simple](https://pypi.org/simple) torch torchvision
pip install onnx

```

Skrip konversi dan uji inferensi awal menggunakan `onnxruntime`:

```python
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

```

### 3. Bersihkan Paket Besar Setelah `.onnx` Terbentuk

Untuk menghemat ruang penyimpanan pada SD card/storage Raspberry Pi, paket `torch`, `torchvision`, `onnx`, dan dependensi besarnya dapat dihapus setelah file `.onnx` berhasil dibuat dan diverifikasi (pastikan `onnxruntime`, `pillow`, dan `numpy` tetap terpasang):

```bash
pip uninstall -y torch torchvision onnx sympy networkx jinja2 mpmath
pip cache purge

```

## Kode Server Inferensi (`pi_vision_server.py`)

Simpan kode berikut ke `~/tanipintar_pi/pi_vision_server.py` (default mendengarkan di port `26029`, atau sesuai variabel lingkungan `PI_VISION_PORT`):

```python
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

```

## Menjalankan Server & Cloudflare Tunnel

### 1. Jalankan `pi_vision_server.py` di Background

```bash
cd ~/tanipintar_pi
source ~/venv_vision/bin/activate
nohup python3 ~/tanipintar_pi/pi_vision_server.py > ~/tanipintar_pi/pi_vision.log 2>&1 &
curl -s [http://127.0.0.1:26029/health](http://127.0.0.1:26029/health)
tail -n 10 ~/tanipintar_pi/pi_vision.log

```

### 2. Ekspos Port Lokal ke HTTPS via Cloudflare Tunnel (`cloudflared`)

Instal `cloudflared` untuk `arm64` dan buka *quick tunnel* ke `http://127.0.0.1:26029` (akses SSH/debug internal tetap dapat menggunakan alamat Tailscale):

```bash
curl -L [https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-arm64.deb](https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-arm64.deb) -o /tmp/cloudflared.deb
sudo dpkg -i /tmp/cloudflared.deb
cloudflared tunnel --url [http://127.0.0.1:26029](http://127.0.0.1:26029)

```

URL `https://<random>.trycloudflare.com` yang muncul diarahkan ke *endpoint* `/predict` pada konfigurasi `PI_VISION_URL` di Cloudflare Worker.

## Endpoint Lokal

* `GET /health` — Mengecek status layanan server inferensi, nama model, ukuran input gambar, dan jumlah kelas.
* `POST /predict` — Menerima JSON `{"image_base64": "..."}` dan mengembalikan objek `prediction` berisi fase terdeteksi, `confidence`, rentang HST, serta skor seluruh kelas.

## Catatan Operasional

* URL dari *quick tunnel* (`trycloudflare.com`) bersifat sementara dan berubah jika sesi tunnel dihentikan atau dijalankan ulang; untuk produksi jangka panjang dapat digunakan *named tunnel* dengan subdomain tetap serta layanan `systemd`.

Kalau mau kamu gabungkan dengan bagian Cloudflare Worker dan Gemini ke dalam satu `README.md` besar, tinggal beri tahu saja bagian mana yang mau dirapikan atau ditambah.

```
