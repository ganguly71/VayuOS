import torch
import torch.nn as nn
from torchvision import models
import cv2
import numpy as np
import os
import time
import psutil

# =========================
# CONFIG (Pi 5 tuned)
# =========================
DEVICE = "cpu"

LOW_RES  = (128, 128)
HIGH_RES = (192, 192)   # lighter than 224, almost same quality

LOW_SIM_THRESHOLD  = 0.18
HIGH_SIM_THRESHOLD = 0.65

FRAME_SKIP = 8
FRAME_SKIP_MIN = 5
FRAME_SKIP_MAX = 15

SAVE_DIR = "captures"
CAPTURE_GAP = 2.0
os.makedirs(SAVE_DIR, exist_ok=True)

torch.set_grad_enabled(False)
torch.set_num_threads(2)

# =========================
# MODEL (TorchScript + ARM)
# =========================
model = models.mobilenet_v3_small(weights="DEFAULT")
model.classifier = nn.Identity()
model.eval()
model = model.to(memory_format=torch.channels_last)

dummy = torch.randn(1, 3, 192, 192).to(memory_format=torch.channels_last)
model = torch.jit.trace(model, dummy)

# =========================
# FAST TRANSFORM (NO PIL)
# =========================
mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
std  = np.array([0.229, 0.224, 0.225], dtype=np.float32)

def fast_embedding(img, size):
    img = cv2.resize(img, size, interpolation=cv2.INTER_LINEAR)
    img = img.astype(np.float32) / 255.0
    img = (img - mean) / std
    img = np.transpose(img, (2, 0, 1))
    x = torch.from_numpy(img).unsqueeze(0)
    x = x.to(memory_format=torch.channels_last)
    f = model(x)
    f = f / f.norm(dim=1, keepdim=True)
    return f.numpy()[0]

# =========================
# LOAD SEEDS (VECTORIZED)
# =========================
seed_matrix = {}

for cls in os.listdir("seeds"):
    cls_path = os.path.join("seeds", cls)
    if not os.path.isdir(cls_path):
        continue

    embs = []
    for f in os.listdir(cls_path):
        if not f.lower().endswith((".jpg", ".png", ".jpeg")):
            continue
        img = cv2.imread(os.path.join(cls_path, f))
        if img is None:
            continue
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        embs.append(fast_embedding(img, HIGH_RES))

    if embs:
        seed_matrix[cls] = np.stack(embs)

if not seed_matrix:
    raise RuntimeError("❌ No seeds found")

print("✅ Seeds loaded")

# =========================
# FAST MATCHING
# =========================
def best_match(emb):
    best_cls, best_sim = None, -1
    for cls, mat in seed_matrix.items():
        s = (mat @ emb).max()
        if s > best_sim:
            best_sim = s
            best_cls = cls
    return best_cls, best_sim

# =========================
# CAMERA
# =========================
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

if not cap.isOpened():
    raise RuntimeError("❌ Webcam not found")

frame_id = 0
last_capture = 0
cpu_usage = 0

print("🚀 Pi-5 optimized two-stage vision running")

# =========================
# LOOP
# =========================
while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame_id += 1
    display = frame.copy()

    # CPU check every 15 frames (cheap)
    if frame_id % 15 == 0:
        cpu_usage = psutil.cpu_percent(interval=None)
        if cpu_usage > 70:
            FRAME_SKIP = min(FRAME_SKIP_MAX, FRAME_SKIP + 1)
        elif cpu_usage < 50:
            FRAME_SKIP = max(FRAME_SKIP_MIN, FRAME_SKIP - 1)

    if frame_id % FRAME_SKIP == 0:
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # ---------- Stage 1 ----------
        low_emb = fast_embedding(rgb, LOW_RES)
        cls_low, sim_low = best_match(low_emb)

        print(f"[LOW] {cls_low} {sim_low:.3f} | CPU {cpu_usage:.0f}% | FS {FRAME_SKIP}")

        if sim_low > LOW_SIM_THRESHOLD:
            # ---------- Stage 2 ----------
            high_emb = fast_embedding(rgb, HIGH_RES)
            cls_high, sim_high = best_match(high_emb)

            print(f"    [HIGH] {cls_high} {sim_high:.3f}")

            if sim_high > HIGH_SIM_THRESHOLD:
                now = time.time()
                if now - last_capture > CAPTURE_GAP:
                    ts = time.strftime("%Y%m%d_%H%M%S")
                    name = f"{cls_high}_{sim_high:.2f}_{ts}.jpg"
                    cv2.imwrite(os.path.join(SAVE_DIR, name), frame)
                    last_capture = now
                    print(f"📸 CAPTURED {cls_high}")

    cv2.putText(display,
                f"CPU {cpu_usage:.0f}% | FS {FRAME_SKIP}",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2)

    cv2.imshow("Pi-5 Two-Stage Vision", display)
    if cv2.waitKey(1) & 0xFF in [ord('q'), ord('Q')]:
        break

cap.release()
cv2.destroyAllWindows()
