import torch
import torch.nn as nn
from torchvision import models, transforms
import cv2
import numpy as np
import os
import time

# -------------------------
# CONFIG
# -------------------------
DEVICE = "cpu"

LOW_RES = (128, 128)     # cheap scan
HIGH_RES = (224, 224)   # accurate confirm

LOW_SIM_THRESHOLD = 0.18     # VERY LOW (trigger only)
HIGH_SIM_THRESHOLD = 0.65    # strict confirm

FRAME_SKIP = 6
SAVE_DIR = "captures"

os.makedirs(SAVE_DIR, exist_ok=True)

torch.set_grad_enabled(False)
torch.set_num_threads(2)

# -------------------------
# MODEL
# -------------------------
mobilenet = models.mobilenet_v3_small(weights="DEFAULT")
mobilenet.classifier = nn.Identity()
mobilenet.eval().to(DEVICE)

# -------------------------
# TRANSFORMS
# -------------------------
def make_transform(size):
    return transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize(size),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])

low_tf  = make_transform(LOW_RES)
high_tf = make_transform(HIGH_RES)

@torch.no_grad()
def get_embedding(img, tf):
    x = tf(img).unsqueeze(0).to(DEVICE)
    f = mobilenet(x)
    f = f / f.norm(dim=1, keepdim=True)
    return f.cpu().numpy()[0]

# -------------------------
# LOAD SEEDS (HIGH RES ONLY)
# -------------------------
seed_embeddings = {}

for cls in os.listdir("seeds"):
    cls_path = os.path.join("seeds", cls)
    if not os.path.isdir(cls_path):
        continue

    seed_embeddings[cls] = []

    for f in os.listdir(cls_path):
        if not f.lower().endswith((".jpg", ".png", ".jpeg")):
            continue

        img = cv2.imread(os.path.join(cls_path, f))
        if img is None:
            continue

        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        emb = get_embedding(img, high_tf)
        seed_embeddings[cls].append(emb)

if len(seed_embeddings) == 0:
    raise RuntimeError("❌ No seeds found")

print("✅ Seeds loaded")

# -------------------------
# CAMERA
# -------------------------
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    raise RuntimeError("❌ Webcam not found")

frame_id = 0
last_capture = 0
CAPTURE_GAP = 2.0   # seconds between saves

print("🚀 Two-stage pipeline running")

# -------------------------
# LOOP
# -------------------------
while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame_id += 1
    display = frame.copy()

    if frame_id % FRAME_SKIP == 0:
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # ===== STAGE 1: LOW-RES TRIGGER =====
        low_emb = get_embedding(rgb, low_tf)

        best_sim_low = -1
        best_cls_low = None

        for cls, embs in seed_embeddings.items():
            for e in embs:
                s = np.dot(low_emb, e)
                if s > best_sim_low:
                    best_sim_low = s
                    best_cls_low = cls

        print(f"[LOW] best={best_cls_low} sim={best_sim_low:.3f}")

        # Trigger condition (INTENTIONALLY LOOSE)
        if best_sim_low > LOW_SIM_THRESHOLD:

            # ===== STAGE 2: HIGH-RES CONFIRM =====
            high_emb = get_embedding(rgb, high_tf)

            best_sim_high = -1
            best_cls_high = None

            for cls, embs in seed_embeddings.items():
                for e in embs:
                    s = np.dot(high_emb, e)
                    if s > best_sim_high:
                        best_sim_high = s
                        best_cls_high = cls

            print(f"    [HIGH] best={best_cls_high} sim={best_sim_high:.3f}")

            # Confirm + capture
            if best_sim_high > HIGH_SIM_THRESHOLD:
                now = time.time()
                if now - last_capture > CAPTURE_GAP:
                    ts = time.strftime("%Y%m%d_%H%M%S")
                    fname = f"{best_cls_high}_{best_sim_high:.2f}_{ts}.jpg"
                    path = os.path.join(SAVE_DIR, fname)

                    cv2.imwrite(path, frame)
                    last_capture = now

                    print(f"📸 CAPTURED {best_cls_high}")

    cv2.putText(
        display,
        "SCANNING",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (255, 255, 255),
        2
    )

    cv2.imshow("Two-Stage Vision", display)

    if cv2.waitKey(1) & 0xFF in [ord('q'), ord('Q')]:
        break

cap.release()
cv2.destroyAllWindows()
