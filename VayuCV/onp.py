import torch
import torch.nn as nn
from torchvision import transforms
import cv2
import numpy as np
import os
import time
import psutil

# -------------------------
# CONFIG
# -------------------------
DEVICE = "cpu"

LOW_RES = (64, 64)          # very low-res cheap scan
PATCH_RES = (128, 128)      # confirm small ROI
HIGH_SIM_THRESHOLD = 0.65   # confirmed detection

FRAME_SKIP = 10             # very slow, CPU-friendly
FRAME_SKIP_MIN = 5
FRAME_SKIP_MAX = 20
CAPTURE_GAP = 3.0           # seconds between saves
SAVE_DIR = "captures"
os.makedirs(SAVE_DIR, exist_ok=True)

torch.set_grad_enabled(False)
torch.set_num_threads(2)

# -------------------------
# TINY CNN EMBEDDING
# -------------------------
class TinyCNN(nn.Module):
    def __init__(self, emb_size=64):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(3, 16, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(16, 32, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1),
            nn.ReLU(),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(64, emb_size)

    def forward(self, x):
        x = self.conv(x)
        x = self.pool(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        x = x / x.norm(dim=1, keepdim=True)  # normalize embedding
        return x

model = TinyCNN(emb_size=64).to(DEVICE)
model.eval()

# -------------------------
# TRANSFORMS
# -------------------------
def make_tf(size):
    return transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize(size),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])
    ])

low_tf = make_tf(LOW_RES)
patch_tf = make_tf(PATCH_RES)

@torch.no_grad()
def get_emb(img, tf):
    x = tf(img).unsqueeze(0).to(DEVICE)
    return model(x).cpu().numpy()[0]

# -------------------------
# LOAD SEEDS
# -------------------------
seed_embeddings = {}
for cls in os.listdir("seeds"):
    cls_path = os.path.join("seeds", cls)
    if not os.path.isdir(cls_path):
        continue
    seed_embeddings[cls] = []
    for f in os.listdir(cls_path):
        if not f.lower().endswith((".jpg",".png",".jpeg")):
            continue
        img = cv2.imread(os.path.join(cls_path,f))
        if img is None:
            continue
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        emb = get_emb(img, patch_tf)
        seed_embeddings[cls].append(emb)

if len(seed_embeddings)==0:
    raise RuntimeError("No seeds found")
print("✅ Seeds loaded")

# -------------------------
# CAMERA
# -------------------------
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    raise RuntimeError("No webcam found")

frame_id = 0
last_capture = 0

print("🚀 Mars-style CPU-friendly vision running")

# -------------------------
# MAIN LOOP
# -------------------------
while True:
    ret, frame = cap.read()
    if not ret:
        break
    frame_id += 1
    display = frame.copy()

    # CPU-aware FRAME_SKIP
    cpu = psutil.cpu_percent(interval=0.1)
    if cpu>70: FRAME_SKIP=min(FRAME_SKIP_MAX, FRAME_SKIP+1)
    elif cpu<50: FRAME_SKIP=max(FRAME_SKIP_MIN, FRAME_SKIP-1)

    if frame_id % FRAME_SKIP==0:
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        # --- Stage 1: low-res embedding
        low_emb = get_emb(rgb, low_tf)
        best_sim = -1
        best_cls = None
        for cls, embs in seed_embeddings.items():
            for e in embs:
                s = np.dot(low_emb, e)
                if s>best_sim:
                    best_sim = s
                    best_cls = cls

        # Trigger patch-level confirmation only for high-sim frames
        if best_sim>0.15:
            # Resize full frame to patch-res for confirmation
            high_emb = get_emb(rgb, patch_tf)
            best_sim_high = -1
            best_cls_high = None
            for cls, embs in seed_embeddings.items():
                for e in embs:
                    s = np.dot(high_emb, e)
                    if s>best_sim_high:
                        best_sim_high = s
                        best_cls_high = cls

            if best_sim_high>HIGH_SIM_THRESHOLD:
                now=time.time()
                if now-last_capture>CAPTURE_GAP:
                    ts=time.strftime("%Y%m%d_%H%M%S")
                    fname=f"{best_cls_high}_{best_sim_high:.2f}_{ts}.jpg"
                    path=os.path.join(SAVE_DIR,fname)
                    cv2.imwrite(path, frame)
                    last_capture=now
                    print(f"📸 CAPTURED {best_cls_high} sim={best_sim_high:.2f}")

    cv2.putText(display,f"CPU={cpu:.0f}% FS={FRAME_SKIP}",
                (20,40), cv2.FONT_HERSHEY_SIMPLEX,0.7,(255,255,255),2)
    cv2.imshow("Mars-Style Vision", display)

    if cv2.waitKey(1)&0xFF in [ord('q'),ord('Q')]:
        break

cap.release()
cv2.destroyAllWindows()
