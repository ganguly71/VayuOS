import torch
import torch.nn as nn
from torchvision import models, transforms
import cv2
import numpy as np
import os
from sklearn.neighbors import NearestNeighbors
from collections import deque

# -------------------------
# CONFIG
# -------------------------
DEVICE = "cpu"
EMB_SIZE = 576              # raw MobileNet features
SIM_THRESHOLD = 0.65        # unchanged (as you asked)
ANOMALY_THRESHOLD = 0.7
FRAME_SKIP = 6

torch.set_num_threads(2)
torch.set_grad_enabled(False)

# -------------------------
# MODEL
# -------------------------
mobilenet = models.mobilenet_v3_small(weights="DEFAULT")
mobilenet.classifier = nn.Identity()
mobilenet.eval().to(DEVICE)

projector = nn.Identity().to(DEVICE)   # kill random projection

# -------------------------
# TRANSFORM
# -------------------------
transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

@torch.no_grad()
def get_embedding(img):
    img = transform(img).unsqueeze(0).to(DEVICE)
    feat = mobilenet(img)
    emb = projector(feat)
    emb = emb / emb.norm(dim=1, keepdim=True)
    return emb.cpu().numpy()[0]

# -------------------------
# LOAD SEEDS
# -------------------------
seed_embeddings = {}
all_known_embeddings = []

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
        emb = get_embedding(img)
        emb = emb / np.linalg.norm(emb)

        seed_embeddings[cls].append(emb)
        all_known_embeddings.append(emb)

if len(all_known_embeddings) == 0:
    raise RuntimeError("❌ No seed images found")

all_known_embeddings = np.array(all_known_embeddings)

# -------------------------
# kNN FOR ANOMALY
# -------------------------
knn = NearestNeighbors(n_neighbors=3, metric="cosine")
knn.fit(all_known_embeddings)

# -------------------------
# WEBCAM
# -------------------------
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    raise RuntimeError("❌ Webcam not found")

frame_id = 0
label = "WARMING UP"
color = (255, 255, 255)
last_printed = None

history = deque(maxlen=5)

print("📷 Webcam started. Press Q to quit.")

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
        rgb = cv2.resize(rgb, (224, 224))

        emb = get_embedding(rgb)

        best_cls = None
        best_sim = -1.0

        for cls, embs in seed_embeddings.items():
            for e in embs:
                sim = np.dot(emb, e)
                if sim > best_sim:
                    best_sim = sim
                    best_cls = cls

        dist, _ = knn.kneighbors([emb])
        anomaly_score = np.min(dist)

        if best_sim > SIM_THRESHOLD:
            curr = ("KNOWN: " + best_cls, (0, 255, 0))
        elif anomaly_score > ANOMALY_THRESHOLD:
            curr = ("ANOMALY", (0, 0, 255))
        else:
            curr = ("NORMAL", (255, 255, 0))

        history.append(curr)
        label, color = max(set(history), key=history.count)

        if label != last_printed:
            if label.startswith("KNOWN"):
                print(f"DETECTED OBJECT: {best_cls}")
            elif label == "ANOMALY":
                print("ANOMALY DETECTED")
            else:
                print("Normal terrain")

            last_printed = label

    cv2.putText(
        display,
        label,
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        color,
        2
    )

    cv2.imshow("Drone Vision", display)

    if cv2.waitKey(1) & 0xFF in [ord('q'), ord('Q')]:
        break

cap.release()
cv2.destroyAllWindows()
