import torch
import torch.nn as nn
from torchvision import models, transforms
import cv2
import numpy as np
import os
from sklearn.neighbors import NearestNeighbors

# ----------------------------
# CONFIG
# ----------------------------
DEVICE = "cpu"   # CM4 = CPU only
EMB_SIZE = 256
SIM_THRESHOLD = 0.75
ANOMALY_THRESHOLD = 0.6

# ----------------------------
# MODEL: MobileNetV3 Feature Extractor
# ----------------------------
mobilenet = models.mobilenet_v3_small(weights="DEFAULT")
mobilenet.classifier = nn.Identity()   # remove classifier
mobilenet.eval().to(DEVICE)

# Reduce embedding size
projector = nn.Linear(576, EMB_SIZE).to(DEVICE)

# ----------------------------
# IMAGE TRANSFORM
# ----------------------------
transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((224,224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485,0.456,0.406],
                         std=[0.229,0.224,0.225])
])

# ----------------------------
# EMBEDDING FUNCTION
# ----------------------------
@torch.no_grad()
def get_embedding(img):
    img = transform(img).unsqueeze(0).to(DEVICE)
    feat = mobilenet(img)
    emb = projector(feat)
    emb = emb / emb.norm(dim=1, keepdim=True)
    return emb.cpu().numpy()[0]

# ----------------------------
# LOAD SEEDED OBJECTS
# ----------------------------
seed_embeddings = {}
all_known_embeddings = []

for cls in os.listdir("seeds"):
    cls_path = os.path.join("seeds", cls)
    seed_embeddings[cls] = []

    for f in os.listdir(cls_path):
        img = cv2.imread(os.path.join(cls_path, f))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        emb = get_embedding(img)
        seed_embeddings[cls].append(emb)
        all_known_embeddings.append(emb)

all_known_embeddings = np.array(all_known_embeddings)

# ----------------------------
# k-NN MODEL (ANOMALY DETECTOR)
# ----------------------------
knn = NearestNeighbors(n_neighbors=3, metric="cosine")
knn.fit(all_known_embeddings)

# ----------------------------
# TEST IMAGE
# ----------------------------
test_img = cv2.imread("test.jpg")
test_img = cv2.cvtColor(test_img, cv2.COLOR_BGR2RGB)
query_emb = get_embedding(test_img)

# ----------------------------
# SIMILARITY CHECK
# ----------------------------
best_cls = None
best_sim = -1

for cls, embs in seed_embeddings.items():
    for e in embs:
        sim = np.dot(query_emb, e)
        if sim > best_sim:
            best_sim = sim
            best_cls = cls

# ----------------------------
# ANOMALY SCORE
# ----------------------------
dist, _ = knn.kneighbors([query_emb])
anomaly_score = np.mean(dist)

# ----------------------------
# DECISION
# ----------------------------
print("Best Match:", best_cls)
print("Similarity:", round(best_sim, 3))
print("Anomaly Score:", round(anomaly_score, 3))

if best_sim > SIM_THRESHOLD:
    print("✅ Known object detected:", best_cls)
elif anomaly_score > ANOMALY_THRESHOLD:
    print("🚨 ANOMALY DETECTED (Possible bio-signature)")
else:
    print("❌ Normal terrain, ignore")
