import torch
from ultralytics import YOLO
import cv2
import numpy as np
from torchvision import transforms, models
from PIL import Image
import os

# -------------------------
# 1️⃣ Device
# -------------------------
device = "cuda" if torch.cuda.is_available() else "cpu"
print("Using device:", device)

# -------------------------
# 2️⃣ YOLOv8 Tiny Detector
# -------------------------
# Replace 'yolov8n.pt' with your trained model if you have one
detector = YOLO('yolov8n.pt')

# -------------------------
# 3️⃣ Embedding Model for Verification
# -------------------------
embed_model = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.IMAGENET1K_V1)
embed_model.eval().to(device)
feature_extractor = torch.nn.Sequential(*list(embed_model.children())[:-1]).to(device)

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=(0.485, 0.456, 0.406),
                         std=(0.229, 0.224, 0.225))
])

def get_embedding(img_bgr):
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    img_pil = Image.fromarray(img_rgb)
    img_tensor = transform(img_pil).unsqueeze(0).to(device)
    with torch.no_grad():
        emb = feature_extractor(img_tensor)
    return emb.cpu().numpy().flatten()

# -------------------------
# 4️⃣ Seed Reference Images
# -------------------------
seed_folder = "seed_images"  # folder with subfolders = object names
object_db = {}

for obj_name in os.listdir(seed_folder):
    obj_dir = os.path.join(seed_folder, obj_name)
    if not os.path.isdir(obj_dir):
        continue

    embeddings = []
    for img_name in os.listdir(obj_dir):
        img_path = os.path.join(obj_dir, img_name)
        img = cv2.imread(img_path)
        if img is None:
            continue
        embeddings.append(get_embedding(img))

    if embeddings:
        object_db[obj_name] = np.mean(embeddings, axis=0)

print("✅ Seeded objects:", list(object_db.keys()))

def cosine_similarity(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

SIM_THRESHOLD = 0.7  # similarity threshold for matching

# -------------------------
# 5️⃣ Webcam Detection Loop
# -------------------------
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("❌ Cannot open webcam")
    exit()

# Track objects detected so far to avoid repeated prints
seen_objects = set()

while True:
    ret, frame = cap.read()
    if not ret:
        break

    results = detector(frame)[0]  # YOLO results
    current_objects = set()

    for box in results.boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        crop = frame[y1:y2, x1:x2]
        if crop.size == 0:
            continue

        # embedding comparison
        crop_emb = get_embedding(crop)
        best_match = None
        best_score = 0
        for obj_name, obj_emb in object_db.items():
            score = cosine_similarity(crop_emb, obj_emb)
            if score > best_score:
                best_score = score
                best_match = obj_name

        # Only consider if similarity passes threshold
        if best_score > SIM_THRESHOLD:
            current_objects.add(best_match)

            # Print only if this object hasn't been seen before
            if best_match not in seen_objects:
                print(f"FOUND: {best_match} | score={best_score:.2f}")
                seen_objects.add(best_match)

            # Draw bounding box and label
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame, f"{best_match}", (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

    # Optional: remove objects that disappeared for future frames
    seen_objects.intersection_update(current_objects)

    cv2.imshow("Object Finder", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
