# seed_embeddings_precompute.py
import tensorflow as tf
model = tf.keras.applications.MobileNetV3Small(include_top=False, pooling='avg', input_shape=(128,128,3))
converter = tf.lite.TFLiteConverter.from_keras_model(model)
tflite_model = converter.convert()
with open("mobilenetv3_small_128_embedding.tflite", "wb") as f:
    f.write(tflite_model)

import tensorflow as tf
import numpy as np
import cv2
import os

INPUT_SIZE = 128
EMB_SIZE = 256
SEED_DIR = "seeds"
OUTPUT_FILE = "seed_embeddings.npy"

# Load TFLite MobileNetV3 small as embedding extractor
interpreter = tf.lite.Interpreter(model_path="mobilenetv3_small_224_embedding.tflite")
interpreter.allocate_tensors()

input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

def preprocess(img):
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (INPUT_SIZE, INPUT_SIZE))
    img = img.astype(np.float32) / 255.0
    img = np.expand_dims(img, axis=0)
    return img

embeddings_dict = {}
all_embeddings = []

for cls in os.listdir(SEED_DIR):
    cls_path = os.path.join(SEED_DIR, cls)
    if not os.path.isdir(cls_path):
        continue

    embeddings_dict[cls] = []

    for f in os.listdir(cls_path):
        if not f.lower().endswith((".jpg", ".png", ".jpeg")):
            continue

        img_path = os.path.join(cls_path, f)
        img = cv2.imread(img_path)
        if img is None:
            continue

        img_in = preprocess(img)
        interpreter.set_tensor(input_details[0]['index'], img_in)
        interpreter.invoke()
        emb = interpreter.get_tensor(output_details[0]['index'])[0]
        emb = emb / np.linalg.norm(emb)  # normalize
        embeddings_dict[cls].append(emb)
        all_embeddings.append(emb)

# Save
np.save(OUTPUT_FILE, {"per_class": embeddings_dict, "all": np.array(all_embeddings)})
print("✅ Seed embeddings saved to", OUTPUT_FILE)

# drone_detection.py
import cv2
import numpy as np
import faiss
import tensorflow as tf
from collections import deque

INPUT_SIZE = 128
SIM_THRESHOLD = 0.65
ANOMALY_THRESHOLD = 0.7
FRAME_SKIP = 6
EMB_SIZE = 256

# Load TFLite MobileNetV3 embedding extractor
interpreter = tf.lite.Interpreter(model_path="mobilenetv3_small_224_embedding.tflite")
interpreter.allocate_tensors()
input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

def preprocess(img):
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (INPUT_SIZE, INPUT_SIZE))
    img = img.astype(np.float32) / 255.0
    img = np.expand_dims(img, axis=0)
    return img

def get_embedding(img):
    img_in = preprocess(img)
    interpreter.set_tensor(input_details[0]['index'], img_in)
    interpreter.invoke()
    emb = interpreter.get_tensor(output_details[0]['index'])[0]
    emb = emb / np.linalg.norm(emb)
    return emb

# Load precomputed seed embeddings
data = np.load("seed_embeddings.npy", allow_pickle=True).item()
seed_embeddings = data["per_class"]
all_embeddings = data["all"].astype("float32")  # Faiss needs float32

# Build Faiss index
index = faiss.IndexFlatIP(EMB_SIZE)  # cosine similarity as inner product
index.add(all_embeddings)

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    raise RuntimeError("❌ Webcam not found")

frame_id = 0
label = "WARMING UP"
color = (255, 255, 255)
last_printed = None
history = deque(maxlen=5)

print("📷 Webcam started. Press Q to quit.")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame_id += 1
    display = frame.copy()

    if frame_id % FRAME_SKIP == 0:
        emb = get_embedding(frame)

        # Best similarity with seed embeddings
        best_cls = None
        best_sim = -1
        for cls, embs in seed_embeddings.items():
            for e in embs:
                sim = np.dot(emb, e)
                if sim > best_sim:
                    best_sim = sim
                    best_cls = cls

        # Faiss distance check for anomaly
        D, I = index.search(np.expand_dims(emb, 0).astype("float32"), 3)
        anomaly_score = np.mean(1 - D)  # inner product to cosine distance

        if best_sim > SIM_THRESHOLD:
            curr_label = f"KNOWN: {best_cls}"
            curr_color = (0, 255, 0)
        elif anomaly_score > ANOMALY_THRESHOLD:
            curr_label = "ANOMALY"
            curr_color = (0, 0, 255)
        else:
            curr_label = "NORMAL"
            curr_color = (255, 255, 0)

        history.append(curr_label)
        label = max(set(history), key=history.count)
        color = curr_color

        if label != last_printed:
            if label.startswith("KNOWN"):
                print(f"DETECTED OBJECT: {best_cls}")
            elif label == "ANOMALY":
                print("ANOMALY DETECTED")
            else:
                print("Normal terrain")
            last_printed = label

    cv2.putText(display, label, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
    cv2.imshow("Drone Vision", display)

    if cv2.waitKey(1) & 0xFF in [ord('q'), ord('Q')]:
        break

cap.release()
cv2.destroyAllWindows()
