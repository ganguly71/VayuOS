#!/usr/bin/env python3

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from cv_bridge import CvBridge

import torch
import torch.nn as nn
from torchvision import models, transforms
import cv2
import numpy as np
import os
import time
import psutil

# -------------------------
# CONFIG
# -------------------------
DEVICE = "cpu"

LOW_RES = (128, 128)
HIGH_RES = (224, 224)

LOW_SIM_THRESHOLD = 0.18
HIGH_SIM_THRESHOLD = 0.65

FRAME_SKIP_INIT = 6
FRAME_SKIP_MIN = 3
FRAME_SKIP_MAX = 12

SAVE_DIR = "captures"
CAPTURE_GAP = 2.0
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

low_tf = make_transform(LOW_RES)
high_tf = make_transform(HIGH_RES)

@torch.no_grad()
def get_embedding(img, tf):
    x = tf(img).unsqueeze(0).to(DEVICE)
    f = mobilenet(x)
    f = f / f.norm(dim=1, keepdim=True)
    return f.cpu().numpy()[0]

# -------------------------
# ROS2 NODE
# -------------------------
class AdaptiveVisionNode(Node):
    def __init__(self):
        super().__init__('adaptive_vision_node')

        self.bridge = CvBridge()
        self.sub = self.create_subscription(
            Image,
            '/camera/image_raw',
            self.image_callback,
            10
        )

        self.frame_id = 0
        self.frame_skip = FRAME_SKIP_INIT
        self.last_capture = 0.0

        self.seed_embeddings = self.load_seeds()
        self.get_logger().info('Adaptive vision node initialized')

    def load_seeds(self):
        seeds = {}
        if not os.path.exists('seeds'):
            raise RuntimeError('No seeds directory found')

        for cls in os.listdir('seeds'):
            cls_path = os.path.join('seeds', cls)
            if not os.path.isdir(cls_path):
                continue
            seeds[cls] = []
            for f in os.listdir(cls_path):
                if not f.lower().endswith(('.jpg', '.png', '.jpeg')):
                    continue
                img = cv2.imread(os.path.join(cls_path, f))
                if img is None:
                    continue
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                emb = get_embedding(img, high_tf)
                seeds[cls].append(emb)

        if len(seeds) == 0:
            raise RuntimeError('No valid seed images found')

        self.get_logger().info(f'Seeds loaded: {list(seeds.keys())}')
        return seeds

    def image_callback(self, msg):
        self.frame_id += 1

        cpu_usage = psutil.cpu_percent(interval=None)
        if cpu_usage > 70:
            self.frame_skip = min(FRAME_SKIP_MAX, self.frame_skip + 1)
        elif cpu_usage < 50:
            self.frame_skip = max(FRAME_SKIP_MIN, self.frame_skip - 1)

        if self.frame_id % self.frame_skip != 0:
            return

        frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # -------- Stage 1 --------
        low_emb = get_embedding(rgb, low_tf)
        best_sim_low = -1
        best_cls_low = None

        for cls, embs in self.seed_embeddings.items():
            for e in embs:
                s = np.dot(low_emb, e)
                if s > best_sim_low:
                    best_sim_low = s
                    best_cls_low = cls

        self.get_logger().info(
            f'[LOW] {best_cls_low} sim={best_sim_low:.3f} CPU={cpu_usage:.1f}% FS={self.frame_skip}'
        )

        if best_sim_low < LOW_SIM_THRESHOLD:
            return

        # -------- Stage 2 --------
        high_emb = get_embedding(rgb, high_tf)
        best_sim_high = -1
        best_cls_high = None

        for cls, embs in self.seed_embeddings.items():
            for e in embs:
                s = np.dot(high_emb, e)
                if s > best_sim_high:
                    best_sim_high = s
                    best_cls_high = cls

        self.get_logger().info(
            f'    [HIGH] {best_cls_high} sim={best_sim_high:.3f}'
        )

        if best_sim_high > HIGH_SIM_THRESHOLD:
            now = time.time()
            if now - self.last_capture > CAPTURE_GAP:
                ts = time.strftime('%Y%m%d_%H%M%S')
                fname = f'{best_cls_high}_{best_sim_high:.2f}_{ts}.jpg'
                path = os.path.join(SAVE_DIR, fname)
                cv2.imwrite(path, frame)
                self.last_capture = now
                self.get_logger().info(f'CAPTURED {best_cls_high}')


def main():
    rclpy.init()
    node = AdaptiveVisionNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
