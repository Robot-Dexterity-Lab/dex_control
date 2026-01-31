import os
import csv
import h5py
import time
import threading
import numpy as np
import cv2
import pandas as pd
from datetime import datetime
from pathlib import Path
from collections import deque
from tqdm import tqdm

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, QoSReliabilityPolicy, QoSHistoryPolicy, qos_profile_sensor_data
from sensor_msgs.msg import CompressedImage
from geometry_msgs.msg import PoseStamped

# -----------------------------------------------------------------------------
# Configuration
# -----------------------------------------------------------------------------
TASK_NAME = "gopro_task"
SESSION_TIMESTAMP = datetime.now().strftime("%Y%m%d_%H%M%S")

ROOT_DIR = Path("data_dir/dataset") / TASK_NAME / SESSION_TIMESTAMP
CAM_DIR = ROOT_DIR / "camera"
IMG_DIR = CAM_DIR / "images"
CSV_DIR = ROOT_DIR / "csv"

for d in [ROOT_DIR, CAM_DIR, IMG_DIR, CSV_DIR]:
    d.mkdir(parents=True, exist_ok=True)

STATE_PATH = ROOT_DIR / "states.csv"
VIDEO_TOPIC = "/gopro/image_raw/compressed"
EE_POSE_TOPIC = "/franka/ee_pose"  # EE pose topic

SAMPLE_RATE = 5.0  # Hz
SAMPLE_PERIOD = 1.0 / SAMPLE_RATE  # seconds

# -----------------------------------------------------------------------------
# ROS Node
# -----------------------------------------------------------------------------
class PairedDataNode(Node):
    def __init__(self):
        super().__init__('paired_data_recorder')

        self.video_buffer = deque()
        self.ee_pose_buffer = deque()
        self.buffer_lock = threading.Lock()
        self.is_recording = False

        # Track last sample times for throttling
        self._last_video_ts = 0.0
        self._last_pose_ts = 0.0

        qos = QoSProfile(
            reliability=QoSReliabilityPolicy.BEST_EFFORT,
            history=QoSHistoryPolicy.KEEP_LAST,
            depth=10
        )

        # Subscriptions
        self.create_subscription(CompressedImage, VIDEO_TOPIC, self._video_callback, qos)
        self.create_subscription(PoseStamped, EE_POSE_TOPIC, self._ee_pose_callback, qos)

    def _video_callback(self, msg):
        if not self.is_recording:
            return
        ts = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        if ts - self._last_video_ts < SAMPLE_PERIOD:
            return  # Skip frame to maintain 5Hz
        self._last_video_ts = ts

        frame = cv2.imdecode(np.frombuffer(msg.data, np.uint8), cv2.IMREAD_COLOR)
        with self.buffer_lock:
            self.video_buffer.append((frame, ts))

    def _ee_pose_callback(self, msg):
        if not self.is_recording:
            return
        ts = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        if ts - self._last_pose_ts < SAMPLE_PERIOD:
            return  # Skip pose to maintain 5Hz
        self._last_pose_ts = ts

        pose = msg.pose
        pose_arr = [
            pose.position.x, pose.position.y, pose.position.z,
            pose.orientation.x, pose.orientation.y, pose.orientation.z, pose.orientation.w
        ]
        with self.buffer_lock:
            self.ee_pose_buffer.append((ts, *pose_arr))

# -----------------------------------------------------------------------------
# Processing Logic
# -----------------------------------------------------------------------------
def process_episode(node, episode_idx):
    video_path_temp = CAM_DIR / f"temp_video_{episode_idx}.mp4"
    final_video_name = ROOT_DIR / f"{SESSION_TIMESTAMP}.mp4"

    with node.buffer_lock:
        local_video = list(node.video_buffer)
        local_pose = list(node.ee_pose_buffer)
        node.video_buffer.clear()
        node.ee_pose_buffer.clear()

    if not local_video:
        print("Error: No frames collected.")
        return

    h, w, _ = local_video[0][0].shape
    out = cv2.VideoWriter(str(video_path_temp), cv2.VideoWriter_fourcc(*'mp4v'), SAMPLE_RATE, (w, h))
    for frame, _ in local_video:
        out.write(frame)
    out.release()

    pose_df = pd.DataFrame(local_pose, columns=['ts', 'PX', 'PY', 'PZ', 'QX', 'QY', 'QZ', 'QW'])
    data_dict = {'img': [], 'qpos': []}

    print(f"\n[Process] Syncing data...")
    for i in tqdm(range(len(local_video)), desc="Pairing"):
        frame, frame_ts = local_video[i]
        file_id = f"ep{episode_idx}_{i:05d}"
        cv2.imwrite(str(IMG_DIR / f"{file_id}.jpg"), frame)

        if not pose_df.empty:
            diffs = (pose_df['ts'] - frame_ts).abs()
            closest_idx = diffs.argmin()
            closest_row = pose_df.iloc[closest_idx]
            pose = closest_row[['PX', 'PY', 'PZ', 'QX', 'QY', 'QZ', 'QW']].tolist()
            pose_ts = closest_row['ts']
        else:
            pose = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]
            pose_ts = 0.0

        data_dict['img'].append(frame)
        data_dict['qpos'].append(pose)

        with open(STATE_PATH, 'a', newline='') as f:
            csv.writer(f).writerow([i, frame_ts, pose_ts, 0.0, *pose])

    with h5py.File(ROOT_DIR / f"episode_{episode_idx}.hdf5", 'w') as h5:
        obs = h5.create_group('observations')
        obs.create_dataset('images/front', data=np.array(data_dict['img']), compression='gzip', compression_opts=4)
        obs.create_dataset('qpos', data=np.array(data_dict['qpos']))
        h5.create_dataset('action', data=np.array(data_dict['qpos']))

# -----------------------------------------------------------------------------
# Main Loop
# -----------------------------------------------------------------------------
def main():
    rclpy.init()
    node = PairedDataNode()

    if not STATE_PATH.exists():
        with open(STATE_PATH, 'w', newline='') as f:
            csv.writer(f).writerow(['Idx', 'FrameTS', 'PoseTS', 'AudioStartS', 'PX', 'PY', 'PZ', 'QX', 'QY', 'QZ', 'QW'])

    executor = rclpy.executors.SingleThreadedExecutor()
    executor.add_node(node)

    spin_thread = threading.Thread(target=executor.spin, daemon=True)
    spin_thread.start()

    try:
        input(f"\n[Session: {SESSION_TIMESTAMP}] Press Enter to START recording...")

        node.is_recording = True
        input(f"RECORDING... Press Enter to STOP and Process 1 Episode.")
        node.is_recording = False
        process_episode(node, 0)

    except KeyboardInterrupt:
        pass
    finally:
        executor.shutdown()
        if rclpy.ok():
            rclpy.shutdown()

if __name__ == "__main__":
    main()
