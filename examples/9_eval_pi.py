import asyncio
import time
import cv2
import numpy as np
import websockets
import spdlog
from dataclasses import dataclass

# --- Your Custom Imports ---
from dex_control.utils.misc import msgpack as mp
from dex_control.camera.multi_camera_wrapper import MultiCameraWrapper
from dex_control.robot.robot_client import FrankaRobotClient

# --- Configuration ---
@dataclass
class EvalConfig:
    # Server
    uri: str = "ws://192.168.1.2:8000"

    # Control Parameters
    control_frequency: int = 15      # Hz (Matches Droid)
    open_loop_horizon: int = 8       # How many actions to execute from chunk before querying again

    # Image Parameters
    resize_resolution: tuple = (224, 224)

    # Camera serial numbers 
    left_camera_id: str = "31266968"    # left external camera
    right_camera_id: str = "30049824"   # right external camera (optional)
    wrist_camera_id: str = "19672978"   # wrist camera

    # Dry run mode (test cameras and robot without server)
    dry_run: bool = False

logger = spdlog.ConsoleLogger("Pi_Evaluator")
logger.set_level(spdlog.LogLevel.INFO)

class PiEvaluator:
    def __init__(self, config: EvalConfig):
        self.cfg = config
        
        # --- Hardware Initialization (Uncomment for real usage) ---
        # self.camera = ZedCamera()
        self.robot = FrankaRobotClient(server_addr="tcp://192.168.1.7:4242")
    
        # initialize multi-camera wrapper
        self.multi_camera = MultiCameraWrapper()

        
        # State tracking
        self.actions_from_chunk_completed = 0
        self.pred_action_chunk = None

    def get_real_observation(self):
        """
        Get observations from real ZED cameras and robot state.
        """
        # 1. Read all cameras
        obs_dict, _ = self.multi_camera.read_cameras()

        # 2. Extract images by searching for camera ID in keys (like reference code)
        image_observations = obs_dict.get("image", {})
        left_image, right_image, wrist_image = None, None, None

        for key in image_observations:
            # Check if camera_id is in the key AND it's a left stereo image
            if self.cfg.left_camera_id in key and "left" in key:
                left_image = image_observations[key]
            elif self.cfg.right_camera_id in key and "left" in key:
                right_image = image_observations[key]
            elif self.cfg.wrist_camera_id in key and "left" in key:
                wrist_image = image_observations[key]

        # Convert BGRA to RGB and drop alpha channel
        if left_image is not None:
            left_image = left_image[..., :3]  # Drop alpha
            left_image = left_image[..., ::-1]  # BGR to RGB
        # else:
        #     logger.warn(f"Left camera {self.cfg.left_camera_id} not found in {list(image_observations.keys())}")
        #     left_image = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)

        if right_image is not None:
            right_image = right_image[..., :3]  # Drop alpha
            right_image = right_image[..., ::-1]  # BGR to RGB

        if wrist_image is not None:
            wrist_image = wrist_image[..., :3]  # Drop alpha
            wrist_image = wrist_image[..., ::-1]  # BGR to RGB
        # else:
        #     logger.warn(f"Wrist camera {self.cfg.wrist_camera_id} not found in {list(image_observations.keys())}")
        #     wrist_image = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)

        # 3. Get Robot State
        joints = self.robot.get_joint_positions()
        gripper = np.array([self.robot.get_gripper_width()], dtype=np.float32)

        # normailize gripper to 0-1 (min 0, max 0.085)
        gripper = np.clip(gripper / 0.085, 0, 1)

        return {
            "left_image": left_image,
            "right_image": right_image,
            "wrist_image": wrist_image,
            "joints": joints,
            "gripper": gripper,
        }

    def process_image(self, img):
        """Resizes image to what the model expects (224x224)"""
        if img.shape[:2] != self.cfg.resize_resolution:
            img = cv2.resize(img, self.cfg.resize_resolution)
        return img

    def run_dry_run(self, num_steps: int = 10):
        """Test cameras and robot without connecting to server."""
        logger.info("=== DRY RUN MODE ===")
        logger.info("Testing camera and robot connections...")

        for step in range(num_steps):
            loop_start_time = time.time()

            # Get observation
            obs = self.get_real_observation()

            # Log observation info
            logger.info(f"Step {step + 1}/{num_steps}")
            logger.info(f"  Left image shape: {obs['left_image'].shape}")
            logger.info(f"  Wrist image shape: {obs['wrist_image'].shape}")
            logger.info(f"  Joint positions: {obs['joints']}")
            logger.info(f"  Gripper position: {obs['gripper']}")

            # Generate fake action for testing
            fake_action = np.random.uniform(-0.1, 0.1, 8).astype(np.float32)
            logger.info(f"  Fake action: {fake_action}")

            # Frequency control
            elapsed = time.time() - loop_start_time
            target_dt = 1.0 / self.cfg.control_frequency
            sleep_time = target_dt - elapsed
            if sleep_time > 0:
                time.sleep(sleep_time)

        logger.info("=== DRY RUN COMPLETE ===")

    async def run_eval_loop(self):
        logger.info(f"Connecting to {self.cfg.uri}...")
        
        async with websockets.connect(self.cfg.uri, max_size=None) as websocket:
            logger.info("Connected! Starting Handshake...")
            
            # 1. Handshake
            await websocket.recv()
            logger.info("Handshake Complete. Starting Control Loop.")

            try:
                while True:
                    loop_start_time = time.time()
                    
                    # ---------------------------------------------------------
                    # 1. Get Observation
                    # ---------------------------------------------------------
                    obs = self.get_real_observation()

                    # ---------------------------------------------------------
                    # 2. Policy Query Logic (The OpenPI "Chunk" Logic)
                    # ---------------------------------------------------------
                    # Only query server if we finished the previous chunk 
                    # OR we reached the open_loop_horizon limit
                    if (self.pred_action_chunk is None or 
                        self.actions_from_chunk_completed >= self.cfg.open_loop_horizon or 
                        self.actions_from_chunk_completed >= len(self.pred_action_chunk)):
                        
                        self.actions_from_chunk_completed = 0
                        
                        # Prepare Payload (Exact OpenPI keys)
                        payload = {
                            "observation/exterior_image_1_left": self.process_image(obs["left_image"]),
                            "observation/wrist_image_left": self.process_image(obs["wrist_image"]),
                            "observation/joint_position": obs["joints"],
                            "observation/gripper_position": obs["gripper"],
                            "prompt": "reach the red apple, and back to the home position",
                        }
                        
                        # Send Request
                        # logger.info("Querying Policy Server...") 
                        await websocket.send(mp.packb(payload, use_bin_type=True))
                        
                        # Receive Response
                        response = await websocket.recv()
                        result = mp.unpackb(response, raw=False)
                        
                        if "actions" in result:
                            # Shape should be [Chunk_Size, 8] (7 joints + 1 gripper)
                            self.pred_action_chunk = np.array(result["actions"])
                            logger.info(f"Received action chunk of shape: {self.pred_action_chunk.shape}")
                        else:
                            logger.error("No actions in response!")
                            continue

                    # ---------------------------------------------------------
                    # 3. Select & Post-Process Action
                    # ---------------------------------------------------------
                    # Pick the next action in the sequence
                    raw_action = self.pred_action_chunk[self.actions_from_chunk_completed]
                    self.actions_from_chunk_completed += 1

                    # --- Post-Processing (From OpenPI) ---
                    # 1. Binarize Gripper (Last dim)
                    gripper_act = 1.0 if raw_action[-1] > 0.5 else 0.0
                    
                    # 2. Combine & Clip
                    action_to_exec = np.concatenate([raw_action[:-1], [gripper_act]])
                    action_to_exec = np.clip(action_to_exec, -1, 1)

                    print(f"Executing Action: {action_to_exec}", flush=True)

                    # ---------------------------------------------------------
                    # 4. Execute on Robot
                    # ---------------------------------------------------------

                    # this is a chunk, we need to run a loop to execute each action
                    # execute joint velocities
                    self.robot.move_joint_velocity(action_to_exec[:7])

                    if gripper_act == 1.0:
                        self.robot.close_gripper()
                    elif gripper_act == 0.0:
                        self.robot.open_gripper()

                    # ---------------------------------------------------------
                    # 5. Frequency Control (Hz Matching)
                    # ---------------------------------------------------------
                    elapsed = time.time() - loop_start_time
                    target_dt = 1.0 / self.cfg.control_frequency
                    sleep_time = target_dt - elapsed
                    
                    if sleep_time > 0:
                        await asyncio.sleep(sleep_time)
                    else:
                        logger.warn(f"Loop lagging! Took {elapsed:.4f}s (Target: {target_dt:.4f}s)")

            except Exception as e:
                logger.error(f"Loop crashed: {e}")
                # self.robot.stop()
                self.multi_camera.disable_cameras()
                raise e

    def cleanup(self):
        """Clean up camera resources."""
        self.multi_camera.disable_cameras()

if __name__ == "__main__":
    config = EvalConfig()
    evaluator = PiEvaluator(config)

    try:
        # if config.dry_run:
        #     evaluator.run_dry_run(num_steps=10)
        # else:
        asyncio.run(evaluator.run_eval_loop())
    except KeyboardInterrupt:
        logger.info("Stopping...")
    finally:
        evaluator.cleanup()