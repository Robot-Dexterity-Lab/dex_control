import asyncio
import time
import cv2
import numpy as np
import websockets
import spdlog
from pathlib import Path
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
    prompt: str = "put all objects into the box on the right"

    # Control Parameters
    control_frequency: int = 1       # Hz (Matches Droid)
    open_loop_horizon: int = 1       # How many actions to execute from chunk before querying again

    # Image Parameters
    resize_resolution: tuple = (224, 224)

    # Camera serial numbers 
    left_camera_id: str = "31266968"    # left external camera
    right_camera_id: str = "30049824"   # right external camera (optional)
    wrist_camera_id: str = "19672978"   # wrist camera

    # Dry run mode (test cameras and robot without server)
    dry_run: bool = False

    # Debugging
    save_obs: bool = True                  # Save payload being sent to the policy server
    save_obs_dir: str = "debug/obs_logs"    # Directory to store saved observations
    save_obs_every: int = 1                 # Save every Nth policy query

    # Safety / debugging control
    wait_for_enter: bool = False            # If True, wait for Enter before executing each action

logger = spdlog.ConsoleLogger("Pi_Evaluator")
logger.set_level(spdlog.LogLevel.INFO)

class PiEvaluator:
    def __init__(self, config: EvalConfig):
        self.cfg = config
        self.query_idx = 0
        self.current_prompt = self.cfg.prompt
        
        # Hardware Initialization
        self.robot = FrankaRobotClient(server_addr="tcp://192.168.1.7:4242")
        self.multi_camera = MultiCameraWrapper()

        # Prepare debug directory if needed
        if self.cfg.save_obs:
            self.save_dir = Path(self.cfg.save_obs_dir)
            self.save_dir.mkdir(parents=True, exist_ok=True)
            logger.info(f"Saving observations every {self.cfg.save_obs_every} query(ies) to {self.save_dir}")
        else:
            self.save_dir = None
        
        # State tracking
        self.actions_from_chunk_completed = 0
        self.pred_action_chunk = None

    def get_real_observation(self):
        """
        Get observations from real ZED cameras and robot state.
        """

        obs_dict, _ = self.multi_camera.read_cameras()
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

        if right_image is not None:
            right_image = right_image[..., :3]  # Drop alpha
            right_image = right_image[..., ::-1]  # BGR to RGB

        if wrist_image is not None:
            wrist_image = wrist_image[..., :3]  # Drop alpha
            wrist_image = wrist_image[..., ::-1]  # BGR to RGB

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

    def maybe_save_observation(self, obs, payload):
        """
        Save the exact payload sent to the policy server (plus raw images) for debugging.
        """
        if not self.cfg.save_obs:
            self.query_idx += 1
            return
        if self.query_idx % self.cfg.save_obs_every != 0:
            self.query_idx += 1
            return

        save_dict = {}

        # Model inputs (already resized/processed)
        if payload.get("observation/exterior_image_1_left") is not None:
            save_dict["input/exterior_image_1_left"] = payload["observation/exterior_image_1_left"]
        if payload.get("observation/wrist_image_left") is not None:
            save_dict["input/wrist_image_left"] = payload["observation/wrist_image_left"]
        save_dict["input/joint_position"] = payload["observation/joint_position"]
        save_dict["input/gripper_position"] = payload["observation/gripper_position"]

        # Raw images (pre-resize) in case you need to inspect original frames
        if obs.get("left_image") is not None:
            save_dict["raw/left_image"] = obs["left_image"]
        if obs.get("right_image") is not None:
            save_dict["raw/right_image"] = obs["right_image"]
        if obs.get("wrist_image") is not None:
            save_dict["raw/wrist_image"] = obs["wrist_image"]

        filename = self.save_dir / f"policy_query_{self.query_idx:06d}.npz"
        np.savez_compressed(filename, **save_dict)
        logger.info(f"Saved observation payload to {filename}")
        self.query_idx += 1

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
                            "prompt": self.current_prompt,
                        }

                        self.maybe_save_observation(obs, payload)
                        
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

                    # Binary gripper: >0.5 means close, else open
                    gripper_closed = bool(raw_action[-1] > 0.5)

                    # Combine joint velocities with binary gripper flag for logging
                    action_to_exec = np.concatenate([raw_action[:-1], [1.0 if gripper_closed else 0.0]])
                    action_to_exec = np.clip(action_to_exec, -1, 1)

                    print(f"Executing Action: {action_to_exec}", flush=True)

                    # ---------------------------------------------------------
                    # 4. Execute on Robot
                    # ---------------------------------------------------------

                    if self.cfg.wait_for_enter:
                        # Pause until user presses Enter; allow entering a new prompt to start a new task
                        user_in = await asyncio.to_thread(
                            input,
                            "Press Enter to execute the next action, or type a new prompt to start a new task: "
                        )
                        user_in = user_in.strip()
                        if user_in:
                            # Switch to new prompt and force a fresh policy query
                            self.current_prompt = user_in
                            self.pred_action_chunk = None
                            self.actions_from_chunk_completed = 0
                            logger.info(f"Switched prompt to: '{self.current_prompt}'")
                            continue  # Skip executing this action; fetch new chunk next loop

                    self.robot.move_joint_velocity(action_to_exec[:7])
                    # Binary gripper command (Robotiq 2F-85)
                    if gripper_closed:
                        self.robot.close_gripper(speed=50)
                    else:
                        self.robot.open_gripper(speed=50)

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
        asyncio.run(evaluator.run_eval_loop())
    except KeyboardInterrupt:
        logger.info("Stopping...")
    finally:
        evaluator.cleanup()
