import json
import time
import cv2
import numpy as np
import torch
from pathlib import Path
from geometry_msgs.msg import Twist, Vector3, Wrench
from aic_model.policy import (
    Policy,
    GetObservationCallback,
    MoveRobotCallback,
    SendFeedbackCallback,
)
from aic_control_interfaces.msg import MotionUpdate, TrajectoryGenerationMode
from aic_task_interfaces.msg import Task

HF_REPO_ID = "grkw/aic_act_policy"
INSERTION_FORCE_THRESHOLD = 8.0
MAX_DURATION_SEC = 45.0
IMAGE_SCALE = 0.25
CONTROL_RATE_HZ = 4.0


class MyACTPolicy(Policy):

    def __init__(self, parent_node):
        super().__init__(parent_node)
        self.get_logger().info("MyACTPolicy.__init__() starting...")
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.get_logger().info(f"Using device: {self.device}")
        self._load_model()
        self.get_logger().info("MyACTPolicy.__init__() complete!")

    def _load_model(self):
        try:
            from huggingface_hub import snapshot_download
            from lerobot.policies.act.modeling_act import ACTPolicy
            from lerobot.policies.act.configuration_act import ACTConfig
            from safetensors.torch import load_file
            import draccus

            self.get_logger().info(f"Loading model: {HF_REPO_ID}")
            policy_path = Path(
                snapshot_download(
                    repo_id=HF_REPO_ID,
                    allow_patterns=["config.json", "model.safetensors", "*.safetensors"],
                )
            )

            with open(policy_path / "config.json", "r") as f:
                config_dict = json.load(f)
                if "type" in config_dict:
                    del config_dict["type"]

            config = draccus.decode(ACTConfig, config_dict)
            self.policy = ACTPolicy(config)
            self.policy.load_state_dict(load_file(policy_path / "model.safetensors"))
            self.policy.eval()
            self.policy.to(self.device)

            stats_path = policy_path / "policy_preprocessor_step_3_normalizer_processor.safetensors"
            stats = load_file(stats_path)

            def get_stat(key, shape):
                return stats[key].to(self.device).view(*shape)

            self.img_stats = {
                "left":   {"mean": get_stat("observation.images.left_camera.mean",   (1,3,1,1)),
                           "std":  get_stat("observation.images.left_camera.std",    (1,3,1,1))},
                "center": {"mean": get_stat("observation.images.center_camera.mean", (1,3,1,1)),
                           "std":  get_stat("observation.images.center_camera.std",  (1,3,1,1))},
                "right":  {"mean": get_stat("observation.images.right_camera.mean",  (1,3,1,1)),
                           "std":  get_stat("observation.images.right_camera.std",   (1,3,1,1))},
            }

            self.state_mean  = get_stat("observation.state.mean", (1,-1))
            self.state_std   = get_stat("observation.state.std",  (1,-1))
            self.action_mean = get_stat("action.mean", (1,-1))
            self.action_std  = get_stat("action.std",  (1,-1))

            self.get_logger().info("Model loaded successfully!")

        except Exception as e:
            self.get_logger().error(f"Error loading model: {e}")
            raise

    @staticmethod
    def _image_to_tensor(raw_img, device, scale, mean, std):
        img_np = np.frombuffer(raw_img.data, dtype=np.uint8).reshape(
            raw_img.height, raw_img.width, 3
        )
        if scale != 1.0:
            img_np = cv2.resize(img_np, None, fx=scale, fy=scale,
                                interpolation=cv2.INTER_AREA)
        tensor = (
            torch.from_numpy(img_np)
            .permute(2, 0, 1).float().div(255.0)
            .unsqueeze(0).to(device)
        )
        return (tensor - mean) / std

    def _prepare_observation(self, obs_msg):
        obs = {
            "observation.images.left_camera":   self._image_to_tensor(obs_msg.left_image,   self.device, IMAGE_SCALE, self.img_stats["left"]["mean"],   self.img_stats["left"]["std"]),
            "observation.images.center_camera": self._image_to_tensor(obs_msg.center_image, self.device, IMAGE_SCALE, self.img_stats["center"]["mean"], self.img_stats["center"]["std"]),
            "observation.images.right_camera":  self._image_to_tensor(obs_msg.right_image,  self.device, IMAGE_SCALE, self.img_stats["right"]["mean"],  self.img_stats["right"]["std"]),
        }

        tcp_pose = obs_msg.controller_state.tcp_pose
        tcp_vel  = obs_msg.controller_state.tcp_velocity

        state_np = np.array([
            tcp_pose.position.x, tcp_pose.position.y, tcp_pose.position.z,
            tcp_pose.orientation.x, tcp_pose.orientation.y,
            tcp_pose.orientation.z, tcp_pose.orientation.w,
            tcp_vel.linear.x,  tcp_vel.linear.y,  tcp_vel.linear.z,
            tcp_vel.angular.x, tcp_vel.angular.y, tcp_vel.angular.z,
            *obs_msg.controller_state.tcp_error,
            *obs_msg.joint_states.position[:7],
        ], dtype=np.float32)

        state_tensor = torch.from_numpy(state_np).float().unsqueeze(0).to(self.device)
        obs["observation.state"] = (state_tensor - self.state_mean) / self.state_std
        return obs

    def _get_force(self, obs_msg):
        f = obs_msg.wrist_wrench.wrench.force
        return float(np.sqrt(f.x**2 + f.y**2 + f.z**2))

    def _make_velocity_command(self, action):
        motion_update = MotionUpdate()
        motion_update.velocity = Twist(
            linear=Vector3(x=float(action[0]), y=float(action[1]), z=float(action[2])),
            angular=Vector3(x=float(action[3]), y=float(action[4]), z=float(action[5])),
        )
        motion_update.header.frame_id = "base_link"
        motion_update.header.stamp = self.get_clock().now().to_msg()
        motion_update.target_stiffness = np.diag([80.0,80.0,80.0,40.0,40.0,40.0]).flatten()
        motion_update.target_damping   = np.diag([35.0,35.0,35.0,12.0,12.0,12.0]).flatten()
        motion_update.wrench_feedback_gains_at_tip = [0.5,0.5,0.5,0.0,0.0,0.0]
        motion_update.feedforward_wrench_at_tip = Wrench(
            force=Vector3(x=0.0,y=0.0,z=0.0),
            torque=Vector3(x=0.0,y=0.0,z=0.0),
        )
        motion_update.trajectory_generation_mode.mode = TrajectoryGenerationMode.MODE_VELOCITY
        return motion_update

    def insert_cable(self, task, get_observation, move_robot, send_feedback):
        self.get_logger().info(f"MyACTPolicy.insert_cable() task: {task}")
        self.policy.reset()

        start_time = time.time()
        step = 0
        inserted = False
        send_feedback("Starting insertion...")

        while True:
            loop_start = time.time()
            elapsed = loop_start - start_time

            if elapsed > MAX_DURATION_SEC:
                self.get_logger().info("Time limit reached")
                break

            obs_msg = get_observation()
            if obs_msg is None:
                self.sleep_for(0.1)
                continue

            force = self._get_force(obs_msg)
            self.get_logger().info(f"Step {step} | t={elapsed:.1f}s | force={force:.2f}N")

            if force > INSERTION_FORCE_THRESHOLD and elapsed > 2.0:
                self.get_logger().info(f"Insertion detected! force={force:.2f}N")
                send_feedback("Inserted!")
                inserted = True
                break

            try:
                obs_tensors = self._prepare_observation(obs_msg)
                with torch.inference_mode():
                    norm_action = self.policy.select_action(obs_tensors)
                action = (norm_action * self.action_std + self.action_mean)[0].cpu().numpy()
                move_robot(motion_update=self._make_velocity_command(action))
            except Exception as e:
                self.get_logger().error(f"Error: {e}")

            send_feedback(f"t={elapsed:.1f}s force={force:.2f}N")
            time.sleep(max(0.0, (1.0/CONTROL_RATE_HZ) - (time.time()-loop_start)))
            step += 1

        if inserted:
            self.sleep_for(3.0)

        self.get_logger().info(f"Done. inserted={inserted} steps={step}")
        return True