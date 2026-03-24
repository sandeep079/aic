#
#  Copyright (C) 2026 Intrinsic Innovation LLC
#
#  Licensed under the Apache License, Version 2.0 (the "License");
#  you may not use this file except in compliance with the License.
#  You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
#  Unless required by applicable law or agreed to in writing, software
#  distributed under the License is distributed on an "AS IS" BASIS,
#  WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#  See the License for the specific language governing permissions and
#  limitations under the License.
#

import time

import numpy as np
from abc import ABC, abstractmethod
from aic_control_interfaces.msg import (
    JointMotionUpdate,
    MotionUpdate,
    TrajectoryGenerationMode,
)
from aic_model_interfaces.msg import Observation
from aic_task_interfaces.msg import Task
from geometry_msgs.msg import Pose, Vector3, Wrench
from rclpy.duration import Duration
from std_msgs.msg import Header
from tf2_ros.buffer import Buffer
from tf2_ros.transform_listener import TransformListener
from typing import Callable, Protocol


GetObservationCallback = Callable[[], Observation]


class MoveRobotCallback(Protocol):
    """Move the robot using either Cartesian or joint-space commands.

    This function is called by a policy to request robot motion. Either
    Cartesian or joint-space commands can be sent, but not both at the
    same time. One of the following must be set:
     - motion_update: cartesian motion commands
     - joint_motion_update: joint-space motion commands

    The MotionUpdate message contains a request to the Cartesian-space
    admittance controller. The details of this message are described
    in its message definition:
      https://github.com/intrinsic-dev/aic/blob/main/aic_interfaces/aic_control_interfaces/msg/MotionUpdate.msg

    The JointMotionUpdate message contains commands to the joint-space
    controller. The details of this message are described in its message definition:
      https://github.com/intrinsic-dev/aic/blob/main/aic_interfaces/aic_control_interfaces/msg/JointMotionUpdate.msg

    As a convenience, a reasonable set of parameters is populated in a MotionUpdate
    message by the create_motion_update(pose) function in the Policy class.
    """

    def __call__(
        self,
        motion_update: MotionUpdate = None,
        joint_motion_update: JointMotionUpdate = None,
    ) -> None: ...


SendFeedbackCallback = Callable[[str], None]


class Policy(ABC):
    def __init__(self, parent_node):
        self._parent_node = parent_node
        self.get_logger().info("Policy.__init__()")

    def get_logger(self):
        return self._parent_node.get_logger()

    def get_clock(self):
        return self._parent_node.get_clock()

    def time_now(self):
        """Return the current time from the node's clock (sim-time aware)."""
        return self.get_clock().now()

    def sleep_for(self, duration_sec: float) -> None:
        """Sleep for the given duration using the node's clock (sim-time aware)."""
        self.get_clock().sleep_for(Duration(seconds=duration_sec))

    def set_pose_target(
        self, move_robot: MoveRobotCallback, pose: Pose, frame_id: str = "base_link"
    ) -> None:
        """Invoke the move_robot callback to request the supplied Pose.

        This is a convenience function which populates a MotionUpdate message
        with a reasonable set of default parameters, and invokes the move_robot
        callback to request motion to the supplied pose.

        The robot can be controlled in several different ways. This function
        is intended to be the simplest way to move the arm around, by sending
        a desired pose (position and orientation) for the gripper's
        "tool control point" (TCP), which is the "pinch point" between the very
        end of the gripper fingers. The rest of the control stack will take care
        of moving all the arm's joints to so that the gripper TCP ends up in
        the desired position and orientation.

        The constants defined in this function are intended to provide
        reasonable default behavior if the arm is unable to achieve the
        requested pose. Different values for stiffness, damping, wrenches, and
        so on can be used for different types of arm behavior. These values
        are only intended to provide a starting point, and can be adjusted as
        desired.
        """
        motion_update = MotionUpdate(
            header=Header(
                frame_id=frame_id,
                stamp=self._parent_node.get_clock().now().to_msg(),
            ),
            pose=pose,
            target_stiffness=np.diag([90.0, 90.0, 90.0, 50.0, 50.0, 50.0]).flatten(),
            target_damping=np.diag([50.0, 50.0, 50.0, 20.0, 20.0, 20.0]).flatten(),
            feedforward_wrench_at_tip=Wrench(
                force=Vector3(x=0.0, y=0.0, z=0.0),
                torque=Vector3(x=0.0, y=0.0, z=0.0),
            ),
            wrench_feedback_gains_at_tip=[0.5, 0.5, 0.5, 0.0, 0.0, 0.0],
            trajectory_generation_mode=TrajectoryGenerationMode(
                mode=TrajectoryGenerationMode.MODE_POSITION,
            ),
        )
        try:
            move_robot(motion_update=motion_update)
        except Exception as ex:
            self.get_logger().info(f"move_robot exception: {ex}")

    @abstractmethod
    def insert_cable(
        self,
        task: Task,
        get_observation: GetObservationCallback,
        move_robot: MoveRobotCallback,
        send_feedback: SendFeedbackCallback,
    ) -> bool:
        """Called when the insert_cable task is requested by aic_engine"""
        pass




# -----------------------------------------------------

# ─────────────────────────────────────────────────────────────────────────────
# MyACTPolicy — Custom ACT Policy for AIC Competition
# ─────────────────────────────────────────────────────────────────────────────

import json
import time
import cv2
import torch
from pathlib import Path
from geometry_msgs.msg import Twist

HF_REPO_ID = "grkw/aic_act_policy"  # ← change to your model after training
INSERTION_FORCE_THRESHOLD = 8.0     # Newtons (keep below 20N)
MAX_DURATION_SEC = 45.0             # seconds
IMAGE_SCALE = 0.25                  # must match training
CONTROL_RATE_HZ = 4.0               # Hz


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
        from aic_control_interfaces.msg import MotionUpdate, TrajectoryGenerationMode
        from geometry_msgs.msg import Wrench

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