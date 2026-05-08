import threading
import queue
import warnings
from concurrent import futures

import grpc
import gymnasium as gym
import numpy as np
from gymnasium import spaces
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CallbackList
from stable_baselines3.common.monitor import Monitor

import dispatch_pb2
import dispatch_pb2_grpc

# Ignore noisy deprecation warnings from third-party libraries.
warnings.filterwarnings("ignore", category=DeprecationWarning)


# Shared queues for communication between gRPC requests and the RL loop.
obs_queue = queue.Queue(maxsize=1)
action_queue = queue.Queue(maxsize=1)


class DispatchServicer(dispatch_pb2_grpc.DispatchServiceServicer):
    def GetNextDestination(self, request, context):
        # Receive the latest observation from AnyLogic and pass it to Gym.
        obs_array = self._parse_observation(request.obs)
        obs_queue.put(obs_array)

        # Block until PPO decides which load site to use next.
        action = action_queue.get()
        return dispatch_pb2.DispatchResponse(target_load_site_id=int(action))

    def _parse_observation(self, obs_msg):
        """Flatten the protobuf observation into a 28-d numpy vector."""
        features = []

        # Global state: [0, 1, 2]
        features.append(obs_msg.global_state.grade_gap)
        features.append(obs_msg.global_state.crusher_ore_tons_norm)
        features.append(obs_msg.global_state.progress)

        # Ego truck state: [3]
        features.append(obs_msg.ego_truck.current_location_id)

        # Four load sites: [4~23], each using five features.
        for site in obs_msg.load_sites:
            features.append(site.travel_time)
            features.append(site.queue_size)
            features.append(site.incoming_trucks)
            features.append(site.grade)
            features.append(float(site.busy))

        # Two dump sites: [24~27]+
        for dump in obs_msg.dump_sites:
            features.append(dump.queue_size)
            features.append(dump.empty_spot_count)

        return np.array(features, dtype=np.float32)


class AnyLogicEnv(gym.Env):
    def __init__(self):
        super().__init__()
        self.action_space = spaces.Discrete(4)
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(28,),
            dtype=np.float32,
        )
        self.current_obs = None

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        print("\n等待 AnyLogic 发送初始状态...")
        self.current_obs = obs_queue.get()
        print("已收到初始状态，开始训练/推理。")
        return self.current_obs, {}

    def step(self, action):
        """Interact with AnyLogic once and compute the reward."""
        # Penalty 1: discourage dispatching to crowded or distant load sites.
        base_idx = 4 + action * 5
        travel_time = self.current_obs[base_idx + 0]
        queue_size = self.current_obs[base_idx + 1]
        incoming = self.current_obs[base_idx + 2]
        wait_penalty = -(queue_size * 5.0 + incoming * 3.0 + travel_time * 0.1)

        # Send action to AnyLogic and wait for the next observation.
        action_queue.put(action)
        next_obs = obs_queue.get()

        # Penalty 2: discourage large grade deviation after the action.
        current_grade_gap = next_obs[0]
        grade_penalty = -abs(current_grade_gap) * 100.0

        reward = wait_penalty + grade_penalty

        # End the episode when the shift progress reaches 100%.
        progress = next_obs[2]
        terminated = bool(progress >= 1.0)
        truncated = False

        self.current_obs = next_obs
        info = {
            "grade_gap": current_grade_gap,
            "wait_penalty": float(wait_penalty),
            "grade_penalty": float(grade_penalty),
            "total_reward": float(reward),
        }
        return next_obs, reward, terminated, truncated, info


class StepPrintCallback(BaseCallback):
    def __init__(self, print_freq=1000, verbose=0):
        super().__init__(verbose)
        self.print_freq = print_freq

    def _on_step(self) -> bool:
        if self.num_timesteps % self.print_freq == 0:
            ep_rew_mean = self.model.ep_info_buffer[-1]["r"] if self.model.ep_info_buffer else 0
            print(f"步数: {self.num_timesteps} | 最近一回合奖励: {ep_rew_mean:.2f}")
        return True


class RewardTensorboardCallback(BaseCallback):
    def __init__(self, verbose=0):
        super().__init__(verbose)

    def _on_step(self) -> bool:
        if "infos" not in self.locals:
            return True

        for info in self.locals["infos"]:
            if "grade_gap" in info:
                self.logger.record("custom_metrics/grade_gap_abs", abs(info["grade_gap"]))
            if "wait_penalty" in info:
                self.logger.record("reward/wait_penalty", info["wait_penalty"])
            if "grade_penalty" in info:
                self.logger.record("reward/grade_penalty", info["grade_penalty"])
            if "total_reward" in info:
                self.logger.record("reward/step_total", info["total_reward"])
            if "episode" in info:
                episode_info = info["episode"]
                self.logger.record("episode/reward", episode_info["r"])
                self.logger.record("episode/length", episode_info["l"])
        return True


def serve_grpc():
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=10))
    dispatch_pb2_grpc.add_DispatchServiceServicer_to_server(DispatchServicer(), server)
    server.add_insecure_port("[::]:50051")
    server.start()
    print("gRPC 服务已启动，监听端口 50051...")
    server.wait_for_termination()


if __name__ == "__main__":
    grpc_thread = threading.Thread(target=serve_grpc, daemon=True)
    grpc_thread.start()

    raw_env = AnyLogicEnv()
    env = Monitor(raw_env)

    model = PPO(
        "MlpPolicy",
        env,
        verbose=1,
        tensorboard_log="./ppo_mine_tensorboard/",
        device="cpu",
    )
    callback = CallbackList([
        StepPrintCallback(print_freq=1000),
        RewardTensorboardCallback(),
    ])

    print("准备开始训练，请启动 AnyLogic 仿真并持续发送状态。")
    model.learn(
        total_timesteps=100000,
        callback=callback,
        tb_log_name="dispatch_run",
    )

    model.save("ppo_mine_dispatch_v2")
    env.close()
    print("训练完成，模型已保存。")
