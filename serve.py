import queue
import threading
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


warnings.filterwarnings("ignore", category=DeprecationWarning)


MODEL_NAME = "ppo_mine_dispatch_v6"
TOTAL_TIMESTEPS = 200000

# Reward design:
# 1. Local reward: penalize ego truck last_cycle_waiting_time every step.
# 2. Global reward: evaluate final grade gap when one shift ends.
LOCAL_WAIT_PENALTY_WEIGHT = 1.0
GLOBAL_REWARD_GOOD = 8.0
GLOBAL_REWARD_OK = 3.0
GLOBAL_PENALTY_BAD = -10.0
GLOBAL_PENALTY_VERY_BAD = -20.0


obs_queue = queue.Queue(maxsize=1)
action_queue = queue.Queue(maxsize=1)


class DispatchServicer(dispatch_pb2_grpc.DispatchServiceServicer):
    def GetNextDestination(self, request, context):
        obs_array = self._parse_observation(request.obs)
        obs_queue.put(obs_array)

        action = action_queue.get()
        return dispatch_pb2.DispatchResponse(target_load_site_id=int(action))

    def _parse_observation(self, obs_msg):
        """Flatten the protobuf observation into a 30-d numpy vector."""
        features = [
            obs_msg.global_state.grade_gap,
            obs_msg.global_state.crusher_ore_tons_norm,
            obs_msg.global_state.progress,
            obs_msg.global_state.waiting_time,
            obs_msg.ego_truck.current_location_id,
            obs_msg.ego_truck.last_cycle_waiting_time,
        ]

        for site in obs_msg.load_sites:
            features.extend([
                site.travel_time,
                site.queue_size,
                site.incoming_trucks,
                site.grade,
                float(site.busy),
            ])

        for dump in obs_msg.dump_sites:
            features.extend([
                dump.queue_size,
                dump.empty_spot_count,
            ])

        return np.array(features, dtype=np.float32)


def compute_global_grade_reward(abs_grade_gap: float) -> float:
    """Grade gap thresholds are interpreted as percentages in decimal form."""
    if 0.01 <= abs_grade_gap <= 0.02:
        return GLOBAL_REWARD_GOOD
    if abs_grade_gap < 0.01:
        return GLOBAL_REWARD_OK
    if abs_grade_gap > 0.05:
        return GLOBAL_PENALTY_VERY_BAD
    return GLOBAL_PENALTY_BAD


class AnyLogicEnv(gym.Env):
    def __init__(self):
        super().__init__()
        self.action_space = spaces.Discrete(4)
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(30,),
            dtype=np.float32,
        )
        self.current_obs = None
        self.pending_reset_obs = None
        self.shift_rewards = []

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.shift_rewards = []

        if self.pending_reset_obs is not None:
            self.current_obs = self.pending_reset_obs
            self.pending_reset_obs = None
            print("[Env] Reset with cached first observation of the new shift.")
        else:
            print("[Env] Waiting for first observation from AnyLogic...")
            self.current_obs = obs_queue.get()

        print(
            f"[Env] Initial obs | progress={float(self.current_obs[2]):.3f} | "
            f"waiting_time={float(self.current_obs[3]):.2f} | "
            f"last_cycle_waiting_time={float(self.current_obs[5]):.2f}"
        )
        return self.current_obs, {}

    def step(self, action):
        prev_progress = float(self.current_obs[2])

        action_queue.put(action)
        next_obs = obs_queue.get()

        grade_gap = float(next_obs[0])
        production = float(next_obs[1])
        progress = float(next_obs[2])
        waiting_time = float(next_obs[3])
        last_cycle_waiting_time = float(next_obs[5])
        shift_finished = progress < prev_progress

        local_reward = -LOCAL_WAIT_PENALTY_WEIGHT * last_cycle_waiting_time
        global_reward = 0.0

        if shift_finished:
            global_reward = compute_global_grade_reward(abs(grade_gap))

        reward = local_reward + global_reward
        self.current_obs = next_obs
        self.shift_rewards.append(float(reward))

        info = {
            "grade_gap": grade_gap,
            "progress": progress,
            "waiting_time": waiting_time,
            "production": production,
            "last_cycle_waiting_time": last_cycle_waiting_time,
            "local_reward": float(local_reward),
            "global_reward": float(global_reward),
            "total_reward": float(reward),
        }

        if shift_finished:
            info.update({
                "shift_final_grade_gap": abs(grade_gap),
                "shift_final_production": production,
                "shift_total_reward": float(np.sum(self.shift_rewards)),
            })
            self.pending_reset_obs = next_obs
            self.shift_rewards = []

        terminated = shift_finished
        truncated = False
        return next_obs, reward, terminated, truncated, info


class StepPrintCallback(BaseCallback):
    def __init__(self, print_freq=100, verbose=0):
        super().__init__(verbose)
        self.print_freq = print_freq

    def _on_step(self) -> bool:
        if self.num_timesteps % self.print_freq == 0 and "infos" in self.locals and self.locals["infos"]:
            info = self.locals["infos"][0]
            print(
                f"Step: {self.num_timesteps} | total_reward={info.get('total_reward', 0.0):.2f} | "
                f"local_reward={info.get('local_reward', 0.0):.2f} | "
                f"global_reward={info.get('global_reward', 0.0):.2f} | "
                f"last_cycle_wait={info.get('last_cycle_waiting_time', 0.0):.2f} | "
                f"grade_gap={info.get('grade_gap', 0.0):.4f}"
            )
        return True


class RewardTensorboardCallback(BaseCallback):
    def __init__(self, verbose=0):
        super().__init__(verbose)

    def _on_step(self) -> bool:
        if "infos" not in self.locals:
            return True

        for info in self.locals["infos"]:
            scalar_names = {
                "custom_metrics/grade_gap": "grade_gap",
                "custom_metrics/progress": "progress",
                "waiting/total_time": "waiting_time",
                "waiting/last_cycle_time": "last_cycle_waiting_time",
                "production/crusher_ore_tons_norm": "production",
                "reward/local_reward": "local_reward",
                "reward/global_reward": "global_reward",
                "reward/step_total": "total_reward",
                "shift/final_grade_gap": "shift_final_grade_gap",
                "shift/final_production": "shift_final_production",
                "shift/total_reward": "shift_total_reward",
            }
            for tag, key in scalar_names.items():
                if key in info:
                    self.logger.record(tag, info[key])
        return True


def serve_grpc():
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=10))
    dispatch_pb2_grpc.add_DispatchServiceServicer_to_server(DispatchServicer(), server)
    server.add_insecure_port("[::]:50051")
    server.start()
    print("gRPC training server started on port 50051.")
    server.wait_for_termination()


if __name__ == "__main__":
    print("[Reward] Local reward punishes truck last_cycle_waiting_time.")
    print("[Reward] Global reward evaluates final grade gap at shift end.")

    grpc_thread = threading.Thread(target=serve_grpc, daemon=True)
    grpc_thread.start()

    env = Monitor(AnyLogicEnv())
    model = PPO(
        "MlpPolicy",
        env,
        verbose=1,
        tensorboard_log="./ppo_mine_tensorboard/",
        device="cpu",
    )

    callback = CallbackList([
        StepPrintCallback(print_freq=100),
        RewardTensorboardCallback(),
    ])

    print("Ready to train. Start the AnyLogic simulation.")
    model.learn(
        total_timesteps=TOTAL_TIMESTEPS,
        callback=callback,
        tb_log_name="dispatch_run",
    )

    model.save(MODEL_NAME)
    env.close()
    print(f"Training finished. Model saved as {MODEL_NAME}.")