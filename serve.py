import json
import os
import queue
import threading
import warnings
from concurrent import futures
from pathlib import Path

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


DEFAULT_CONFIG = {
    "training": {
        "model_name": "ppo_mine_dispatch_v7",
        "total_timesteps": 200000,
        "tensorboard_log": "./ppo_mine_tensorboard/",
        "tb_log_name": "dispatch_run",
        "device": "cpu",
    },
    "reward": {
        "mode": "terminal_only",
        "action_queue_weight": 1.0,
        "action_incoming_weight": 0.6,
        "action_busy_weight": 0.5,
        "target_grade": 0.75,
        "grade_direction_reward": 2.0,
        "grade_reward_1_to_2": 12.0,
        "grade_reward_below_1": 6.0,
        "grade_penalty_2_to_5": -8.0,
        "grade_penalty_above_5": -20.0,
        "production_target": 20000.0,
        "production_reward_reached": 15.0,
        "production_penalty_max": -15.0,
    },
    "observation": {
        "max_travel_time": 600.0,
        "max_queue_size": 20.0,
        "max_incoming": 20.0,
        "max_wait_time": 3000.0,
        "max_empty_spot": 10.0,
        "max_location_id": 3.0,
        "grade_gap_scale": 0.05,
    },
    "grpc": {
        "port": 50051,
        "max_workers": 1,
    },
    "ppo": {
        "n_steps": 1024,
        "batch_size": 64,
        "n_epochs": 10,
        "gamma": 0.99,
        "gae_lambda": 0.95,
        "learning_rate": 3e-4,
        "ent_coef": 0.01,
        "verbose": 1,
        "print_update_stats": True,
    },
    "callback": {
        "step_print_freq": 100,
    },
}


def deep_update(base, override):
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_update(merged[key], value)
        else:
            merged[key] = value
    return merged


def load_config():
    config_path = Path(os.environ.get("SERVE_CONFIG", "serve_config.json"))
    if not config_path.exists():
        print(f"[Config] {config_path} not found. Using built-in defaults.")
        return DEFAULT_CONFIG, config_path

    with config_path.open("r", encoding="utf-8") as f:
        user_config = json.load(f)
    return deep_update(DEFAULT_CONFIG, user_config), config_path


CONFIG, CONFIG_PATH = load_config()
TRAINING_CONFIG = CONFIG["training"]
REWARD_CONFIG = CONFIG["reward"]
OBS_CONFIG = CONFIG["observation"]
GRPC_CONFIG = CONFIG["grpc"]
PPO_CONFIG = CONFIG["ppo"]
CALLBACK_CONFIG = CONFIG["callback"]

MODEL_NAME = TRAINING_CONFIG["model_name"]
TOTAL_TIMESTEPS = int(TRAINING_CONFIG["total_timesteps"])

# Reward design. mode can be "terminal_only", "action_cost", or "action_cost_grade_direction".
REWARD_MODE = REWARD_CONFIG["mode"]
ACTION_QUEUE_WEIGHT = float(REWARD_CONFIG["action_queue_weight"])
ACTION_INCOMING_WEIGHT = float(REWARD_CONFIG["action_incoming_weight"])
ACTION_BUSY_WEIGHT = float(REWARD_CONFIG["action_busy_weight"])
TARGET_GRADE = float(REWARD_CONFIG["target_grade"])
GRADE_DIRECTION_REWARD = float(REWARD_CONFIG["grade_direction_reward"])
GRADE_REWARD_1_TO_2 = float(REWARD_CONFIG["grade_reward_1_to_2"])
GRADE_REWARD_BELOW_1 = float(REWARD_CONFIG["grade_reward_below_1"])
GRADE_PENALTY_2_TO_5 = float(REWARD_CONFIG["grade_penalty_2_to_5"])
GRADE_PENALTY_ABOVE_5 = float(REWARD_CONFIG["grade_penalty_above_5"])
PRODUCTION_TARGET = float(REWARD_CONFIG["production_target"])
PRODUCTION_REWARD_REACHED = float(REWARD_CONFIG["production_reward_reached"])
PRODUCTION_PENALTY_MAX = float(REWARD_CONFIG["production_penalty_max"])

# Observation normalization ranges
MAX_TRAVEL_TIME = float(OBS_CONFIG["max_travel_time"])
MAX_QUEUE_SIZE = float(OBS_CONFIG["max_queue_size"])
MAX_INCOMING = float(OBS_CONFIG["max_incoming"])
MAX_WAIT_TIME = float(OBS_CONFIG["max_wait_time"])
MAX_EMPTY_SPOT = float(OBS_CONFIG["max_empty_spot"])
MAX_LOCATION_ID = float(OBS_CONFIG["max_location_id"])
GRADE_GAP_SCALE = float(OBS_CONFIG["grade_gap_scale"])


obs_queue = queue.Queue(maxsize=1)
action_queue = queue.Queue(maxsize=1)


class DispatchServicer(dispatch_pb2_grpc.DispatchServiceServicer):
    def GetNextDestination(self, request, context):
        print(f"[gRPC] Received decision request from truck_id={request.truck_id}")
        obs_norm, obs_raw = self._parse_observation(request.obs)
        obs_queue.put((request.truck_id, obs_norm, obs_raw))

        action = action_queue.get()
        return dispatch_pb2.DispatchResponse(target_load_site_id=int(action))

    def _parse_observation(self, obs_msg):
        """Flatten the protobuf observation into a 29-d vector."""
        raw = [
            obs_msg.global_state.grade_gap,
            obs_msg.global_state.crusher_ore_tons_norm,
            obs_msg.global_state.progress,
            obs_msg.global_state.waiting_time,
            obs_msg.ego_truck.current_location_id,
        ]

        for site in obs_msg.load_sites:
            raw.extend([
                site.travel_time,
                site.queue_size,
                site.incoming_trucks,
                site.grade,
                float(site.busy),
            ])

        for dump in obs_msg.dump_sites:
            raw.extend([
                dump.queue_size,
                dump.empty_spot_count,
            ])

        norm = [
            float(np.clip(raw[0] / GRADE_GAP_SCALE, -1.0, 1.0)),
            float(raw[1]),
            float(raw[2]),
            float(np.clip(raw[3] / MAX_WAIT_TIME, 0.0, 1.0)),
            float(np.clip(raw[4] / MAX_LOCATION_ID, 0.0, 1.0)),
        ]

        idx = 5
        for _ in range(4):
            norm.extend([
                float(np.clip(raw[idx + 0] / MAX_TRAVEL_TIME, 0.0, 1.0)),
                float(np.clip(raw[idx + 1] / MAX_QUEUE_SIZE, 0.0, 1.0)),
                float(np.clip(raw[idx + 2] / MAX_INCOMING, 0.0, 1.0)),
                float(np.clip(raw[idx + 3], 0.0, 1.0)),
                float(raw[idx + 4]),
            ])
            idx += 5

        for _ in range(2):
            norm.extend([
                float(np.clip(raw[idx + 0] / MAX_QUEUE_SIZE, 0.0, 1.0)),
                float(np.clip(raw[idx + 1] / MAX_EMPTY_SPOT, 0.0, 1.0)),
            ])
            idx += 2

        return np.array(norm, dtype=np.float32), np.array(raw, dtype=np.float32)


def compute_grade_reward(abs_grade_gap: float) -> float:
    if 0.01 <= abs_grade_gap <= 0.02:
        return GRADE_REWARD_1_TO_2
    if abs_grade_gap < 0.01:
        return GRADE_REWARD_BELOW_1
    if abs_grade_gap > 0.05:
        return GRADE_PENALTY_ABOVE_5
    return GRADE_PENALTY_2_TO_5


def compute_production_reward(production: float) -> float:
    if production >= PRODUCTION_TARGET:
        return PRODUCTION_REWARD_REACHED
    shortfall_ratio = max(0.0, (PRODUCTION_TARGET - production) / PRODUCTION_TARGET)
    return PRODUCTION_PENALTY_MAX * shortfall_ratio


def get_selected_load_site_metrics(obs_raw, action):
    action = int(action)
    idx = 5 + action * 5
    return {
        "selected_queue_size": float(obs_raw[idx + 1]),
        "selected_incoming_trucks": float(obs_raw[idx + 2]),
        "selected_grade": float(obs_raw[idx + 3]),
        "selected_busy": float(obs_raw[idx + 4]),
    }


def compute_terminal_reward(next_obs_raw, shift_finished):
    grade_reward = 0.0
    production_reward = 0.0

    if shift_finished:
        grade_gap = float(next_obs_raw[0])
        production = float(next_obs_raw[1] * PRODUCTION_TARGET)  # Denormalize production

        # TODO: This assumes next_obs_raw at shift rollover still contains
        # the final metrics of the previous shift.
        # If AnyLogic resets production/grade_gap before sending this observation,
        # add explicit final_grade_gap/final_production fields in proto.
        grade_reward = compute_grade_reward(abs(grade_gap))
        production_reward = compute_production_reward(production)

    terminal_reward = grade_reward + production_reward
    return terminal_reward, {
        "grade_reward": float(grade_reward),
        "production_reward": float(production_reward),
        "terminal_reward": float(terminal_reward),
        "global_reward": float(terminal_reward),
    }


def compute_terminal_only_reward(current_obs_raw, next_obs_raw, action, shift_finished):
    terminal_reward, parts = compute_terminal_reward(next_obs_raw, shift_finished)
    parts.update({
        "action_cost_reward": 0.0,
        "grade_direction_reward": 0.0,
        "local_reward": 0.0,
        "total_reward": float(terminal_reward),
    })
    return terminal_reward, parts


def compute_action_cost_reward(current_obs_raw, next_obs_raw, action, shift_finished):
    metrics = get_selected_load_site_metrics(current_obs_raw, action)
    action_cost_reward = -(
        ACTION_QUEUE_WEIGHT * metrics["selected_queue_size"]
        + ACTION_INCOMING_WEIGHT * metrics["selected_incoming_trucks"]
        + ACTION_BUSY_WEIGHT * metrics["selected_busy"]
    )

    terminal_reward, parts = compute_terminal_reward(next_obs_raw, shift_finished)
    total_reward = action_cost_reward + terminal_reward
    parts.update(metrics)
    parts.update({
        "action_cost_reward": float(action_cost_reward),
        "grade_direction_reward": 0.0,
        "local_reward": float(action_cost_reward),
        "total_reward": float(total_reward),
    })
    return total_reward, parts


def compute_grade_direction_reward(current_obs_raw, action, target_grade=TARGET_GRADE):
    grade_gap = float(current_obs_raw[0])
    selected_grade = get_selected_load_site_metrics(current_obs_raw, action)["selected_grade"]

    if grade_gap > 0.0 and selected_grade > target_grade:
        return GRADE_DIRECTION_REWARD
    if grade_gap < 0.0 and selected_grade < target_grade:
        return GRADE_DIRECTION_REWARD
    return 0.0


def compute_action_cost_grade_direction_reward(current_obs_raw, next_obs_raw, action, shift_finished):
    action_reward, parts = compute_action_cost_reward(
        current_obs_raw,
        next_obs_raw,
        action,
        shift_finished,
    )
    grade_direction_reward = compute_grade_direction_reward(current_obs_raw, action)
    total_reward = action_reward + grade_direction_reward
    parts.update({
        "grade_direction_reward": float(grade_direction_reward),
        "local_reward": float(parts["action_cost_reward"] + grade_direction_reward),
        "total_reward": float(total_reward),
    })
    return total_reward, parts


REWARD_FUNCTIONS = {
    "terminal_only": compute_terminal_only_reward,
    "action_cost": compute_action_cost_reward,
    "action_cost_grade_direction": compute_action_cost_grade_direction_reward,
}


class DebugPPO(PPO):
    def __init__(self, *args, print_update_stats=True, **kwargs):
        super().__init__(*args, **kwargs)
        self.print_update_stats = print_update_stats
        self.update_count = 0

    def _policy_parameter_vector(self):
        return np.concatenate([
            param.detach().cpu().numpy().ravel()
            for param in self.policy.parameters()
        ])

    def _policy_gradient_norm(self):
        grad_sq_sum = 0.0
        has_grad = False
        for param in self.policy.parameters():
            if param.grad is None:
                continue
            grad = param.grad.detach()
            grad_sq_sum += float(grad.pow(2).sum().cpu().item())
            has_grad = True
        return grad_sq_sum ** 0.5 if has_grad else 0.0

    def train(self):
        before_params = self._policy_parameter_vector() if self.print_update_stats else None

        super().train()

        if not self.print_update_stats:
            return

        after_params = self._policy_parameter_vector()
        self.update_count += 1

        param_norm = float(np.linalg.norm(after_params))
        update_norm = float(np.linalg.norm(after_params - before_params))
        grad_norm = float(self._policy_gradient_norm())

        print(
            f"[PPO Update #{self.update_count}] "
            f"policy_param_norm={param_norm:.6f} | "
            f"policy_update_norm={update_norm:.6f} | "
            f"last_grad_norm={grad_norm:.6f}"
        )


class AnyLogicEnv(gym.Env):
    def __init__(self):
        super().__init__()
        self.action_space = spaces.Discrete(4)
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(29,),
            dtype=np.float32,
        )
        self.current_obs_norm = None
        self.current_obs_raw = None
        self.current_truck_id = None
        self.pending_reset_obs = None
        self.shift_rewards = []

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.shift_rewards = []

        if self.pending_reset_obs is not None:
            self.current_truck_id, self.current_obs_norm, self.current_obs_raw = self.pending_reset_obs
            self.pending_reset_obs = None
            print("[Env] Reset with cached first observation of the new shift.")
        else:
            print("[Env] Waiting for first observation from AnyLogic...")
            self.current_truck_id, self.current_obs_norm, self.current_obs_raw = obs_queue.get()

        print(
            f"[Env] Initial obs | truck_id={self.current_truck_id} | "
            f"progress={float(self.current_obs_raw[2]):.3f} | "
            f"waiting_time={float(self.current_obs_raw[3]):.2f} | "
            f"production={float(self.current_obs_raw[1]):.2f}"
        )
        return self.current_obs_norm, {}

    def step(self, action):
        prev_truck_id = self.current_truck_id
        prev_progress = float(self.current_obs_raw[2])
        prev_waiting_time = float(self.current_obs_raw[3])
        current_obs_raw = self.current_obs_raw

        action_queue.put(action)

        # In event-driven single-agent PPO, next_obs does not need to come from
        # the same truck. It is the next dispatch-request state after action_t.
        # AnyLogic must apply action_t before allowing the next truck request
        # into Python; otherwise the transition will be misaligned.
        next_truck_id, next_obs_norm, next_obs_raw = obs_queue.get()

        grade_gap = float(next_obs_raw[0])
        production = float(next_obs_raw[1])
        progress = float(next_obs_raw[2])
        waiting_time = float(next_obs_raw[3])

        shift_finished = progress < prev_progress
        delta_wait_time = 0.0 if shift_finished else max(0.0, waiting_time - prev_waiting_time)

        reward_func = REWARD_FUNCTIONS[REWARD_MODE]
        reward, reward_info = reward_func(
            current_obs_raw,
            next_obs_raw,
            action,
            shift_finished,
        )

        self.current_obs_norm = next_obs_norm
        self.current_obs_raw = next_obs_raw
        self.current_truck_id = next_truck_id
        self.shift_rewards.append(float(reward))

        info = {
            "prev_truck_id": prev_truck_id,
            "next_truck_id": next_truck_id,
            "grade_gap": grade_gap,
            "progress": progress,
            "waiting_time": waiting_time,
            "production": production,
            "delta_wait_time": delta_wait_time,
            "reward_mode": REWARD_MODE,
            "shift_finished": shift_finished,
        }
        info.update(reward_info)

        if shift_finished:
            info.update({
                "shift_final_grade_gap": abs(grade_gap),
                "shift_final_production": production,
                "shift_total_reward": float(np.sum(self.shift_rewards)),
            })

            # Cache the first observation of the next shift only if this observation is already after rollover.
            # If AnyLogic sends a terminal observation before reset, this should be replaced by waiting for a fresh obs in reset().
            self.pending_reset_obs = (next_truck_id, next_obs_norm, next_obs_raw)
            self.shift_rewards = []

        terminated = shift_finished
        truncated = False
        return next_obs_norm, reward, terminated, truncated, info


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
                f"action_cost={info.get('action_cost_reward', 0.0):.2f} | "
                f"grade_dir={info.get('grade_direction_reward', 0.0):.2f} | "
                f"delta_wait={info.get('delta_wait_time', 0.0):.2f} | "
                f"production={info.get('production', 0.0):.2f} | "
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
                "waiting/delta_time": "delta_wait_time",
                "production/current": "production",
                "reward/local_reward": "local_reward",
                "reward/grade_reward": "grade_reward",
                "reward/production_reward": "production_reward",
                "reward/terminal_reward": "terminal_reward",
                "reward/action_cost": "action_cost_reward",
                "reward/grade_direction": "grade_direction_reward",
                "reward/global_reward": "global_reward",
                "reward/step_total": "total_reward",
                "action/selected_queue_size": "selected_queue_size",
                "action/selected_incoming_trucks": "selected_incoming_trucks",
                "action/selected_busy": "selected_busy",
                "action/selected_grade": "selected_grade",
                "shift/final_grade_gap": "shift_final_grade_gap",
                "shift/final_production": "shift_final_production",
                "shift/total_reward": "shift_total_reward",
            }
            for tag, key in scalar_names.items():
                if key in info:
                    self.logger.record(tag, info[key])
        return True


def serve_grpc():
    grpc_port = int(GRPC_CONFIG["port"])
    grpc_workers = int(GRPC_CONFIG["max_workers"])
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=grpc_workers))
    dispatch_pb2_grpc.add_DispatchServiceServicer_to_server(DispatchServicer(), server)
    server.add_insecure_port(f"[::]:{grpc_port}")
    server.start()
    print(f"gRPC training server started on port {grpc_port} with max_workers={grpc_workers}.")
    server.wait_for_termination()


if __name__ == "__main__":
    if REWARD_MODE not in REWARD_FUNCTIONS:
        raise ValueError(f"Unknown REWARD_MODE: {REWARD_MODE}")

    print(f"[Config] Loaded from: {CONFIG_PATH}")
    print(f"[Reward] Mode: {REWARD_MODE}")
    print("[Reward] terminal_only: terminal grade reward + terminal production reward only.")
    print("[Reward] action_cost: action congestion cost + terminal reward.")
    print("[Reward] action_cost_grade_direction: action cost + grade direction reward + terminal reward.")
    print("[Train] One env.step equals one truck dispatch decision.")
    print("[Train] One episode equals one shift.")
    print(f"[Train] PPO will update policy after collecting n_steps={PPO_CONFIG['n_steps']} dispatch decisions.")
    print("[Train] Each PPO update prints policy parameter/update/gradient norms.")

    grpc_thread = threading.Thread(target=serve_grpc, daemon=True)
    grpc_thread.start()

    env = Monitor(AnyLogicEnv())
    model = DebugPPO(
        "MlpPolicy",
        env,
        n_steps=int(PPO_CONFIG["n_steps"]),
        batch_size=int(PPO_CONFIG["batch_size"]),
        n_epochs=int(PPO_CONFIG["n_epochs"]),
        gamma=float(PPO_CONFIG["gamma"]),
        gae_lambda=float(PPO_CONFIG["gae_lambda"]),
        learning_rate=float(PPO_CONFIG["learning_rate"]),
        ent_coef=float(PPO_CONFIG["ent_coef"]),
        verbose=int(PPO_CONFIG["verbose"]),
        tensorboard_log=TRAINING_CONFIG["tensorboard_log"],
        device=TRAINING_CONFIG["device"],
        print_update_stats=bool(PPO_CONFIG["print_update_stats"]),
    )

    callback = CallbackList([
        StepPrintCallback(print_freq=int(CALLBACK_CONFIG["step_print_freq"])),
        RewardTensorboardCallback(),
    ])

    print("Ready to train. Start the AnyLogic simulation.")
    model.learn(
        total_timesteps=TOTAL_TIMESTEPS,
        callback=callback,
        tb_log_name=TRAINING_CONFIG["tb_log_name"],
    )

    model.save(MODEL_NAME)
    env.close()
    print(f"Training finished. Model saved as {MODEL_NAME}.")
