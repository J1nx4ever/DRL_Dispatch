import argparse
import os
import queue
import threading
import warnings
from concurrent import futures

import grpc
import numpy as np
from stable_baselines3 import PPO

import dispatch_pb2
import dispatch_pb2_grpc


warnings.filterwarnings("ignore", category=DeprecationWarning)


MAX_TRAVEL_TIME = 600.0
MAX_QUEUE_SIZE = 20.0
MAX_INCOMING = 20.0
MAX_WAIT_TIME = 3000.0
MAX_EMPTY_SPOT = 10.0
MAX_LOCATION_ID = 3.0
GRADE_GAP_SCALE = 0.05

DEFAULT_MODEL_CANDIDATES = [
    "ppo_mine_dispatch_v8",
    "ppo_mine_dispatch_v9.zip",
    "ppo_mine_dispatch_v7",
    "ppo_mine_dispatch_v7.zip",
]

obs_queue = queue.Queue(maxsize=1)
action_queue = queue.Queue(maxsize=1)


def resolve_model_path():
    for candidate in DEFAULT_MODEL_CANDIDATES:
        if os.path.exists(candidate):
            return candidate
    raise FileNotFoundError(
        f"Model file not found. Checked: {', '.join(DEFAULT_MODEL_CANDIDATES)}"
    )


def flatten_observation(obs_msg):
    """Flatten the protobuf observation into the same raw 29-d vector used by serve.py."""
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

    return np.array(raw, dtype=np.float32)


def normalize_observation(raw):
    """Normalize the raw observation exactly like DispatchServicer._parse_observation in serve.py."""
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

    return np.array(norm, dtype=np.float32)


def parse_observation(obs_msg):
    """Return the normalized 29-d observation passed to PPO."""
    return normalize_observation(flatten_observation(obs_msg))


def load_dispatch_model(model_path=None, device="cpu"):
    """Load a trained PPO model for dispatch inference."""
    if model_path is None:
        model_path = resolve_model_path()

    print(f"[Model] Loading PPO model: {model_path}")
    model = PPO.load(model_path, device=device)
    print("[Model] Loaded.")
    print(f"  observation_space: {model.observation_space}")
    print(f"  action_space: {model.action_space}")
    return model


def predict_from_proto(model, obs_msg, deterministic=True):
    """Predict action from a protobuf observation message."""
    obs = parse_observation(obs_msg)
    action, _state = model.predict(obs, deterministic=deterministic)
    return int(action)


def predict_from_vector(model, obs_vector, deterministic=True):
    """Predict action from a normalized flattened observation vector."""
    action, _state = model.predict(obs_vector, deterministic=deterministic)
    return int(action)


def validate_observation(obs_vector, verbose=False):
    """Validate normalized observation vector format and values."""
    expected_dim = 29
    if len(obs_vector) != expected_dim:
        raise ValueError(f"Observation dimension error: expected {expected_dim}, got {len(obs_vector)}")
    if np.isnan(obs_vector).any():
        raise ValueError("Observation contains NaN")
    if np.isinf(obs_vector).any():
        raise ValueError("Observation contains Inf")

    if verbose:
        print(f"[验证] 观测维度: {len(obs_vector)}")
        print(f"[验证] 全局状态 | "
              f"grade_gap={obs_vector[0]:.3f} | "
              f"production={obs_vector[1]:.3f} | "
              f"progress={obs_vector[2]:.3f} | "
              f"waiting_time={obs_vector[3]:.3f}")
        print(f"[验证] 车辆位置: {int(obs_vector[4])}")
        for i in range(4):
            idx = 5 + i * 5
            print(f"[验证] 装卸点{i} | "
                  f"travel_time={obs_vector[idx+0]:.2f} | "
                  f"queue={obs_vector[idx+1]:.0f} | "
                  f"incoming={obs_vector[idx+2]:.0f} | "
                  f"grade={obs_vector[idx+3]:.3f} | "
                  f"busy={obs_vector[idx+4]:.0f}")
        for i in range(2):
            idx = 25 + i * 2
            print(f"[验证] 卸矿点{i} | "
                  f"queue={obs_vector[idx+0]:.0f} | "
                  f"spots={obs_vector[idx+1]:.0f}")
    
    return True


class DispatchServicer(dispatch_pb2_grpc.DispatchServiceServicer):
    def __init__(self):
        super().__init__()
        self.request_count = 0
    
    def GetNextDestination(self, request, context):
        self.request_count += 1
        obs_array = parse_observation(request.obs)
        truck_id = request.truck_id
        progress = request.obs.global_state.progress
        waiting_time = request.obs.global_state.waiting_time

        # 每10个请求输出一次详细信息
        if self.request_count % 10 == 1:
            print(f"\n[gRPC #{self.request_count}] 收到请求 | truck_id={truck_id}")
            try:
                validate_observation(obs_array, verbose=True)
            except Exception as e:
                print(f"[错误] 观测验证失败: {e}")
        else:
            print(
                f"[gRPC #{self.request_count}] 收到请求 | truck_id={truck_id} | "
                f"progress={progress:.3f} | waiting_time={waiting_time:.2f}"
            )

        obs_queue.put(obs_array)
        action = action_queue.get()

        print(f"[gRPC #{self.request_count}] 返回动作 | truck_id={truck_id} | action={int(action)}")
        return dispatch_pb2.DispatchResponse(target_load_site_id=int(action))


def serve_grpc(port=50051, max_workers=10):
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=max_workers))
    dispatch_pb2_grpc.add_DispatchServiceServicer_to_server(DispatchServicer(), server)
    server.add_insecure_port(f"[::]:{port}")
    server.start()
    print(f"gRPC 推理服务已启动，监听端口 {port}...")
    server.wait_for_termination()


def inference_loop(model, deterministic=True):
    print("推理线程已启动，等待 AnyLogic 状态...")
    inference_count = 0
    action_stats = {0: 0, 1: 0, 2: 0, 3: 0}  # 统计各动作的频率
    
    while True:
        obs = obs_queue.get()
        inference_count += 1
        
        try:
            # 验证观测数据
            validate_observation(obs, verbose=False)
            
            # 推理
            action, _state = model.predict(obs, deterministic=deterministic)
            action = int(action)
            action_stats[action] += 1
            
            # 每50次推理输出统计
            if inference_count % 50 == 0:
                total = sum(action_stats.values())
                print(f"\n[推理统计 #{inference_count}]")
                for a in range(4):
                    pct = action_stats[a] / total * 100 if total > 0 else 0
                    print(f"  装卸点{a}: {action_stats[a]:5d} ({pct:5.1f}%)")
            
            action_queue.put(action)
        
        except Exception as e:
            print(f"[错误 #{inference_count}] 推理失败: {e}")
            # 返回默认动作（装卸点0）
            action_queue.put(0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="启动 DRL 调度推理服务")
    parser.add_argument("--model-path", "-m", default=None,
                        help="PPO 模型文件路径，支持 .zip 或目录格式。如果不指定，将自动尝试默认模型名。")
    parser.add_argument("--device", "-d", default="cpu",
                        help="PyTorch 设备，例如 cpu 或 cuda:0")
    parser.add_argument("--port", "-p", type=int, default=50051,
                        help="gRPC 监听端口")
    parser.add_argument("--max-workers", type=int, default=10,
                        help="gRPC 线程池最大工作线程数")
    parser.add_argument("--no-deterministic", action="store_true",
                        help="禁用确定性推理")
    args = parser.parse_args()

    print("\n" + "="*60)
    print("DRL 调度推理服务启动")
    print("="*60)

    model = load_dispatch_model(model_path=args.model_path, device=args.device)

    print(f"\n[配置] gRPC 服务")
    print(f"  端口: {args.port}")
    print(f"  工作线程数: {args.max_workers}")
    print(f"  推理模式: {'确定性' if not args.no_deterministic else '非确定性'}")

    grpc_thread = threading.Thread(
        target=serve_grpc,
        args=(args.port, args.max_workers),
        daemon=True,
    )
    grpc_thread.start()

    print("\n[状态] 服务已启动，等待 AnyLogic 连接...\n")
    inference_loop(model, deterministic=not args.no_deterministic)
