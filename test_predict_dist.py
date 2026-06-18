import numpy as np
from stable_baselines3 import PPO
from predict import parse_observation
import dispatch_pb2

model = PPO.load('ppo_mine_dispatch_v6.zip', device='cpu')
count = {0: 0, 1: 0, 2: 0, 3: 0}
for i in range(100):
    obs = dispatch_pb2.Observation()
    obs.global_state.grade_gap = np.random.uniform(-0.05, 0.05)
    obs.global_state.crusher_ore_tons_norm = np.random.uniform(0, 1)
    obs.global_state.progress = np.random.uniform(0, 1)
    obs.global_state.waiting_time = np.random.uniform(0, 200)
    obs.ego_truck.current_location_id = np.random.randint(0, 4)
    for j in range(4):
        site = obs.load_sites.add()
        site.travel_time = np.random.uniform(10, 300)
        site.queue_size = np.random.randint(0, 10)
        site.incoming_trucks = np.random.randint(0, 10)
        site.grade = np.random.uniform(0, 1)
        site.busy = np.random.choice([True, False])
    for j in range(2):
        dump = obs.dump_sites.add()
        dump.queue_size = np.random.randint(0, 10)
        dump.empty_spot_count = np.random.randint(0, 10)
    vec = parse_observation(obs)
    action, _ = model.predict(vec, deterministic=True)
    count[int(action)] += 1
print(count)
