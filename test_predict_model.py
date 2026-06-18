import dispatch_pb2
import numpy as np
from stable_baselines3 import PPO
from predict import parse_observation

model = PPO.load('ppo_mine_dispatch_v6.zip', device='cpu')
print('model obs_space', model.observation_space)
print('model action_space', model.action_space)

examples = []

obs = dispatch_pb2.Observation()
obs.global_state.grade_gap = 0.01
obs.global_state.crusher_ore_tons_norm = 0.6
obs.global_state.progress = 0.4
obs.global_state.waiting_time = 30.0
obs.ego_truck.current_location_id = 0
for i in range(4):
    site = obs.load_sites.add()
    site.travel_time = 60 + 5*i
    site.queue_size = 3
    site.incoming_trucks = 2
    site.grade = 0.8 if i < 2 else 0.4
    site.busy = i % 2 == 0
for i in range(2):
    dump = obs.dump_sites.add()
    dump.queue_size = 2
    dump.empty_spot_count = 4
examples.append(('normal', parse_observation(obs)))

obs2 = dispatch_pb2.Observation()
obs2.global_state.grade_gap = 0.05
obs2.global_state.crusher_ore_tons_norm = 0.8
obs2.global_state.progress = 0.5
obs2.global_state.waiting_time = 20.0
obs2.ego_truck.current_location_id = 1
for i in range(4):
    site = obs2.load_sites.add()
    site.travel_time = 100 + 10*i
    site.queue_size = 5
    site.incoming_trucks = 3
    site.grade = 0.6 if i < 2 else 0.3
    site.busy = False
for i in range(2):
    dump = obs2.dump_sites.add()
    dump.queue_size = 1
    dump.empty_spot_count = 3
examples.append(('bad_grade', parse_observation(obs2)))

obs3 = dispatch_pb2.Observation()
obs3.global_state.grade_gap = 0.01
obs3.global_state.crusher_ore_tons_norm = 0.7
obs3.global_state.progress = 0.7
obs3.global_state.waiting_time = 200.0
obs3.ego_truck.current_location_id = 2
for i in range(4):
    site = obs3.load_sites.add()
    site.travel_time = 30 + 5*i
    site.queue_size = 8
    site.incoming_trucks = 5
    site.grade = 0.9 if i == 0 else 0.5
    site.busy = False
for i in range(2):
    dump = obs3.dump_sites.add()
    dump.queue_size = 3
    dump.empty_spot_count = 2
examples.append(('high_wait', parse_observation(obs3)))

for name, vec in examples:
    action, _ = model.predict(vec, deterministic=True)
    print(f'{name}: action={int(action)} vec0-10={vec[:10]}')
