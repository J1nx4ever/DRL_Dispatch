import sys
import os
sys.path.insert(0, os.getcwd())
import dispatch_pb2
from predict import parse_observation

obs = dispatch_pb2.Observation()
obs.global_state.grade_gap = 0.02
obs.global_state.crusher_ore_tons_norm = 0.5
obs.global_state.progress = 0.4
obs.global_state.waiting_time = 120.0
obs.ego_truck.current_location_id = 2
for i in range(4):
    site = obs.load_sites.add()
    site.travel_time = 100
    site.queue_size = 5
    site.incoming_trucks = 3
    site.grade = 0.7
    site.busy = (i % 2 == 0)
for i in range(2):
    dump = obs.dump_sites.add()
    dump.queue_size = 2
    dump.empty_spot_count = 4
arr = parse_observation(obs)
print(arr.shape)
print(arr[:10])
