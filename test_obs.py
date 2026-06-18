#!/usr/bin/env python
"""Quick test to verify _parse_observation works correctly."""
import sys
import os

# Add proto path
proto_dir = os.path.join(os.path.dirname(__file__), 'src', 'main', 'proto')
if proto_dir not in sys.path:
    sys.path.insert(0, proto_dir)

import dispatch_pb2

# Create a sample observation message
obs_msg = dispatch_pb2.Observation()

# Fill in global state
obs_msg.global_state.grade_gap = 0.015
obs_msg.global_state.crusher_ore_tons_norm = 0.5
obs_msg.global_state.progress = 0.3
obs_msg.global_state.waiting_time = 120.0

# Fill in ego truck state
obs_msg.ego_truck.current_location_id = 1

# Add load sites (4 required)
for site_id in range(4):
    site = obs_msg.load_sites.add()
    site.site_id = site_id
    site.travel_time = 50.0 + site_id * 10
    site.queue_size = 3 + site_id
    site.incoming_trucks = 2
    site.grade = 0.6 + site_id * 0.05
    site.busy = (site_id % 2 == 0)

# Add dump sites (2 required)
for dump_id in range(2):
    dump = obs_msg.dump_sites.add()
    dump.site_id = dump_id
    dump.queue_size = 2 + dump_id
    dump.empty_spot_count = 5 - dump_id

# Test _parse_observation
from serve import DispatchServicer

servicer = DispatchServicer()
try:
    norm, raw = servicer._parse_observation(obs_msg)
    print(f"✓ _parse_observation succeeded")
    print(f"  norm shape: {norm.shape}, dtype: {norm.dtype}")
    print(f"  raw shape: {raw.shape}, dtype: {raw.dtype}")
    print(f"  norm[0:5]: {norm[0:5]}")
    print(f"  raw[0:5]: {raw[0:5]}")
    if norm.shape[0] == 29:
        print(f"✓ Correct observation size (29 dims)")
    else:
        print(f"✗ Wrong observation size: expected 29, got {norm.shape[0]}")
except Exception as e:
    print(f"✗ Error: {e}")
    import traceback
    traceback.print_exc()
