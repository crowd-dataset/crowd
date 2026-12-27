"""Two linear probes on CLIP ViT-B-32 (laion2b_s34b_b79k) image features, as road_probe: the score of a frame is
sigmoid(30 * f @ W + B), f its normalised image features (propose_segments' SCENE_SERVER, ask 'probe';
view_probe_ask).
- KERB: a frame of a stop where the vehicle is out of the traffic (pulled over or parked at the roadside, or off the
  road in a car park, fuel station, driveway or yard: near 1) against one where it is in it (waiting at a light, a
  junction, a crossing or in a queue, a bus at its stop, or not standing at all: near 0). For kerb_stops (KERB_HINT,
  KERB_SURE). 6462 frames (1323 out of the traffic), three of each stop, of 1496 videos of 297 channels.
- FORWARD: a frame looking ahead along the road from a vehicle (near 1) against one out of its side or back, of its
  driver or inside, or not from a vehicle on a road (near 0). For side_forward_track (FORWARD_AT). 5277 frames (4383
  forward) of 3497 videos of 462 channels.
Trained 2026-12-27 (user: "Train it", after waits at traffic lights were cut as kerb stops and side views) on frames
of stops and cut stretches of past proposals and of approved segments, the mapping's 720p videos scaled to 240p,
labelled by Sonnet reading contact sheets. Held out by channel: KERB AUC 0.94 per stop (the KERB_SCENES prompts
0.80), FORWARD 0.96 per frame (the SIDE_SCENES prompts 0.80). Files: mini ~/checks/views-2026-12-27 (RUBRIC.md,
sample.py, train.py, compare.py, make.py; labels/, emb.npz)."""
import base64

import numpy as np

KERB_B = 0.0004470118224153187
KERB_W = np.frombuffer(base64.b64decode(
    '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'), dtype=np.float32)

FORWARD_B = -3.003913776732893
FORWARD_W = np.frombuffer(base64.b64decode(
    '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'), dtype=np.float32)
