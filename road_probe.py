"""A linear probe on CLIP ViT-B-32 (laion2b_s34b_b79k) image features that tells a frame taken on a street of a town
(buildings, houses or shops along the road: near 1) from one on a motorway or a road through open country (near 0):
the score of a frame is sigmoid(30 * f @ W + B), f its normalised image features (propose_segments' SCENE_SERVER,
ask 'probe'; road_scene_track, ROAD_OPEN). Trained 2026-12-26 on 48735 frames, one every 30 s of 1,320 videos of 464
channels (822 videos then open for review, at the analysis' 240p, and 499 reviewed drives, their 720p scaled to
240p), labelled by a vision model (Qwen3-VL-8B: town street, motorway, open country, town edge, no road view;
of 185 sure frames Sonnet read 4 the other way): 18101 town frames against 30634 on a motorway or in open country, the
unsure ones left out. Held out by channel its AUC is 0.987 (the TOWN_SCENES prompts 0.939, YOLO's counts 0.76 and
0.82). Files: mini ~/checks/highway-2026-12-26 (train.py, make_probe.py; labels/, emb/)."""
import base64

import numpy as np

B = 0.0007305997690657028
W = np.frombuffer(base64.b64decode(
    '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'), dtype=np.float32)
