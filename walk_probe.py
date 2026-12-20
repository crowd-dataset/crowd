"""A linear probe on CLIP ViT-B-32 (laion2b_s34b_b79k) image features that tells a frame taken on foot (a sidewalk, a
path) from one taken from a car: the score of a frame is sigmoid(30 * f @ W + B), f its normalised image features
(propose_segments' SCENE_SERVER, ask 'probe'). Trained 2026-12-19 on the 320x180 frames of contact sheets: 3,002
videos left out as walks (1) against 4,000 approved ones (0), on lin5080-2 in ~/walkclip (probe.py, final.py).
Held out by channel, 6+ of a sheet's 12 frames over 0.5 flagged 2,800 of the 3,002 walks, 52 of 4,000 approved
videos (1.3 percent: drives along a road's edge or in a bike lane) and 151 of 3,564 rejected ones (hxznR6-1DgE: 6)."""
import base64

import numpy as np

B = 0.15799184143543243
W = np.frombuffer(base64.b64decode(
    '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'), dtype=np.float32)
