"""evidence_relu_cap: evidence_relu with the weight flat beyond one half-width past the edge.

Run: python3 evaluate.py        (after constant_noise)

r = the beam's distance from the paddle's centre in half paddle widths (1 = the
paddle's own edge). The beam's likelihood is raised to w(r):

    w = 1                          for r <= 1 (caught)
    w = 1 + (mult_far - 1)(r - 1)  for r > 1  (missed), never below 1/64

mult_far is the weight one half-width past the edge, so the slope past the edge
is mult_far - 1. There is no jump at the edge; here w is capped at r = 2, which makes this evidence_edge with its edge weight fixed at 1. mult_far = 1 is
constant_noise. The core takes one multiplier per condition code, so missed
beams are binned into 7 bands of r and each band gets w at its mean r; every
caught beam is in band 0 and gets exactly 1. evidence_relu is the same without the cap.
"""

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from core import engine  # noqa: E402

CAP = 2.0  # w stays flat beyond one half-width past the edge, as in evidence_edge
EDGES = np.array([1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0])  # 8 bands: caught, then 7 bands of misses
PARAMS = {"noise_sd": engine.NOISE_SD, "mult_far": engine.MULT}
BAND_R = None  # mean r of each band, set by conditions()


def conditions(data):
    global BAND_R
    r = engine.relative_error(data)
    band = np.digitize(r, EDGES, right=True).astype(np.uint8)
    BAND_R = np.array([r[band == k].mean() for k in range(len(EDGES) + 1)])
    return band


def weight(r, mult_far):
    past = np.maximum(r - 1.0, 0.0)
    if CAP is not None:
        past = np.minimum(past, CAP - 1.0)
    w = 1.0 + (mult_far - 1.0) * past
    w[r <= 1.0] = 1.0
    return np.maximum(w, 1 / 64)


def make_point(noise_sd, mult_far):
    return engine.constant_noise(noise_sd, mults=tuple(weight(BAND_R, mult_far)))


def seeds(parent):
    sd = parent["noise_sd"]
    return [{"noise_sd": sd, "mult_far": 1.0},
            {"noise_sd": sd, "mult_far": 2.0},
            {"noise_sd": sd, "mult_far": 0.5}]


if __name__ == "__main__":
    engine.run_model(HERE, PARAMS, make_point, conditions, parent="constant_noise", seeds=seeds)
