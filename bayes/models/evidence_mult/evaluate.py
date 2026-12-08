"""evidence_mult: the constant-noise model plus a multiplier on the evidence from missed beams.

Run: python3 evaluate.py        (after constant_noise; add --subjects 3 for a quick partial run)

When the learner updates its belief on a beam the participant's paddle missed,
that beam's likelihood is raised to miss_evidence_mult. Above 1 means a bigger
correction after a miss than after a catch, below 1 a smaller one, and 1 is
the constant-noise model. There is no separate multiplier for caught beams:
with a single noise level it would do exactly what the noise SD already does.

Both parameters are fitted continuously, starting from constant_noise's fit.
"""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from core import engine  # noqa: E402

PARAMS = {"noise_sd": engine.NOISE_SD, "miss_evidence_mult": engine.MULT}


def conditions(data):
    """0 = the paddle missed the beam, 1 = it caught it."""
    return data.hit


def make_point(noise_sd, miss_evidence_mult):
    return engine.constant_noise(noise_sd, mults=(miss_evidence_mult, 1.0))


def seeds(parent):
    """Start from constant_noise's noise SD with the multiplier at 1."""
    return [{"noise_sd": parent["noise_sd"], "miss_evidence_mult": 1.0}]


if __name__ == "__main__":
    engine.run_model(HERE, PARAMS, make_point, conditions, parent="constant_noise", seeds=seeds)
