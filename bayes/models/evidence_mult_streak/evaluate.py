"""evidence_mult_streak: evidence_mult with separate multipliers for a first miss and a repeated miss.

Run: python3 evaluate.py        (after evidence_mult; add --subjects 3 for a quick partial run)

The constant-noise model, with the likelihood of each missed beam raised to a
multiplier that depends on the previous trial of the same block:

- first miss: the previous trial's beam was caught, or this is the block's
  first trial (first_miss_mult);
- repeated miss: the previous trial's beam was also missed, so this is at
  least the second miss in a row (repeat_miss_mult).

Caught beams keep multiplier 1, as in evidence_mult. With the two multipliers
equal this is evidence_mult exactly. A trial's type uses only its own outcome
and the previous trial's, never anything later.

The three parameters are fitted continuously, starting from evidence_mult's
fit, so on the training blocks this model can never fit worse than evidence_mult.
"""

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from core import engine  # noqa: E402

PARAMS = {"noise_sd": engine.NOISE_SD, "first_miss_mult": engine.MULT, "repeat_miss_mult": engine.MULT}


def conditions(data):
    """0 = first miss, 1 = beam caught, 2 = repeated miss (the previous trial was also a miss)."""
    missed = data.hit == 0
    previous_missed = np.zeros_like(missed)
    previous_missed[:, :, 1:] = missed[:, :, :-1]  # a block's first trial has no previous trial
    return np.where(missed, np.where(previous_missed, 2, 0), 1).astype(np.uint8)


def make_point(noise_sd, first_miss_mult, repeat_miss_mult):
    return engine.constant_noise(noise_sd, mults=(first_miss_mult, 1.0, repeat_miss_mult))


def seeds(parent):
    """Start from evidence_mult's fit, with both multipliers at its miss multiplier."""
    mult = parent["miss_evidence_mult"]
    return [{"noise_sd": parent["noise_sd"], "first_miss_mult": mult, "repeat_miss_mult": mult}]


if __name__ == "__main__":
    engine.run_model(HERE, PARAMS, make_point, conditions, parent="evidence_mult", seeds=seeds)
