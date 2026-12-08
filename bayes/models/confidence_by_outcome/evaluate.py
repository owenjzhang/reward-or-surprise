"""confidence_by_outcome: constant_noise with the belief sharpened or flattened after each beam, by outcome.

Run: python3 evaluate.py        (after constant_noise; add --subjects 3 for a quick partial run)

The constant-noise model, plus two confidence powers. After the learner has
updated its belief on a beam, the whole belief is raised to a power and
renormalized: catch_power if the participant's paddle caught that beam,
miss_power if it missed. A power above 1 sharpens the belief (more confident,
so the following beams move it less), below 1 flattens it (less confident, so
the following beams move it more), and both at 1 is constant_noise. Unlike an
evidence multiplier, a power leaves the current best guess where it is; it
changes how the learner reacts to the beams that come after.

The idea being tested is that a catch builds confidence (a power above 1) and
a miss weakens it (a power below 1). Both powers are fitted freely, between
1/8 and 8, so the data decide.

The three parameters are fitted continuously. A power applied after every beam
does much the same job as the noise SD, so the training likelihood has two
separate good regions: a moderate noise SD with powers near or above 1, and a
large noise SD with both powers near 1/2. A climb from constant_noise's fit
alone often misses the second, so the search also starts from settings spread
over both (see seeds).
"""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from core import engine  # noqa: E402

PARAMS = {"noise_sd": engine.NOISE_SD, "miss_power": engine.POWER, "catch_power": engine.POWER}

# (noise SD, common power) pairs to start from besides constant_noise's fit. A
# smaller power goes with a larger noise SD.
REGIONS = [(60, 0.25), (60, 0.5), (45, 0.35), (32, 0.5), (24, 0.71), (14, 2), (14, 4)]


def conditions(data):
    """0 = the paddle missed the beam, 1 = it caught it."""
    return data.hit


def make_point(noise_sd, miss_power, catch_power):
    return engine.constant_noise(noise_sd, powers=(miss_power, catch_power))


def seeds(parent):
    """constant_noise's fit first, then the same noise SD with unequal powers, then both regions."""
    sd = parent["noise_sd"]
    start = lambda noise_sd, miss, catch: {"noise_sd": noise_sd, "miss_power": miss, "catch_power": catch}
    return ([start(sd, 1.0, 1.0), start(sd, 0.5, 2.0), start(sd, 2.0, 0.5)]
            + [start(noise_sd, power, power) for noise_sd, power in REGIONS])


if __name__ == "__main__":
    engine.run_model(HERE, PARAMS, make_point, conditions, parent="constant_noise", seeds=seeds)
