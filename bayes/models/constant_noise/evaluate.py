"""The authors' constant-noise random-walk model, rerun with our engine. The baseline.

Run: python3 evaluate.py        (add --subjects 3 for a quick partial run)

The learner does not track low versus high noise and does not infer drift
speed: it assumes a drift SD of 15 and one noise SD per person, anywhere from
2 to 60. The search starts from the authors' 18 grid values and climbs from the
best of them (constant_noise_authors_grid stops at the grid). Fitted to paddle
location only.
"""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from core import engine  # noqa: E402

PARAMS = {"noise_sd": engine.NOISE_SD}
SEEDS = [{"noise_sd": sd} for sd in engine.NOISE_SDS]


def make_point(noise_sd):
    return engine.constant_noise(noise_sd)


if __name__ == "__main__":
    engine.run_model(HERE, PARAMS, make_point, seeds=SEEDS)
