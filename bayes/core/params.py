"""Kinds of learner parameter that the continuous search (continuous.py) can fit.

A model lists its learner parameters as {name: kind}. A kind says which values
the parameter may take:

  NOISE_SD   a noise SD, 2 to 60 (the authors' range)
  MULT       an evidence multiplier, 1/64 to 64
  POWER      a confidence power, 1/8 to 8
  choice(values)   one of a short list of values

The first three are continuous. They are searched on a lattice with steps of
about 1% in the parameter's logarithm, which is finer than the objective's own
jitter (the learner's ideal location lives on a 0.1 degree grid, so the
training log likelihood moves in small steps), and which lets evaluations be
shared between a participant's folds and keeps the learner's cached tables few.
Each lattice is laid out so that the parameter's old coarse grid (the authors'
17 noise SDs; multipliers in steps of sqrt(2), including exactly 1) falls on
lattice points.
"""

import math
from dataclasses import dataclass

LATTICE_STEP = 0.01  # aimed-for spacing of the lattice, in log units


@dataclass(frozen=True)
class Positive:
    """A positive number from lo to hi on a log lattice; index 0 is lo and index K is hi.

    coarse_ratio: the ratio between neighbouring values of the coarse grid that
    must fall on lattice points.
    """
    lo: float
    hi: float
    coarse_ratio: float
    unit_step = False  # the search may move it by many lattice steps at once

    @property
    def per_coarse(self):
        """Lattice steps per step of the coarse grid."""
        return max(1, round(math.log(self.coarse_ratio) / LATTICE_STEP))

    @property
    def K(self):
        return round(math.log(self.hi / self.lo) / math.log(self.coarse_ratio)) * self.per_coarse

    @property
    def step(self):
        """Lattice spacing in log units."""
        return math.log(self.hi / self.lo) / self.K

    def value(self, k):
        return round(self.lo * math.exp(self.step * k), 12)

    def position(self, v):
        """Where a value sits on the lattice, as a real-valued index."""
        return math.log(v / self.lo) / self.step

    def index(self, v):
        """The nearest lattice index, within the bounds."""
        return min(max(int(round(self.position(v))), 0), self.K)

    def coarse(self):
        """The coarse grid: every per_coarse-th lattice value."""
        return [self.value(k) for k in range(0, self.K + 1, self.per_coarse)]

    def record(self):
        return {"lo": self.lo, "hi": self.hi, "log_step": self.step}


@dataclass(frozen=True)
class Choice:
    """One of a short list of values; index k is the k-th value."""
    values: tuple
    unit_step = True  # the search moves it one value at a time

    @property
    def K(self):
        return len(self.values) - 1

    def value(self, k):
        return self.values[k]

    def position(self, v):
        return float(min(range(len(self.values)), key=lambda k: abs(self.values[k] - v)))

    def index(self, v):
        return int(self.position(v))

    def coarse(self):
        return list(self.values)

    def record(self):
        return {"values": list(self.values)}


NOISE_SD = Positive(2.0, 60.0, 30 ** (1 / 16))
MULT = Positive(1 / 64, 64.0, 2 ** 0.5)
POWER = Positive(1 / 8, 8.0, 2 ** 0.5)


def choice(values):
    return Choice(tuple(float(v) for v in values))


def is_kind(x):
    return isinstance(x, (Positive, Choice))
