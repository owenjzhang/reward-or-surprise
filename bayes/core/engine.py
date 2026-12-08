"""Shared engine for the models: data, the compiled core, and running a model.

A model is a learner (a Bayesian observer of a drifting mean, see reference.py)
followed by baseline_paper's location-only response model. A model script says
which learner settings to search and calls run_model(); everything else is here.
A script can also replace the response model's chance of moving the paddle,
either by fitting the paper's formula separately for groups of trials or by
supplying columns whose weighted sum is the log odds of moving.

Protocol, identical for every model: per participant, 5-fold cross-validation
over the 15 blocks (fold f holds out blocks f, f + 5, f + 10). For each learner
setting the three response parameters are fitted by maximum likelihood on the
12 training blocks (with columns: one weight per column and move_sd_deg). The
setting with the best training likelihood is kept and
the 3 held-out blocks are scored at it. Log loss is the mean negative log
density of the participant's next paddle location, in nats, per degree.

The heavy work is in C++ (core.cpp and the headers next to it), compiled on
first use. Run check.py after changing any of it.
"""

import ctypes
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.ctypeslib import ndpointer

# Kinds of learner parameter for the continuous search, so that a model script
# can write engine.NOISE_SD, engine.MULT, engine.POWER and engine.choice(values).
from .params import MULT, NOISE_SD, POWER, choice, is_kind  # noqa: F401

HERE = Path(__file__).resolve().parent
DATA_DIR = Path(os.environ.get("INFER_PRED_RW_DATA", HERE.parents[1] / "data" / "random-walk-env"))
BUILD_DIR = HERE / "build"
# For developing the C++: set BAYES_CORE_SRC to a folder holding a private copy of
# the source files, and everything here (check.py and bench.py included)
# uses that copy, built separately, instead of the files next to this module.
SOURCE_DIR = Path(os.environ.get("BAYES_CORE_SRC", HERE)).resolve()
SOURCES = [name for name in ("core.cpp", "learner.hpp", "response.hpp", "columns.hpp", "landing.hpp", "fft360.hpp")
           if (SOURCE_DIR / name).exists()]
COMPILE = ["clang++", "-std=c++17", "-O3", "-mcpu=native", "-ffp-contract=fast",
           "-framework", "Accelerate", "-shared", "-fPIC"]

N_FOLDS = 5
N_THREADS = 8  # cap on cores used, to go easy on the laptop
MAX_CONDITIONS = 8
# Length of a learner setting: two noise SD levels, two drift SD levels, one
# evidence multiplier per condition code, and one confidence power per condition
# code. point() below builds one; core.cpp's kPointSize must agree (library()
# checks). Nothing else knows the layout.
POINT_SIZE = 4 + 2 * MAX_CONDITIONS
PARAM_NAMES = ("sigma_resp", "p_stay_lapse", "move_sd_deg")
MAX_RESPONSE_GROUPS = 4
MAX_COLUMNS = 16      # columns of the column model of moving; core.cpp's em_max_columns must agree
WEIGHT_BOUND = 12.0   # each column's weight is fitted between minus and plus this
MOVE_SD_BOUNDS = (0.5, 40.0)  # range of a fitted move_sd_deg, as in response.hpp
# The landing model (landing.hpp): where a move is aimed and how it scatters.
MAX_AIM = 8           # aim terms; core.cpp's em_max_aim must agree
# The landing model's scatter families and the names of their fitted numbers (landing.hpp).
SCATTERS = {
    "one_width": ("move_sd_deg",),
    "two_widths": ("move_sd_deg", "wide_share", "wide_sd_deg"),
    "by_distance": ("move_sd_deg", "distance_power"),
    "two_widths_by_distance": ("move_sd_deg", "wide_share", "wide_sd_deg", "distance_power"),
}
# Limits of those numbers (see the README): either width, the share of wide
# landings, how much wider the wide ones are (as the log of the ratio of the two
# concentrations), and the distance power.
LANDING_SD_BOUNDS = (1.00004668, 223.3933)   # degrees: concentrations 3283 (a paddle that stayed) and 0.001 (flat)
WIDE_SHARE_BOUNDS = (1 / (1 + np.exp(8.0)), 1 / (1 + np.exp(-3.0)))
WIDE_LOG_RATIO_BOUNDS = (0.2, 9.0)
DISTANCE_POWER_BOUNDS = (-0.5, 2.5)
# Scatters each fold's fit is started from, per family (a missing move_sd_deg is
# the one column_starts gives, or 8). With two widths the fit has more than one
# peak, so there are three starts: a few very exact landings among ordinary ones;
# ordinary landings with some much wider ones; and the given width with one
# landing in a hundred anywhere on the circle. See the README for how these
# were chosen.
_SPIKE, _FAR, _ANYWHERE = ({"move_sd_deg": 1.5, "wide_share": 0.9, "wide_sd_deg": 5.0},
                           {"move_sd_deg": 7.0, "wide_share": 0.05, "wide_sd_deg": 60.0},
                           {"wide_share": 0.01, "wide_sd_deg": 150.0})
SCATTER_STARTS = {
    "one_width": ({},),
    "two_widths": (_SPIKE, _FAR, _ANYWHERE),
    "by_distance": ({"distance_power": 0.0}, {"move_sd_deg": 5.0, "distance_power": 0.7}),
    "two_widths_by_distance": ({**_SPIKE, "distance_power": 0.0}, {**_FAR, "distance_power": 0.0},
                               {**_ANYWHERE, "distance_power": 0.7}),
}

# Common ingredients of learner settings.
MAIN_LEVELS = (10.0, 30.0)  # the paper's main model: noise SD and drift SD are each 10 or 30
DRIFT_SD = 15.0             # the drift SD the paper's constant-noise model assumes (the true value)
# The paper's grid for a fitted noise SD: 17 log-spaced values from 2 to 60, plus 20.
NOISE_SDS = np.unique(np.round(np.append(np.exp(np.linspace(np.log(2), np.log(60), 17)), 20.0), 12))
# Evidence multipliers from 1/8 to 8 in steps of sqrt(2); contains exactly 1.
MULTS = 2.0 ** np.linspace(-3, 3, 13)


def circ_diff(a, b):
    """Signed circular difference a - b in degrees, in [-180, 180)."""
    return (a - b + 180.0) % 360.0 - 180.0


# ---------------------------------------------------------------------------
# Learner settings
# ---------------------------------------------------------------------------

def point(noise_sds, drift_sds, mults=(), powers=()):
    """A learner setting as the POINT_SIZE numbers core.cpp takes.

    noise_sds, drift_sds: two levels each. mults: the evidence multiplier of
    each condition code. powers: the confidence power of each condition code
    (see reference.py). Codes not listed get 1, which leaves the learner as it is.
    """
    per_code = lambda values: (*values, *([1.0] * (MAX_CONDITIONS - len(values))))
    mults, powers = (tuple(float(v) for v in values) for values in (mults, powers))
    assert len(mults) <= MAX_CONDITIONS and len(powers) <= MAX_CONDITIONS
    return (*map(float, noise_sds), *map(float, drift_sds), *per_code(mults), *per_code(powers))


def main_model(mults=(), powers=()):
    """The paper's main random-walk learner (baseline_paper when all multipliers and powers are 1)."""
    return point(MAIN_LEVELS, MAIN_LEVELS, mults, powers)


def constant_noise(noise_sd, mults=(), drift_sd=DRIFT_SD, powers=()):
    """A learner with one fixed noise SD and one fixed drift SD (the paper's constant-noise model)."""
    return point((noise_sd, noise_sd), (drift_sd, drift_sd), mults, powers)


# ---------------------------------------------------------------------------
# Data and the compiled core
# ---------------------------------------------------------------------------

@dataclass
class Data:
    """Arrays are [subject, block, trial]."""
    ids: list
    obs: np.ndarray      # beam location
    paddle: np.ndarray   # paddle location, set before that trial's beam
    width: np.ndarray    # paddle width, 60 or 120
    hit: np.ndarray      # 1 if the paddle caught that trial's beam (uint8)
    # Response groups, for models whose move probability differs between kinds of
    # trial: each trial's group code (it governs the response made after that
    # trial) and the groups' names. The default is one group, the plain model.
    groups: np.ndarray = None
    group_names: tuple = ("",)
    # The column model of moving, used instead of the paper's formula when columns
    # is given: the log odds of moving after a trial is the weighted sum of that
    # trial's column values, [subject, block, trial, column], with one fitted
    # weight per column. column_starts, [subject, fold, column + 1], are the
    # weights each fold's fit starts from, then a starting move_sd_deg (0: none).
    columns: np.ndarray = None
    column_names: tuple = ()
    column_starts: np.ndarray = None
    # The landing model, used on top of the column model when landing is given
    # (see Landing). landing_starts, [subject, fold, start, parameter], are the
    # points each fold is fitted from; landing_floors, [subject, fold, parameter],
    # the point a fold's fit may not end below (move_sd_deg 0: none).
    landing: "Landing" = None
    landing_starts: np.ndarray = None
    landing_floors: np.ndarray = None

    def held_weights(self, s, f):
        """Weights that participant s's fold f cannot determine, as booleans.

        These are the columns (and, in a landing model, then the aim terms)
        that are zero on every response of the fold's training blocks. The
        fit leaves their weights exactly at their starts.
        """
        training = np.arange(self.obs.shape[1]) % N_FOLDS != f
        held = ~(self.columns[s][training][:, :-1] != 0).any(axis=(0, 1))
        if self.landing is not None and self.landing.names:
            held = np.append(held, ~(self.landing.columns[s][training][:, :-1] != 0).any(axis=(0, 1)))
        return held

    @property
    def n_responses(self):
        """Scored responses per participant."""
        return self.obs.shape[1] * (self.obs.shape[2] - 1)

    @property
    def param_names(self):
        """Names of the fitted response parameters, in the order the core returns them."""
        if self.landing is not None:
            return (*self.column_names, *self.landing.names, *SCATTERS[self.landing.scatter])
        if self.columns is not None:
            return (*self.column_names, PARAM_NAMES[2])
        if len(self.group_names) == 1:
            return PARAM_NAMES
        per_group = [f"{name}_{group}" for group in self.group_names for name in PARAM_NAMES[:2]]
        return (*per_group, PARAM_NAMES[2])


def _read_block_files(dirs):
    """Beam, paddle location and paddle width of every participant folder, each [subject, block, trial]."""
    obs, paddle, width = [], [], []
    for d in dirs:
        blocks = [json.loads(p.read_text()) for p in d.glob("*_block-*.json")]
        blocks.sort(key=lambda b: b["blockIdx"])
        obs.append([b["obs"] for b in blocks])
        paddle.append([b["betloc"] for b in blocks])
        width.append([b["betwid"] for b in blocks])
    return tuple(np.array(x, float) for x in (obs, paddle, width))


def load_data(n_subjects=None):
    """Every participant's data, or the first n_subjects participants'.

    Parsing the 450 block files is a third of a run's start-up, so the parsed
    arrays are kept in a cache file in the build folder. The cache is used only
    if every block file still has the name, size and modification time it had
    when the cache was written; otherwise the files are parsed again.
    """
    dirs = sorted(DATA_DIR.glob("sub-*"))
    if not dirs:
        raise FileNotFoundError(
            "Set INFER_PRED_RW_DATA to data/random-walk-env from "
            "https://github.com/cedricfoucault/infer-pred/tree/c7299303c521bf7ef102245d5d177b610553b870"
        )
    stamp = [str(DATA_DIR)]
    for d in dirs:
        with os.scandir(d) as entries:
            for entry in entries:
                if "_block-" in entry.name and entry.name.endswith(".json"):
                    info = entry.stat()
                    stamp.append(f"{d.name}/{entry.name}:{info.st_size}:{info.st_mtime_ns}")
    stamp = "\n".join(sorted(stamp))
    cache_path = BUILD_DIR / "data_cache.npz"
    arrays = None
    try:
        with np.load(cache_path) as cached:
            if str(cached["stamp"]) == stamp:
                arrays = tuple(cached[name] for name in ("obs", "paddle", "width"))
    except (OSError, KeyError, ValueError):
        pass  # no usable cache
    if arrays is None:
        arrays = _read_block_files(dirs)
        try:
            BUILD_DIR.mkdir(parents=True, exist_ok=True)
            fresh = cache_path.with_name(f"data_cache.{os.getpid()}.npz")
            np.savez(fresh, stamp=np.array(stamp), obs=arrays[0], paddle=arrays[1], width=arrays[2])
            os.replace(fresh, cache_path)
        except OSError:
            pass  # the cache is only a shortcut
    obs, paddle, width = (np.ascontiguousarray(x[:n_subjects]) for x in arrays)
    hit = (np.abs(circ_diff(obs, paddle)) < width / 2).astype(np.uint8)  # the paper's rule
    return Data([d.name.removeprefix("sub-") for d in dirs[:n_subjects]], obs, paddle, width, hit)


def relative_error(data):
    """How far each beam landed from the paddle's centre, in half paddle widths.

    Below 1 the beam was caught, above 1 it was missed. A ready-made ingredient
    for response_columns (see run_model).
    """
    return np.abs(circ_diff(data.obs, data.paddle)) / (data.width / 2)


def moved_last_time(data):
    """1 where the paddle was moved for this trial, that is, the previous response was a move.

    For the response made after trial t (the choice of the paddle's location
    for trial t + 1), the previous response is the one that put the paddle
    where it was on trial t, and it counts as a move if that location differs
    from trial t - 1's by more than 1e-9 degrees. A block's first trial has no
    previous response and gets 0. A ready-made ingredient for response_columns.
    """
    moved = np.zeros(data.paddle.shape)
    moved[:, :, 1:] = np.abs(circ_diff(data.paddle[:, :, 1:], data.paddle[:, :, :-1])) > 1e-9
    return moved


def _parent_fits(folder, data, parent):
    """The parent model's results.json entries for these participants."""
    path = Path(folder).parent / parent / "results.json"
    try:
        fitted = json.loads(path.read_text())["subjects"][:len(data.ids)]
    except FileNotFoundError:
        raise SystemExit(f"{path} is missing: run the parent model first") from None
    if [subject["subject"] for subject in fitted] != list(data.ids):
        raise SystemExit(f"{path} does not cover these participants: run the parent model first")
    return fitted


def _column_starts(folder, data, column_starts, parent):
    """Starting weights and move_sd_deg of every participant and fold, [subject, fold, column + 1].

    column_starts is what run_model was given: None, one dict for everybody, or
    a function of the parent's fitted response parameters. A missing weight
    starts at 0, a missing move_sd_deg at the core's default (written as 0).
    """
    names = (*data.column_names, PARAM_NAMES[2])
    starts = np.zeros((len(data.ids), N_FOLDS, len(names)))
    if column_starts is None:
        return starts

    def row(given):
        unknown = set(given) - set(names)
        if unknown:
            raise ValueError(f"column_starts names {sorted(unknown)}, which are not columns of this model")
        return [float(given.get(name, 0.0)) for name in names]

    if callable(column_starts):
        if parent is None:
            raise ValueError("column_starts as a function needs a parent model to read fitted parameters from")
        for s, subject in enumerate(_parent_fits(folder, data, parent)):
            for f, fold in enumerate(subject["folds"]):
                starts[s, f] = row(column_starts(dict(fold["params"])))
    else:
        starts[:] = row(column_starts)
    assert np.isfinite(starts).all()
    starts[..., :-1] = np.clip(starts[..., :-1], -WEIGHT_BOUND, WEIGHT_BOUND)
    move_sd = starts[..., -1]
    assert ((move_sd == 0) | ((move_sd >= MOVE_SD_BOUNDS[0]) & (move_sd <= MOVE_SD_BOUNDS[1]))).all(), \
        "a starting move_sd_deg must be within MOVE_SD_BOUNDS"
    return starts


class Landing:
    """Where a move is aimed and how it scatters; what run_model's landing(data) returns.

    terms: the aim terms, each (name, anchor, column, (lowest, highest)).
        anchor is a location in degrees and column a number, both for every
        trial, [subject, block, trial]; they govern the response made after
        that trial. The move after a trial is aimed at
            ideal + sum over terms of weight * column * (anchor - ideal)
        with one fitted weight per term, kept between lowest and highest (0
        must be allowed: it means no pull). (anchor - ideal) is the signed
        circular difference. Anchors and columns may use anything in the data
        but must not depend on fitted values. At most MAX_AIM terms.
    scatter: one of SCATTERS; how landings spread around the aim.
    aim_starts: further aim weights to start each fold's fit from, as dicts
        {name: start} (a missing weight starts at 0), besides the start that
        column_starts gives.
    """

    def __init__(self, terms, scatter="one_width", aim_starts=()):
        assert scatter in SCATTERS, f"scatter must be one of {list(SCATTERS)}"
        assert len(terms) <= MAX_AIM
        self.names = tuple(term[0] for term in terms)
        self.scatter = scatter
        shape = np.shape(terms[0][1]) if terms else None
        self.anchors = np.ascontiguousarray(np.stack([np.broadcast_to(t[1], shape) for t in terms], -1), float) if terms else None
        self.columns = np.ascontiguousarray(np.stack([np.broadcast_to(t[2], shape) for t in terms], -1), float) if terms else None
        self.bounds = np.array([t[3] for t in terms], float).reshape(len(terms), 2)
        assert (self.bounds[:, 0] <= 0).all() and (self.bounds[:, 1] >= 0).all(), "an aim weight of 0 must be allowed"
        for start in aim_starts:
            unknown = set(start) - set(self.names)
            assert not unknown, f"aim_starts names {sorted(unknown)}, which are not aim terms"
        self.aim_starts = tuple(dict(start) for start in aim_starts)


def landing_starts(data, given):
    """Where each fold's landing fit starts and its floor: [subject, fold, start, Q] and [subject, fold, Q].

    given: [subject, fold, Q] values of data.param_names to start from, 0 where
    there is none (a parent's fitted weights and move_sd_deg, say). That point
    is the fold's floor when it has a move_sd_deg; a floor without a wide_share
    has a single width. The starts take its weights and aim weights, and then
    each of the model's aim_starts, with each of the family's SCATTER_STARTS.
    """
    landing = data.landing
    names = data.param_names
    n_weights, n_aim = len(data.column_names), len(landing.names)
    floors = np.array(given, float)
    assert floors.shape == (len(data.ids), N_FOLDS, len(names)) and np.isfinite(floors).all()
    lo = np.array([-WEIGHT_BOUND] * n_weights + landing.bounds[:, 0].tolist())
    hi = np.array([WEIGHT_BOUND] * n_weights + landing.bounds[:, 1].tolist())
    floors[..., :n_weights + n_aim] = np.clip(floors[..., :n_weights + n_aim], lo, hi)
    move_sd = floors[..., n_weights + n_aim]
    assert ((move_sd == 0) | ((move_sd >= LANDING_SD_BOUNDS[0]) & (move_sd <= LANDING_SD_BOUNDS[1]))).all(), \
        "a starting move_sd_deg must be within LANDING_SD_BOUNDS"

    def with_values(base, values):
        out = base.copy()
        for name, value in values.items():
            out[..., names.index(name)] = value
        return out

    base = floors.copy()
    base[..., n_weights + n_aim + 1:] = 0.0          # only the weights and the width carry over to the starts
    aims = [{}] + [{name: aim.get(name, 0.0) for name in landing.names} for aim in landing.aim_starts]
    starts = [with_values(with_values(base, shape), aim) for aim in aims for shape in SCATTER_STARTS[landing.scatter]]
    return np.ascontiguousarray(np.stack(starts, axis=2)), floors


def _landing_starts(folder, data, column_starts, parent):
    """landing_starts from what run_model was given as column_starts.

    As for the column model (None, one dict for everybody, or a function of
    the parent's fitted response parameters), but the dicts may also name aim
    weights and the scatter's numbers.
    """
    names = data.param_names

    def row(given):
        unknown = set(given) - set(names)
        if unknown:
            raise ValueError(f"column_starts names {sorted(unknown)}, which are not parameters of this model")
        return [float(given.get(name, 0.0)) for name in names]

    given = np.zeros((len(data.ids), N_FOLDS, len(names)))
    if callable(column_starts):
        if parent is None:
            raise ValueError("column_starts as a function needs a parent model to read fitted parameters from")
        for s, subject in enumerate(_parent_fits(folder, data, parent)):
            for f, fold in enumerate(subject["folds"]):
                given[s, f] = row(column_starts(dict(fold["params"])))
    elif column_starts is not None:
        given[:] = row(column_starts)
    return landing_starts(data, given)


def landing_summary(data, params, held):
    """What results.json records about a landing model's fits, from params [subject, fold, parameter].

    Per aim weight and per scatter number, the folds that ended at its lowest
    and at its highest limit, [lowest, highest]; the limits themselves; and the
    folds that ended on a single width (the fold's floor: wide_share 0).
    For wide_sd_deg the limits are on how much wider than move_sd_deg it is:
    "lowest" is barely wider (the two widths are then nearly one), "highest"
    is flat (wide landings can be anywhere on the circle).
    """
    from . import reference  # here: reference.py imports this module

    landing = data.landing
    n_weights, n_aim = len(data.column_names), len(landing.names)
    count = lambda low, high: [int(low.sum()), int(high.sum())]
    at = {}
    for j, name in enumerate(landing.names):
        value, free = params[..., n_weights + j], ~held[..., n_weights + j]
        at[name] = count((value <= landing.bounds[j, 0] + 1e-6) & free, (value >= landing.bounds[j, 1] - 1e-6) & free)
    numbers = dict(zip(SCATTERS[landing.scatter], np.moveaxis(params[..., n_weights + n_aim:], -1, 0)))
    log_kappa = np.vectorize(lambda sd: np.log(reference.kappa_from_sd(sd)))
    limits = np.log(reference.KAPPA_LIMITS)
    narrow = log_kappa(numbers["move_sd_deg"])
    at["move_sd_deg"] = count(narrow >= limits[1] - 1e-6, narrow <= limits[0] + 1e-6)
    out = {}
    if "wide_share" in numbers:
        share = numbers["wide_share"]
        two = share > 0
        wide = log_kappa(numbers["wide_sd_deg"])
        at["wide_share"] = count(two & (share <= WIDE_SHARE_BOUNDS[0] * (1 + 1e-6)), share >= WIDE_SHARE_BOUNDS[1] * (1 - 1e-6))
        at["wide_sd_deg"] = count(two & (narrow - wide <= WIDE_LOG_RATIO_BOUNDS[0] + 1e-6),
                                  two & ((narrow - wide >= WIDE_LOG_RATIO_BOUNDS[1] - 1e-6) | (wide <= limits[0] + 1e-6)))
        out["folds_with_one_width"] = int((~two).sum())
    if "distance_power" in numbers:
        power = numbers["distance_power"]
        at["distance_power"] = count(power <= DISTANCE_POWER_BOUNDS[0] + 1e-6, power >= DISTANCE_POWER_BOUNDS[1] - 1e-6)
    return {
        "landing": {"scatter": landing.scatter, "aim_bounds": dict(zip(landing.names, landing.bounds.tolist())),
                    "aim_starts": list(landing.aim_starts), "starts_per_fold": int(data.landing_starts.shape[2])},
        "folds_with_landing_number_at_bound": at,
        **out,
    }


_f64 = lambda nd: ndpointer(np.float64, ndim=nd, flags="C_CONTIGUOUS")
_u8 = lambda nd: ndpointer(np.uint8, ndim=nd, flags="C_CONTIGUOUS")
_i32 = lambda nd: ndpointer(np.int32, ndim=nd, flags="C_CONTIGUOUS")
_lib = None


def library():
    """The compiled core, built first if it is missing or out of date."""
    global _lib
    if _lib is not None:
        return _lib
    build_dir = BUILD_DIR if SOURCE_DIR == HERE else SOURCE_DIR / "build"
    lib_path = build_dir / "libcore.dylib"
    newest = max((SOURCE_DIR / s).stat().st_mtime for s in SOURCES)
    if not lib_path.exists() or lib_path.stat().st_mtime < newest:
        import subprocess  # only needed when building
        build_dir.mkdir(parents=True, exist_ok=True)
        # Build beside the target and rename, so a process already using the old
        # library is not disturbed.
        fresh = lib_path.with_name(f"libcore.{os.getpid()}.dylib")
        subprocess.run([*COMPILE, "-o", str(fresh), str(SOURCE_DIR / "core.cpp")], check=True)
        os.replace(fresh, lib_path)
    lib = ctypes.CDLL(str(lib_path))
    lib.em_point_size.restype = ctypes.c_int
    assert lib.em_point_size() == POINT_SIZE
    lib.em_stats.argtypes = [_f64(1), ctypes.c_int]
    lib.em_stats.restype = None
    lib.em_ideal_block.argtypes = [_f64(1), _u8(1), ctypes.c_int, _f64(1), _f64(1)]
    lib.em_ideal_block.restype = None
    lib.em_block_loglik.argtypes = [_f64(1), _f64(1), _f64(1), ctypes.c_int, _u8(1), ctypes.c_int,
                                    _f64(1), _f64(1)]
    lib.em_block_loglik.restype = ctypes.c_double
    lib.em_eval.argtypes = [_f64(3), _f64(3), _u8(3), _u8(3), ctypes.c_int,
                            ctypes.c_int, ctypes.c_int, ctypes.c_int,
                            _i32(1), _f64(2), ctypes.c_int, ctypes.c_int, ctypes.c_int,
                            _f64(2), _f64(2), _f64(3)]
    lib.em_eval.restype = None
    lib.em_max_columns.restype = ctypes.c_int
    assert lib.em_max_columns() == MAX_COLUMNS
    assert ctypes.c_double.in_dll(lib, "em_weight_bound_value").value == WEIGHT_BOUND
    lib.em_eval_columns.argtypes = [_f64(3), _f64(3), _u8(3), _f64(4), ctypes.c_int, _f64(3),
                                    ctypes.c_int, ctypes.c_int, ctypes.c_int,
                                    _i32(1), _f64(2), ctypes.c_int, ctypes.c_int, ctypes.c_int,
                                    _f64(2), _f64(2), _f64(3)]
    lib.em_eval_columns.restype = None
    lib.em_block_loglik_columns.argtypes = [_f64(1), _f64(1), _f64(1), ctypes.c_int, _f64(2), ctypes.c_int,
                                            _f64(1), _f64(1)]
    lib.em_block_loglik_columns.restype = ctypes.c_double
    lib.em_fit_columns.argtypes = [_f64(2), _f64(2), _f64(2), ctypes.c_int, ctypes.c_int, _f64(3), ctypes.c_int,
                                   _f64(1), _f64(1)]
    lib.em_fit_columns.restype = ctypes.c_double
    if hasattr(lib, "em_block_loglik_landing"):  # the landing model (landing.hpp)
        assert lib.em_max_aim() == MAX_AIM
        lib.em_landing_param_count.argtypes = [ctypes.c_int] * 3
        lib.em_block_loglik_landing.argtypes = [_f64(1), _f64(1), ctypes.c_int, _f64(2), ctypes.c_int,
                                                _f64(2), _f64(2), ctypes.c_int, ctypes.c_int, _f64(1), _f64(1)]
        lib.em_block_loglik_landing.restype = ctypes.c_double
        lib.em_fit_landing.argtypes = [_f64(2), _f64(2), ctypes.c_int, ctypes.c_int, _f64(3), ctypes.c_int,
                                       _f64(3), _f64(3), ctypes.c_int, ctypes.c_int, _f64(2), _f64(1), _f64(1)]
        lib.em_fit_landing.restype = ctypes.c_double
        lib.em_eval_landing.argtypes = [
            _f64(3), _f64(3), _u8(3), _f64(4), ctypes.c_int,
            _f64(4), _f64(4), ctypes.c_int, ctypes.c_int, _f64(2), _f64(4), ctypes.c_int, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, _i32(1), _f64(2), ctypes.c_int,
            ctypes.c_int, ctypes.c_int, _f64(2), _f64(2), _f64(3)]
        lib.em_landing_evaluations.argtypes = [ctypes.c_int]
        lib.em_landing_evaluations.restype = ctypes.c_longlong
    _lib = lib
    return lib


def ideal_locations(obs, cond, setting):
    """Ideal paddle location for the next trial after each beam of one block."""
    out = np.empty(obs.size)
    library().em_ideal_block(np.ascontiguousarray(obs, float), np.ascontiguousarray(cond, np.uint8),
                             obs.size, np.array(setting, float), out)
    return out


def block_log_likelihood(obs, paddle, ideal, params, group=None, columns=None):
    """Log density of each next paddle location in one block (the C++ version).

    params: (sigma_resp, p_stay_lapse, move_sd_deg), or with response groups a
    (sigma_resp, p_stay_lapse) pair per group followed by move_sd_deg, with
    group giving each trial's group code. With columns ([trial, column], the
    column model of moving): one weight per column followed by move_sd_deg.
    """
    out = np.empty(obs.size - 1)
    if columns is not None:
        columns = np.ascontiguousarray(columns, float)
        library().em_block_loglik_columns(
            np.ascontiguousarray(obs, float), np.ascontiguousarray(paddle, float),
            np.ascontiguousarray(ideal, float), obs.size, columns, columns.shape[1], np.array(params, float), out)
        return out
    group = np.zeros(obs.size, np.uint8) if group is None else np.ascontiguousarray(group, np.uint8)
    library().em_block_loglik(np.ascontiguousarray(obs, float), np.ascontiguousarray(paddle, float),
                              np.ascontiguousarray(ideal, float), obs.size, group, (len(params) - 1) // 2,
                              np.array(params, float), out)
    return out


def fit_columns(obs, paddle, ideal, columns, start):
    """One fit of the column model to whole blocks from one starting point (for checks).

    obs, paddle, ideal: [block, trial]. columns: [block, trial, column].
    start: one weight per column, then a starting move_sd_deg (0: the default).
    Returns the log likelihood and the fitted weights followed by move_sd_deg.
    """
    columns = np.ascontiguousarray(columns, float)
    out = np.empty(columns.shape[2] + 1)
    ll = library().em_fit_columns(np.ascontiguousarray(obs, float), np.ascontiguousarray(paddle, float),
                                  np.ascontiguousarray(ideal, float), obs.shape[0], obs.shape[1],
                                  columns, columns.shape[2], np.array(start, float), out)
    return ll, out


def _aim_arrays(anchors, aim_columns, shape):
    """Anchors and aim columns as contiguous arrays of the given shape plus a term axis (possibly empty)."""
    out = []
    for a in (anchors, aim_columns):
        a = np.zeros((*shape, 0)) if a is None else np.asarray(a, float)
        assert a.shape[:-1] == tuple(shape), "anchors and aim columns must be [..., trial, term]"
        out.append(np.ascontiguousarray(a if a.shape[-1] else np.zeros((*shape, 1))))  # never a null pointer
    return out[0], out[1], (0 if anchors is None else np.asarray(anchors).shape[-1])


def block_log_likelihood_landing(paddle, ideal, columns, anchors, aim_columns, params, scatter="one_width"):
    """Log density of each next paddle location in one block under the landing model (the C++ version).

    columns: [trial, column]. anchors, aim_columns: [trial, term] or None.
    params: as reference.location_log_likelihood_landing.
    """
    out = np.empty(len(paddle) - 1)
    columns = np.ascontiguousarray(columns, float)
    anchors, aim_columns, n_aim = _aim_arrays(anchors, aim_columns, (len(paddle),))
    library().em_block_loglik_landing(
        np.ascontiguousarray(paddle, float), np.ascontiguousarray(ideal, float), len(paddle),
        columns, columns.shape[1], anchors, aim_columns, n_aim, list(SCATTERS).index(scatter),
        np.array(params, float), out)
    return out


def fit_landing(paddle, ideal, columns, anchors, aim_columns, aim_bounds, start, scatter="one_width"):
    """One fit of the landing model to whole blocks from one starting point (for checks).

    paddle, ideal: [block, trial]. columns: [block, trial, column]. anchors,
    aim_columns: [block, trial, term]. aim_bounds: [term, 2]. start: the
    parameters to start from, as reference.location_log_likelihood_landing
    takes them. Returns the log likelihood and the fitted parameters.
    """
    columns = np.ascontiguousarray(columns, float)
    anchors, aim_columns, n_aim = _aim_arrays(anchors, aim_columns, paddle.shape)
    bounds = np.ascontiguousarray(np.reshape(aim_bounds, (-1, 2)) if n_aim else np.zeros((1, 2)), float)
    out = np.empty(len(start))
    ll = library().em_fit_landing(
        np.ascontiguousarray(paddle, float), np.ascontiguousarray(ideal, float), paddle.shape[0], paddle.shape[1],
        columns, columns.shape[2], anchors, aim_columns, n_aim, list(SCATTERS).index(scatter),
        bounds, np.array(start, float), out)
    return ll, out


def eval_stats(reset=False):
    """Totals over evaluate() calls so far: (wall seconds inside the core, worker-seconds of work, tasks).

    The second divided by (threads x the first) is the share of the time the
    threads were working; the second divided by the third is the compute per task.
    """
    out = np.empty(3)
    library().em_stats(out, int(reset))
    return float(out[0]), float(out[1]), int(out[2])


def evaluate(data, cond, subjects, settings, n_threads=N_THREADS):
    """Cross-validated fit of a list of tasks; task k is participant subjects[k] with settings[k].

    Returns the training and the held-out log likelihood, each [task, fold],
    and the fitted response parameters [task, fold, len(data.param_names)].
    """
    subjects = np.ascontiguousarray(subjects, dtype=np.int32)
    settings = np.ascontiguousarray(settings, dtype=float).reshape(len(subjects), POINT_SIZE)
    shape = (len(subjects), N_FOLDS)
    train, heldout, params = np.empty(shape), np.empty(shape), np.empty((*shape, len(data.param_names)))
    n_subj, n_blocks, n_trials = data.obs.shape
    if data.landing is not None:
        landing = data.landing
        columns = np.ascontiguousarray(data.columns, float)
        anchors, aim_columns, n_aim = _aim_arrays(landing.anchors, landing.columns, data.obs.shape)
        bounds = np.ascontiguousarray(landing.bounds if n_aim else np.zeros((1, 2)), float)
        starts = np.ascontiguousarray(data.landing_starts, float)
        floors = None if data.landing_floors is None else np.ascontiguousarray(data.landing_floors, float)
        assert starts.shape == (n_subj, N_FOLDS, starts.shape[2], params.shape[2])
        assert floors is None or floors.shape == (n_subj, N_FOLDS, params.shape[2])
        library().em_eval_landing(data.obs, data.paddle, np.ascontiguousarray(cond, np.uint8),
                                  columns, columns.shape[3], anchors, aim_columns, n_aim,
                                  list(SCATTERS).index(landing.scatter), bounds, starts, starts.shape[2],
                                  None if floors is None else floors.ctypes.data,
                                  n_subj, n_blocks, n_trials, subjects, settings, len(subjects),
                                  N_FOLDS, n_threads, train, heldout, params)
        return train, heldout, params
    if data.columns is not None:
        columns = np.ascontiguousarray(data.columns, float)
        n_columns = columns.shape[3]
        starts = (np.zeros((n_subj, N_FOLDS, n_columns + 1)) if data.column_starts is None
                  else np.ascontiguousarray(data.column_starts, float))
        assert columns.shape[:3] == data.obs.shape and starts.shape == (n_subj, N_FOLDS, n_columns + 1)
        library().em_eval_columns(data.obs, data.paddle, np.ascontiguousarray(cond, np.uint8),
                                  columns, n_columns, starts,
                                  n_subj, n_blocks, n_trials, subjects, settings, len(subjects),
                                  N_FOLDS, n_threads, train, heldout, params)
        return train, heldout, params
    groups = np.zeros(data.obs.shape, np.uint8) if data.groups is None else np.ascontiguousarray(data.groups, np.uint8)
    library().em_eval(data.obs, data.paddle, np.ascontiguousarray(cond, np.uint8),
                      groups, len(data.group_names),
                      n_subj, n_blocks, n_trials, subjects, settings, len(subjects),
                      N_FOLDS, n_threads, train, heldout, params)
    return train, heldout, params


# ---------------------------------------------------------------------------
# Running a model
# ---------------------------------------------------------------------------

def run_model(folder, axes, make_point, conditions=None, method="grid", starts=None, response_groups=None,
              parent=None, seeds=None, coarse_seed=None, response_columns=None, column_starts=None, landing=None):
    """Fit a model, print its summary, and write results.json into its folder.

    folder: the model's folder; its name is the model's name.
    axes: the learner parameters searched. Either {name: kind} with the kinds of
        params.py (engine.NOISE_SD, engine.MULT, engine.POWER, engine.choice(values)),
        which are fitted by the continuous search (continuous.py) and need parent
        and seeds; or {name: grid of values}, searched as method says.
    make_point(**values): the learner setting for one value of each parameter.
    parent, seeds, coarse_seed: for the continuous search. parent names the
        simpler model this one contains (its results.json must exist); seeds
        turns the parent's fitted values for a participant and fold into a list
        of settings to start from. A model without a parent gives seeds as a
        plain list. See continuous.fit_model.
    conditions(data): each trial's condition code, [subject, block, trial];
        omit when the model uses no evidence multipliers.
    method: "grid" (every combination) or "coordinate" (see search.coordinate_search;
        needs starts).
    response_groups(data): for models whose move probability differs between
        kinds of trial. Returns each trial's group code, [subject, block, trial],
        and the tuple of group names; each group gets its own sigma_resp and
        p_stay_lapse. At most MAX_RESPONSE_GROUPS groups.
    response_columns(data): for models that replace the paper's formula for the
        chance of moving (not together with response_groups). Returns the
        columns, [subject, block, trial, column], and the tuple of their names.
        The log odds of moving the paddle after a trial is then the sum of that
        trial's column values times the columns' weights, with nothing added:
        a constant term is a column of ones. One weight per column is fitted,
        between -WEIGHT_BOUND and WEIGHT_BOUND, along with move_sd_deg, and
        the chance of moving is kept between 0.0001 and 0.9999 (see
        reference.location_log_likelihood_columns). Columns may use anything
        in the data but must not depend on fitted values; data.hit,
        relative_error(data) and moved_last_time(data) are ready-made
        ingredients. At most MAX_COLUMNS columns.
    column_starts: where each fold's weights start. None: all at 0. A dict
        {column name: start}, with "move_sd_deg" optional: the same for
        everybody. A function: it is given the parent's fitted response
        parameters for a participant and fold ({name: value}, as in the
        parent's results.json) and returns such a dict. The starts matter in
        two ways. A weight whose column is zero on all of a fold's training
        responses stays exactly at its start (results.json lists these as
        held_weights). And if a starting move_sd_deg is given, a fold's fit
        never has a lower training likelihood than its start has, so a model
        started from its parent's fitted weights never fits worse than it.
    landing(data): for models that also fit where a move is aimed and how it
        scatters (needs response_columns). Returns a Landing: the aim terms
        and the scatter family. The fitted response parameters are then the
        column weights, one weight per aim term, and the scatter's numbers
        (SCATTERS) in place of the single move_sd_deg; see
        reference.location_log_likelihood_landing. column_starts may then
        also name aim weights and scatter numbers. Each fold is fitted from
        several starts (see landing_starts), and what column_starts gives is
        its floor when it includes a move_sd_deg: with the parent's weights
        and move_sd_deg and nothing else, that is the parent itself (no pull,
        one width), so the model never fits a fold's training blocks worse
        than a column-model parent does at the same learner setting.

    Command line: --subjects N for a quick partial run that only prints;
    --threads N to change the number of cores.
    Returns (data, fit).
    """
    import argparse  # here, so that importing the engine stays quick

    parser = argparse.ArgumentParser()
    parser.add_argument("--subjects", type=int, help="use only the first N participants")
    parser.add_argument("--threads", type=int, default=N_THREADS, help="0 = all cores")
    args = parser.parse_args()

    from . import search  # here, not at the top: search.py imports this module

    folder = Path(folder)
    data = load_data(args.subjects)
    cond = conditions(data) if conditions else np.zeros(data.obs.shape, np.uint8)
    if response_groups:
        data.groups, data.group_names = response_groups(data)
        assert 1 <= len(data.group_names) <= MAX_RESPONSE_GROUPS
    if response_columns:
        assert not response_groups, "a model has response groups or response columns, not both"
        columns, names = response_columns(data)
        data.columns, data.column_names = np.ascontiguousarray(columns, float), tuple(names)
        assert data.columns.shape == (*data.obs.shape, len(names)) and np.isfinite(data.columns).all()
        assert 1 <= len(names) <= MAX_COLUMNS and len(set(names)) == len(names) and PARAM_NAMES[2] not in names
        if landing:
            data.landing = landing(data)
            names = (*data.column_names, *data.landing.names)
            assert len(set(names)) == len(names) and not set(names) & set(SCATTERS["two_widths_by_distance"])
            for a in (data.landing.anchors, data.landing.columns):
                assert a is None or (a.shape == (*data.obs.shape, len(data.landing.names)) and np.isfinite(a).all())
            data.landing_starts, data.landing_floors = _landing_starts(folder, data, column_starts, parent)
        else:
            data.column_starts = _column_starts(folder, data, column_starts, parent)
    else:
        assert not landing, "a landing model needs response_columns"
    eval_stats(reset=True)
    start_time = time.time()
    if any(is_kind(axis) for axis in axes.values()):
        from . import continuous
        method = "continuous"
        fit = continuous.fit_model(folder, data, cond, axes, make_point, parent, seeds, coarse_seed, args.threads)
    elif method == "grid":
        fit = search.grid_search(data, cond, axes, make_point, args.threads)
    else:
        fit = search.coordinate_search(data, cond, axes, make_point, starts, args.threads)
    seconds = time.time() - start_time
    core_seconds, busy_seconds, tasks_run = eval_stats()
    n_threads = args.threads if args.threads > 0 else os.cpu_count()

    losses = fit.losses(data)
    summary = {
        "model": folder.name,
        "dataset": DATA_DIR.name,
        "heldout_log_loss_mean": losses.mean(),
        "heldout_log_loss_sem": losses.std(ddof=1) / np.sqrt(losses.size) if losses.size > 1 else None,
        "n_subjects": len(data.ids),
        "n_responses": data.n_responses * len(data.ids),
        "fitted_parameters": len(axes) + len(data.param_names),
        "search": method,
        "settings_evaluated": fit.n_evaluated,
        "seconds": seconds,
        # Where the time went: tasks actually run (settings that give the identical
        # learner are run once), seconds inside the compiled core, the mean compute
        # per task, and the share of the search during which the threads were working.
        "tasks_run": tasks_run,
        "core_seconds": core_seconds,
        "ms_per_task": 1e3 * busy_seconds / max(tasks_run, 1),
        "threads_busy": busy_seconds / (n_threads * seconds) if seconds > 0 else None,
    }
    summary.update(getattr(fit, "extra", {}))  # the continuous search adds its parent and bound counts
    if data.columns is not None:
        n_columns = len(data.column_names)
        held = np.array([[data.held_weights(s, f) for f in range(N_FOLDS)] for s in range(len(data.ids))])
        # Folds in which a weight was fitted and ended at -WEIGHT_BOUND or +WEIGHT_BOUND.
        # At a bound the chance of moving is as near "never" or "always" as it can get.
        at_bound = (np.abs(fit.params[..., :n_columns]) > WEIGHT_BOUND - 1e-6) & ~held[..., :n_columns]
        summary["folds_with_weight_at_bound"] = dict(zip(data.column_names, at_bound.sum(axis=(0, 1)).tolist()))
        summary["folds_with_a_held_weight"] = int(held.any(axis=2).sum())
    if data.landing is not None:
        summary.update(landing_summary(data, fit.params, held))
    print(json.dumps(summary, indent=1))
    if args.subjects is not None:
        print("partial run: nothing written")
        return data, fit

    n_blocks, n_trials = data.obs.shape[1:]
    test_blocks = lambda f: list(range(f, n_blocks, N_FOLDS))
    subjects = [{
        "subject": data.ids[s],
        "heldout_log_loss": losses[s],
        "n_responses": data.n_responses,
        "folds": [{
            "test_blocks": test_blocks(f),
            **{name: float(fit.values(name)[s, f]) for name in axes},
            "params": dict(zip(data.param_names, fit.params[s, f].tolist())),
            **({"held_weights": [n for n, h in zip(data.param_names, held[s, f]) if h]}
               if data.columns is not None else {}),
            "heldout_log_loss": -fit.heldout_ll[s, f] / (len(test_blocks(f)) * (n_trials - 1)),
            "train_log_likelihood": float(fit.train_ll[s, f]),  # of the fold's training blocks, summed
        } for f in range(N_FOLDS)],
    } for s in range(len(data.ids))]
    # Per parameter: its bounds and lattice step (continuous search), or its grid.
    record = {n: v.record() if is_kind(v) else np.asarray(v, float).tolist() for n, v in axes.items()}
    out = {**summary, "axes": record, "subjects": subjects}
    (folder / "results.json").write_text(json.dumps(out, indent=1))
    return data, fit
