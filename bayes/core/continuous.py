"""Continuous search over learner parameters.

Instead of choosing each participant-fold's learner setting from a grid, climb
to the best setting on a fine lattice (about 1% steps in each parameter's
logarithm; see params.py). The rule for what counts as best is the same as in
search.py: the training log likelihood of that fold, never the held-out blocks.

How it works, for each participant and fold:

- Seeds. The search starts from a few settings supplied by the model, normally
  the fitted values of the simpler model it contains (its parent). Every seed
  is scored exactly as given and stays a candidate, so on its training blocks a
  model can never fit worse than its parent.
- Climbing. From the lattice point nearest each seed, poll one axis at a time
  at step h (h lattice steps up and down; a choice parameter always moves by
  one value), move to the best polled point if it is better, and keep stepping
  the same way while that keeps improving. When no polled point is better,
  halve h. Start at h = 16 and stop after h = 1.
- Sharing between folds. Every evaluation scores all five folds of a
  participant, so when the climbers have stopped, a fold for which some other
  fold's climber came across a better point starts a short climb (h = 4) from
  there. Repeated up to three times.
- Final choice: the best-scoring point seen for that fold by anyone, seeds
  included.
- Parameters that make no difference. "Better" always means better by more than
  search.TOLERANCE, so the search never moves a parameter that cannot affect a
  fold's training blocks (a multiplier for a kind of trial those blocks do not
  contain, say). At the end, each parameter of the chosen point is tested: if
  moving it changes nothing, it is set to its value in the fold's home seed,
  which is the first seed the model lists (for a model with a parent, the
  parent's own fit) or, when one list of seeds is shared by everybody, the best
  seed. The held-out blocks are scored there.

All climbers of all participants advance together: each round is one call of
engine.evaluate for every point some climber is waiting for.
"""

import itertools
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .engine import N_FOLDS, N_THREADS, evaluate
from .params import Positive, is_kind
from .search import TOLERANCE

START_STEP = 16         # first poll distance, in lattice steps
SHARE_STEP = 4          # poll distance of a climb started from another fold's point
MAX_SHARE_ROUNDS = 3
# A long list of seeds (the baseline gives the authors' 18 noise SDs) is not
# climbed from every seed: only from the home seed and the best few that are
# peaks among the seeds.
MAX_SEEDS_CLIMBED = 12
CLIMBS_FROM_LONG_LIST = 2
COARSE_SEED_FROM = 4    # models with this many continuous parameters also get a quick-search seed


@dataclass
class Fit:
    """The setting chosen for each participant and fold, and how it scored."""
    axes: dict               # name -> kind of parameter (params.py)
    chosen: np.ndarray       # [subject, fold, parameter] fitted values
    train_ll: np.ndarray     # [subject, fold]
    heldout_ll: np.ndarray   # [subject, fold]
    params: np.ndarray       # [subject, fold, number of response parameters]
    n_evaluated: int         # participant-setting pairs scored
    held: np.ndarray = None  # [subject, fold, parameter] True where the parameter made no difference (see module docstring)
    extra: dict = field(default_factory=dict)  # goes into results.json's summary

    def values(self, name):
        """The fitted value of one parameter, [subject, fold]."""
        return self.chosen[:, :, list(self.axes).index(name)]

    def losses(self, data):
        """Held-out log loss per participant."""
        return -self.heldout_ll.sum(axis=1) / data.n_responses

    def folds_on_bounds(self):
        """Per continuous parameter: how many participant-folds ended on its lower and upper bound."""
        return {name: [int(np.isclose(self.values(name), kind.value(0)).sum()),
                       int(np.isclose(self.values(name), kind.value(kind.K)).sum())]
                for name, kind in self.axes.items() if isinstance(kind, Positive)}

    def folds_held_at_seed(self):
        """Per parameter: how many participant-folds it made no difference in, so that it was left at its seed value."""
        return {name: int(self.held[:, :, j].sum()) for j, name in enumerate(self.axes)}


class _Scores:
    """Runs and remembers evaluations. A point is a tuple of parameter values, in the model's order."""

    def __init__(self, data, cond, kinds, make_point, n_threads):
        self.data, self.cond, self.make_point, self.n_threads = data, cond, make_point, n_threads
        self.names, self.kinds = list(kinds), list(kinds.values())
        self.results = [dict() for _ in data.ids]      # per participant: point -> (train, heldout, params), each per fold
        self._by_setting = [dict() for _ in data.ids]  # the same results by learner setting: identical settings run once
        self._setting, self._values = {}, {}

    def values(self, x):
        """The parameter values at a lattice point (a tuple of lattice indices)."""
        found = self._values.get(x)
        if found is None:
            found = self._values[x] = tuple(kind.value(k) for kind, k in zip(self.kinds, x))
        return found

    def ensure(self, requests):
        """Score every (participant, point) not scored yet."""
        todo = sorted({(s, point) for s, point in requests if point not in self.results[s]})
        if not todo:
            return
        for _, point in todo:
            if point not in self._setting:
                self._setting[point] = tuple(self.make_point(**dict(zip(self.names, point))))
        # One participant's tasks together, then the next participant's.
        run = list(dict.fromkeys((s, self._setting[point]) for s, point in todo
                                 if self._setting[point] not in self._by_setting[s]))
        if run:
            train, heldout, params = evaluate(self.data, self.cond, [s for s, _ in run], [p for _, p in run],
                                              self.n_threads)
            for k, (s, setting) in enumerate(run):
                self._by_setting[s][setting] = (train[k], heldout[k], params[k])
        for s, point in todo:
            self.results[s][point] = self._by_setting[s][self._setting[point]]

    def train(self, s, f, point):
        return self.results[s][point][0][f]


def _climb(x, h, sizes, unit, score):
    """One climber, as a generator.

    It yields lists of lattice points whose scores it needs next, is resumed
    once they are known (score(point) then works), and returns the point it
    stops on. sizes: the largest index on each axis. unit: which axes move one
    step at a time whatever h is.
    """
    clip = lambda y: tuple(min(max(v, 0), k) for v, k in zip(y, sizes))
    yield [x]
    fx = score(x)
    while h >= 1:
        while True:
            polled = sorted({clip(x[:j] + (x[j] + sign * (1 if unit[j] else h),) + x[j + 1:])
                             for j in range(len(x)) for sign in (1, -1)} - {x})
            if not polled:
                break
            yield polled
            best_score, best = max((score(p), p) for p in polled)  # ties: the larger point
            if best_score <= fx + TOLERANCE:
                break
            direction = tuple(b - a for a, b in zip(x, best))
            x, fx = best, best_score
            while True:  # keep going the way that worked
                y = clip(tuple(a + d for a, d in zip(x, direction)))
                if y == x:
                    break
                yield [y]
                fy = score(y)
                if fy <= fx + TOLERANCE:
                    break
                x, fx = y, fy
        h //= 2
    return x


def _run_climbers(climbers, scores, visited):
    """Run climbers to the end in shared rounds. climbers: (participant, generator) pairs.

    Returns the lattice point each one stopped on. visited[s] collects every
    lattice point any climber of participant s asked for.
    """
    final = [None] * len(climbers)

    def advance(i):
        """Resume climber i until it needs a point that is not scored yet (returned) or finishes (None)."""
        s, climber = climbers[i]
        while True:
            try:
                need = next(climber)
            except StopIteration as stop:
                final[i] = stop.value
                return None
            visited[s].update(need)
            missing = [x for x in need if scores.values(x) not in scores.results[s]]
            if missing:
                return missing

    waiting = {i: missing for i in range(len(climbers)) if (missing := advance(i))}
    while waiting:
        scores.ensure((climbers[i][0], scores.values(x)) for i, missing in waiting.items() for x in missing)
        waiting = {i: missing for i in waiting if (missing := advance(i))}
    return final


def _peaks(points, score):
    """Points that score at least as well as their neighbours in the list, best first.

    A point's neighbours are, on each axis, the nearest listed points below and
    above it that agree with it on every other axis.
    """
    ranked = sorted(points, key=lambda p: (-score(p), p))
    peaks = []
    for p in ranked:
        beside = []
        for j in range(len(p)):
            line = [q for q in points if q != p and q[:j] == p[:j] and q[j + 1:] == p[j + 1:]]
            below = [q for q in line if q[j] < p[j]]
            above = [q for q in line if q[j] > p[j]]
            beside += ([max(below, key=lambda q: q[j])] if below else []) + ([min(above, key=lambda q: q[j])] if above else [])
        if all(score(q) <= score(p) for q in beside):
            peaks.append(p)
    return peaks + [p for p in ranked if p not in peaks]


def search(data, cond, kinds, make_point, seeds, n_threads=N_THREADS):
    """Fit the learner parameters of every participant and fold.

    kinds: {name: kind} for each learner parameter (params.py).
    make_point(**values): the learner setting for one value of each parameter.
    seeds: where to start. Either one list of {name: value} settings used for
        everybody, or seeds[subject][fold] = such a list.
    """
    names, parts = list(kinds), list(kinds.values())
    sizes, unit = [kind.K for kind in parts], [kind.unit_step for kind in parts]
    n_subj = len(data.ids)
    folds = [(s, f) for s in range(n_subj) for f in range(N_FOLDS)]
    scores = _Scores(data, cond, kinds, make_point, n_threads)
    same_for_all = bool(seeds) and isinstance(seeds[0], dict)
    as_point = lambda seed: tuple(float(seed[name]) for name in names)
    seed_points = {(s, f): list(dict.fromkeys(as_point(seed) for seed in (seeds if same_for_all else seeds[s][f])))
                   for s, f in folds}
    nearest = lambda point: tuple(kind.index(v) for kind, v in zip(parts, point))

    # Score every seed exactly as given.
    scores.ensure((s, point) for (s, f), points in seed_points.items() for point in points)

    def climbers_from(starts, h):
        """starts: (participant, fold, lattice point) triples."""
        return [(s, _climb(x, h, sizes, unit, lambda p, s=s, f=f: scores.train(s, f, scores.values(p))))
                for s, f, x in starts]

    starts, home = [], {}
    for s, f in folds:
        score = lambda point: scores.train(s, f, point)
        listed = seed_points[s, f]
        ranked = sorted(listed, key=lambda p: (-score(p), p))
        # Home: the model's first seed, or with one list for everybody the best seed
        # (the first listed among those that score the same).
        home[s, f] = (next(p for p in listed if score(p) >= score(ranked[0]) - TOLERANCE) if same_for_all
                      else listed[0])
        if len(ranked) > MAX_SEEDS_CLIMBED:
            ranked = [home[s, f]] + _peaks(ranked, score)[:CLIMBS_FROM_LONG_LIST]
        starts += [(s, f, x) for x in dict.fromkeys(nearest(point) for point in ranked)]

    visited = [set() for _ in range(n_subj)]
    reached = {fold: -np.inf for fold in folds}  # best training log likelihood any of the fold's own climbers stopped on

    def run(starts, h):
        final = _run_climbers(climbers_from(starts, h), scores, visited)
        for (s, f, _), x in zip(starts, final):
            reached[s, f] = max(reached[s, f], scores.train(s, f, scores.values(x)))

    run(starts, START_STEP)
    for _ in range(MAX_SHARE_ROUNDS):
        # A fold for which another fold's climber came across a better point climbs on from there.
        jumps = []
        for s, f in folds:
            top = max(visited[s], key=lambda x: (scores.train(s, f, scores.values(x)), x))
            if scores.train(s, f, scores.values(top)) > reached[s, f] + TOLERANCE:
                jumps.append((s, f, top))
        if not jumps:
            break
        run(jumps, SHARE_STEP)

    # Final choice: the best point scored for the fold, seeds included; among points
    # within TOLERANCE of it, the one nearest home, counted in lattice steps.
    away = lambda point, base: sum(abs(kind.position(v) - kind.position(h)) for kind, v, h in zip(parts, point, base))
    picked, top = {}, {}
    for s in range(n_subj):
        points = list(scores.results[s])
        table = np.array([scores.results[s][point][0] for point in points])  # [point, fold]
        for f in range(N_FOLDS):
            top[s, f] = table[:, f].max()
            tied = [points[i] for i in np.flatnonzero(table[:, f] >= top[s, f] - TOLERANCE)]
            picked[s, f] = min(tied, key=lambda point: (away(point, home[s, f]), point))

    # Which parameters make no difference: moving one, either way, leaves the fold's
    # training log likelihood where it was.
    def moved(point, j, sign):
        k = parts[j].index(point[j]) + sign * (1 if unit[j] else START_STEP)
        return point[:j] + (parts[j].value(min(max(k, 0), sizes[j])),) + point[j + 1:]

    probes = {(s, f, j): [q for q in (moved(point, j, 1), moved(point, j, -1)) if q != point]
              for (s, f), point in picked.items() for j in range(len(names))}
    scores.ensure((s, q) for (s, f, j), qs in probes.items() for q in qs)
    held = np.zeros((n_subj, N_FOLDS, len(names)), bool)
    for (s, f, j), qs in probes.items():
        here = scores.train(s, f, picked[s, f])
        held[s, f, j] = bool(qs) and all(abs(scores.train(s, f, q) - here) <= TOLERANCE for q in qs)
    # Such a parameter goes to its value in the home seed (if that really costs nothing).
    at_home = {(s, f): tuple(h if held[s, f, j] else v for j, (v, h) in enumerate(zip(point, home[s, f])))
               for (s, f), point in picked.items()}
    scores.ensure((s, point) for (s, f), point in at_home.items())
    for (s, f), point in at_home.items():
        if scores.train(s, f, point) >= top[s, f] - TOLERANCE:
            picked[s, f] = point
            continue
        # Moving them all home at once costs something: move home one at a time and keep what is free.
        for j in np.flatnonzero(held[s, f]):
            trial = picked[s, f][:j] + (home[s, f][j],) + picked[s, f][j + 1:]
            scores.ensure([(s, trial)])
            if scores.train(s, f, trial) >= top[s, f] - TOLERANCE:
                picked[s, f] = trial
            else:
                held[s, f, j] = False

    chosen = np.empty((n_subj, N_FOLDS, len(names)))
    train, heldout = np.empty((n_subj, N_FOLDS)), np.empty((n_subj, N_FOLDS))
    params = np.empty((n_subj, N_FOLDS, len(data.param_names)))
    for (s, f), point in picked.items():
        result = scores.results[s][point]
        chosen[s, f], train[s, f], heldout[s, f], params[s, f] = point, result[0][f], result[1][f], result[2][f]
    return Fit(kinds, chosen, train, heldout, params, sum(len(r) for r in scores.results), held)


def _parent_values(path, ids):
    """The parent model's fitted learner values, [subject][fold] -> {name: value}."""
    try:
        parent = json.loads(Path(path).read_text())
    except FileNotFoundError:
        raise SystemExit(f"{path} is missing: run the parent model first") from None
    if parent.get("search") != "continuous":
        raise SystemExit(f"{path} was not produced by the continuous search: run the parent model first")
    if [s["subject"] for s in parent["subjects"][:len(ids)]] != list(ids):
        raise SystemExit(f"{path} does not cover these participants: run the parent model first")
    return [[{name: fold[name] for name in parent["axes"]} for fold in s["folds"]] for s in parent["subjects"][:len(ids)]]


def fit_model(folder, data, cond, kinds, make_point, parent=None, seeds=None, coarse_seed=None, n_threads=N_THREADS):
    """What engine.run_model calls for a model whose parameters are kinds (params.py).

    parent: name of the simpler model this one contains (a folder next to this
        model's), or None.
    seeds: with a parent, a function from the parent's fitted values for a
        participant and fold ({name: value}) to a list of settings to start
        from, the parent's own point first (a parameter that turns out to make
        no difference is left at its value there); without one, a plain list
        of settings.
    coarse_seed: also start from the result of the quick search (search.py) on
        the parameters' coarse grids. The default is to do so for models with
        four or more continuous parameters, whose surfaces can have several
        optima that a climb from the parent does not always leave.
    """
    assert all(is_kind(kind) for kind in kinds.values()), "mix of grid axes and parameter kinds"
    n_subj = len(data.ids)
    if parent is None:
        if seeds is None or callable(seeds):
            raise ValueError("a model without a parent needs a list of seeds")
        fold_seeds = list(seeds)
    else:
        fitted = _parent_values(Path(folder).parent / parent / "results.json", data.ids)
        fold_seeds = [[list(seeds(fitted[s][f])) for f in range(N_FOLDS)] for s in range(n_subj)]
    n_quick = 0
    if coarse_seed is None:
        coarse_seed = sum(isinstance(kind, Positive) for kind in kinds.values()) >= COARSE_SEED_FROM
    if coarse_seed:
        from . import search as grids  # here, not at the top: the two modules have the same job
        if isinstance(fold_seeds[0], dict):
            fold_seeds = [[list(fold_seeds) for _ in range(N_FOLDS)] for _ in range(n_subj)]
        coarse = {name: kind.coarse() for name, kind in kinds.items()}
        everyones = list(itertools.chain.from_iterable(itertools.chain.from_iterable(fold_seeds)))
        quick = grids.coordinate_search(data, cond, coarse, make_point, everyones, n_threads)
        for s in range(n_subj):
            for f in range(N_FOLDS):
                fold_seeds[s][f].append({name: float(quick.values(name)[s, f]) for name in kinds})
        n_quick = quick.n_evaluated
    fit = search(data, cond, kinds, make_point, fold_seeds, n_threads)
    fit.n_evaluated += n_quick
    fit.extra = {"parent": parent, "coarse_seed": bool(coarse_seed), "folds_on_bounds": fit.folds_on_bounds(),
                 "folds_held_at_seed": fit.folds_held_at_seed(),
                 "folds_with_a_held_parameter": int(fit.held.any(axis=2).sum())}
    return fit
