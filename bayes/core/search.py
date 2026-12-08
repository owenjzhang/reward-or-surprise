"""Search over learner settings: which setting each participant and fold ends up with.

Both searches follow the same rule: for each participant and fold, keep the
setting with the best training log likelihood among those tried, and report
how it scores on the held-out blocks. grid_search tries every combination;
coordinate_search tries far fewer and is the one to use beyond two axes.
"""

import itertools
from dataclasses import dataclass, field

import numpy as np

from .engine import N_FOLDS, N_THREADS, evaluate

# A setting counts as better only if it raises the fold's training log likelihood
# by more than this many nats. A parameter that cannot affect a fold's training
# blocks (say, a multiplier for a kind of trial those blocks do not contain) still
# moves the fitted likelihood in its last digits, by about 2e-12 nats, because each
# fold's fit starts from the all-blocks fit. Without a tolerance the search would
# follow that rounding noise and the held-out blocks, which may well contain such
# trials, would be scored at an arbitrary value. 1e-6 is a million times that
# noise and far below any real effect: one 1% step of a parameter that matters
# changes the likelihood by 1e-4 nats or more, and the objective's own jitter is
# about 0.05.
TOLERANCE = 1e-6


@dataclass
class Fit:
    """The setting chosen for each participant and fold, and how it scored."""
    axes: dict               # name -> grid of values searched
    choice: np.ndarray       # [subject, fold, axis] index into each axis
    train_ll: np.ndarray     # [subject, fold]
    heldout_ll: np.ndarray   # [subject, fold]
    params: np.ndarray       # [subject, fold, number of response parameters]
    n_evaluated: int         # participant-setting pairs scored (identical learner settings are run once)
    surfaces: dict = field(default_factory=dict)  # full grids, when the search made them

    def values(self, name):
        """The chosen value of one axis, [subject, fold]."""
        j = list(self.axes).index(name)
        return np.asarray(self.axes[name])[self.choice[:, :, j]]

    def losses(self, data):
        """Held-out log loss per participant."""
        return -self.heldout_ll.sum(axis=1) / data.n_responses


def grid_search(data, cond, axes, make_point, n_threads=N_THREADS):
    """Try every combination of the axes' values."""
    names, sizes = list(axes), [len(v) for v in axes.values()]
    combos = list(itertools.product(*(range(n) for n in sizes)))
    settings = [tuple(make_point(**{n: axes[n][i] for n, i in zip(names, combo)})) for combo in combos]
    # Combinations that give the identical learner setting are run once and share the result.
    distinct = list(dict.fromkeys(settings))
    position = {setting: k for k, setting in enumerate(distinct)}
    expand = np.array([position[setting] for setting in settings])
    n_subj = len(data.ids)
    # One participant's tasks together, then the next participant's.
    subjects = np.repeat(np.arange(n_subj), len(distinct))
    train, heldout, params = evaluate(data, cond, subjects, np.tile(np.array(distinct, float), (n_subj, 1)),
                                      n_threads)
    n_params = params.shape[-1]
    train = train.reshape(n_subj, len(distinct), N_FOLDS)[:, expand].transpose(0, 2, 1)   # [subject, fold, combo]
    heldout = heldout.reshape(n_subj, len(distinct), N_FOLDS)[:, expand].transpose(0, 2, 1)
    params = params.reshape(n_subj, len(distinct), N_FOLDS, n_params)[:, expand].transpose(0, 2, 1, 3)
    best = train.argmax(axis=2)
    s, f = np.meshgrid(np.arange(n_subj), np.arange(N_FOLDS), indexing="ij")
    surfaces = {"train_ll": train.reshape(n_subj, N_FOLDS, *sizes),
                "heldout_ll": heldout.reshape(n_subj, N_FOLDS, *sizes),
                "params": params.reshape(n_subj, N_FOLDS, *sizes, n_params)}
    return Fit(axes, np.array(combos)[best], train[s, f, best], heldout[s, f, best],
               params[s, f, best], n_subj * len(combos), surfaces)


# ---------------------------------------------------------------------------
# Local search
# ---------------------------------------------------------------------------
#
# A setting is a tuple of grid indices, one per axis. Three kinds of move from a
# setting:
#   lines:      change one axis to any of its values
#   neighbours: change every axis by at most one grid step at once
#   diagonals:  change two axes by the same number of grid steps, in the same or
#               in opposite directions

def _line(idx, sizes, axis):
    return [idx[:axis] + (i,) + idx[axis + 1:] for i in range(sizes[axis]) if i != idx[axis]]


def _diagonals(idx, sizes):
    out = []
    for j, k in itertools.combinations(range(len(sizes)), 2):
        for sign in (1, -1):
            for step in range(-max(sizes), max(sizes) + 1):
                a, b = idx[j] + step, idx[k] + sign * step
                if step and 0 <= a < sizes[j] and 0 <= b < sizes[k]:
                    moved = list(idx)
                    moved[j], moved[k] = a, b
                    out.append(tuple(moved))
    return out


def _neighbours(idx, sizes):
    ranges = [range(max(0, i - 1), min(n, i + 2)) for i, n in zip(idx, sizes)]
    return [p for p in itertools.product(*ranges) if p != idx]


def coordinate_search(data, cond, axes, make_point, starts, n_threads=N_THREADS, max_sweeps=100,
                      n_walkers=2, neighbours=True, diagonals=False, share_folds=True):
    """Climb from good starting settings by local moves, per participant and fold.

    starts: a list of {axis name: value} settings to begin from; values are
    snapped to the nearest grid value. Every start is scored. A good list is
    every setting in which the model reduces to a simpler one already known to
    fit well (for example, all multipliers at 1 for each value of the base
    model's parameter).

    How it works, for each participant and fold:
    - Up to n_walkers climbers begin at the best starts that are peaks, meaning no
      start within one grid step scores higher. One climber per separate hill.
    - A climber repeatedly moves to the best setting it can reach and stops when no
      move improves its fold's training log likelihood. It tries line moves first
      (one axis to any value). When those run out it tries all neighbours (every
      axis by at most one grid step at once), which is what gets it across ridges
      where two axes trade off. diagonals adds long two-axis moves; in every test
      so far they cost more and found nothing the neighbours did not.
    - Every task scores all five folds of a participant at once. With share_folds,
      a fold whose best-scored setting was found by another fold's search sends a
      climber there and continues from it, and the final choice is the best
      setting scored for that fold by anyone.

    Far fewer settings are tried than in a full grid. The result is a setting no
    such move improves, which is usually, but not always, the grid's best: with
    the defaults it was the grid's best in every participant-fold of every model
    we have a full grid for.

    Ties: a move is made only if it improves the training log likelihood by more
    than TOLERANCE, and among the settings within TOLERANCE of a fold's best the
    one nearest the fold's best start is chosen. At the end every axis of the
    chosen setting is also tried at the best start's value and left there if
    that costs nothing. So an axis that makes no difference to a fold's training
    blocks ends where the fold's best start had it.

    max_sweeps caps the rounds of each kind of move; it is not reached in practice.
    """
    names, sizes = list(axes), tuple(len(v) for v in axes.values())
    n_subj = len(data.ids)
    folds = [(s, f) for s in range(n_subj) for f in range(N_FOLDS)]
    cache = [dict() for _ in range(n_subj)]  # per participant: grid indices -> (train, heldout, params)
    # Different grid indices can give the identical learner setting (an axis that
    # does nothing at some values of another axis). Each distinct setting is run
    # once per participant and its result shared by all the indices that give it.
    by_setting = [dict() for _ in range(n_subj)]  # per participant: learner setting -> (train, heldout, params)
    points = {}                                   # grid indices -> learner setting
    # Best training log likelihood scored so far for each participant and fold, and where.
    best = {fold: (-np.inf, None) for fold in folds}

    def ensure(requests):
        todo = sorted({(s, idx) for s, idx in requests if idx not in cache[s]})
        if not todo:
            return
        for _, idx in todo:
            if idx not in points:
                points[idx] = tuple(make_point(**{n: axes[n][i] for n, i in zip(names, idx)}))
        # Still one participant's tasks together, in grid order.
        run = list(dict.fromkeys((s, points[idx]) for s, idx in todo if points[idx] not in by_setting[s]))
        if run:
            train, heldout, params = evaluate(data, cond, [s for s, _ in run], [p for _, p in run], n_threads)
            for k, (s, setting) in enumerate(run):
                by_setting[s][setting] = (train[k], heldout[k], params[k])
        for s, idx in todo:
            result = cache[s][idx] = by_setting[s][points[idx]]
            for f in range(N_FOLDS):
                if result[0][f] > best[s, f][0]:
                    best[s, f] = (result[0][f], idx)

    score = lambda s, f, idx: cache[s][idx][0][f]

    snap = lambda start: tuple(int(np.abs(np.asarray(axes[n], float) - start[n]).argmin()) for n in names)
    seeds = sorted({snap(start) for start in starts})
    ensure((s, idx) for s in range(n_subj) for idx in seeds)
    # For each start, the other starts within one grid step of it on every axis.
    seed_set = set(seeds)
    beside = {idx: [other for other in _neighbours(idx, sizes) if other in seed_set] for idx in seeds}
    walkers, origin = {}, {}
    for s, f in folds:
        value = {idx: score(s, f, idx) for idx in seeds}
        ranked = sorted(seeds, key=lambda idx: -value[idx])
        peaks = []
        for idx in ranked:  # best first; stop once there are enough
            if all(value[other] <= value[idx] for other in beside[idx]):
                peaks.append(idx)
                if len(peaks) == n_walkers:
                    break
        walkers[s, f] = (peaks or ranked)[:n_walkers]
        # The fold's best start; among starts that score the same, the first in grid order.
        origin[s, f] = next(idx for idx in seeds if value[idx] >= value[ranked[0]] - TOLERANCE)

    def step(moves):
        """Let every climber try the given moves; True if any of them moved."""
        plans = {(s, f, w): moves(idx) for (s, f), group in walkers.items() for w, idx in enumerate(group)}
        ensure((s, idx) for (s, f, w), candidates in plans.items() for idx in candidates)
        moved = False
        for (s, f, w), candidates in plans.items():
            here = walkers[s, f][w]
            top = max(candidates, key=lambda idx: score(s, f, idx), default=here)
            if score(s, f, top) > score(s, f, here) + TOLERANCE:
                walkers[s, f][w] = top
                moved = True
        return moved

    def climb_lines():
        for _ in range(max_sweeps):
            moved = False
            for axis in range(len(sizes)):
                moved |= step(lambda idx: _line(idx, sizes, axis))
            if not moved:
                break

    for _ in range(max_sweeps):
        climb_lines()
        if neighbours and step(lambda idx: _neighbours(idx, sizes)):
            continue
        if diagonals and step(lambda idx: _diagonals(idx, sizes)):
            continue
        if share_folds:
            # A fold for which some other search scored a better setting than any of
            # its own climbers has reached sends its weakest climber there.
            jumped = False
            for s, f in folds:
                group = walkers[s, f]
                if best[s, f][0] > max(score(s, f, idx) for idx in group) + TOLERANCE:
                    weakest = min(range(len(group)), key=lambda w: score(s, f, group[w]))
                    group[weakest] = best[s, f][1]
                    jumped = True
            if jumped:
                continue
        break

    def pick(s, f):
        candidates = cache[s] if share_folds else walkers[s, f]
        top = max(score(s, f, idx) for idx in candidates)
        tied = [idx for idx in candidates if score(s, f, idx) >= top - TOLERANCE]
        return top, min(tied, key=lambda idx: (sum(abs(i - j) for i, j in zip(idx, origin[s, f])), idx))

    picked = {fold: pick(*fold) for fold in folds}
    # Put each axis back at the best start's value wherever that costs nothing.
    for _ in range(len(sizes)):
        moved_back = lambda idx, axis, home: idx[:axis] + (home[axis],) + idx[axis + 1:]
        trials = {(s, f): [moved_back(idx, axis, origin[s, f]) for axis in range(len(sizes))
                           if idx[axis] != origin[s, f][axis]]
                  for (s, f), (_, idx) in picked.items()}
        ensure((s, idx) for (s, f), options in trials.items() for idx in options)
        changed = False
        for (s, f), options in trials.items():
            top = picked[s, f][0]
            free = [idx for idx in options if score(s, f, idx) >= top - TOLERANCE]
            if free:
                picked[s, f] = (top, free[0])
                changed = True
        if not changed:
            break
    current = np.array([[picked[s, f][1] for f in range(N_FOLDS)] for s in range(n_subj)])
    take = lambda k: np.array([[cache[s][tuple(current[s, f])][k][f] for f in range(N_FOLDS)]
                               for s in range(n_subj)])
    return Fit(axes, current, take(0), take(1), take(2), sum(len(c) for c in cache))
