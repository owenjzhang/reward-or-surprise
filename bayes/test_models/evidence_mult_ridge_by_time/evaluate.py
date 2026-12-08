"""evidence_mult_ridge with one miss multiplier per third of the session.

Run: python3 evaluate.py        (under a minute; --threads N)

Does the exponent on a missed beam's likelihood drift toward 1 as the session
goes on? The 15 blocks are split by play order into thirds: blocks 1-5
(early), 6-10 (middle), 11-15 (late). A missed beam in third k has its
likelihood raised to m_k; caught beams are left alone, as in evidence_mult.
One noise SD is shared by the whole session.

Every fold holds out blocks f, f+5, f+10, one from each third, so each
third has four training blocks in every fold.

Selection is by penalised training log likelihood,
    train LL - LAMBDA * sum_k ln(m_k)^2,
the same ridge as evidence_mult_ridge, applied to each third's multiplier
separately. LAMBDA = 2 is the main setting; LAMBDA = 0 is run as well,
because a third with fewer misses is shrunk harder toward 1, and that could
fake a drift toward 1 if misses become rarer later on.

Seeds: the evidence_mult_ridge fit at the same LAMBDA (all three multipliers
equal to its one) first, then constant_noise's fit with all three at 1. So
on its training blocks this model never scores worse than either.

Writes results.json next to this file.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
BAYES = HERE.parents[1]
sys.path.insert(0, str(BAYES))
from core import continuous, engine  # noqa: E402

LAMBDAS = (2.0, 0.0)
PHASES = ("early", "middle", "late")
NAMES = tuple(f"mult_{p}" for p in PHASES)
KINDS = {"noise_sd": engine.NOISE_SD, **{n: engine.MULT for n in NAMES}}
MISS_SLOTS = [4 + 2 * k for k in range(3)]  # condition codes 0, 2, 4 (misses) in a learner setting; see engine.point
BLOCKS_PER_PHASE = 5


def conditions(data):
    """Code = caught (0/1) + 2 * third of the session (0, 1, 2)."""
    phase = (np.arange(data.obs.shape[1]) // BLOCKS_PER_PHASE)[None, :, None]
    return (data.hit + 2 * phase).astype(np.uint8)


def make_point(noise_sd, mult_early, mult_middle, mult_late):
    return engine.constant_noise(noise_sd, mults=(mult_early, 1.0, mult_middle, 1.0, mult_late, 1.0))


def penalised_evaluate(lam):
    plain = engine.evaluate

    def run(data, cond, subjects, settings, n_threads=engine.N_THREADS):
        train, heldout, params = plain(data, cond, subjects, settings, n_threads)
        m = np.asarray(settings, float).reshape(len(subjects), engine.POINT_SIZE)[:, MISS_SLOTS]
        return train - lam * (np.log(m) ** 2).sum(axis=1)[:, None], heldout, params
    return run


def paired(diff):
    diff = np.asarray(diff, float)
    return {"mean": float(diff.mean()), "se": float(diff.std(ddof=1) / np.sqrt(diff.size)),
            "positive": int((diff > 0).sum()), "negative": int((diff < 0).sum())}


def sign_test(n_pos, n_neg):
    """Two-sided exact sign test."""
    from math import comb
    n, k = n_pos + n_neg, min(n_pos, n_neg)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n) if n else 1.0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--threads", type=int, default=engine.N_THREADS)
    args = parser.parse_args()

    data = engine.load_data()
    cond = conditions(data)
    ridge = json.loads((BAYES / "test_models" / "evidence_mult_ridge" / "results.json").read_text())
    assert [s["subject"] for s in ridge["subjects"]] == list(data.ids)
    parent = continuous._parent_values(BAYES / "models" / "constant_noise" / "results.json", data.ids)
    archived = json.loads((BAYES / "models" / "evidence_mult" / "results.json").read_text())
    loss_um = np.array([s["heldout_log_loss"] for s in archived["subjects"]])
    loss_ridge = np.array([s["heldout_log_loss"] for s in ridge["subjects"]])  # at ridge["main_lambda"] = 2
    assert ridge["main_lambda"] == 2.0

    # Misses per third, per participant (all blocks), for the shrinkage caveat.
    phase = np.arange(data.obs.shape[1]) // BLOCKS_PER_PHASE
    misses = np.stack([(data.hit[:, phase == k, :-1] == 0).sum(axis=(1, 2)) for k in range(3)], axis=1)

    out = {"model": "evidence_mult_ridge_by_time", "phases": {p: list(range(5 * k + 1, 5 * k + 6))
                                                              for k, p in enumerate(PHASES)},
           "misses_per_phase_mean": misses.mean(axis=0).tolist(), "fits": {}}
    for lam in LAMBDAS:
        one_mult = {s["subject"]: s["mult_by_lambda"][str(lam)] for s in ridge["subjects"]}
        # Noise SD of the one-multiplier ridge fit: stored for lambda 2; at lambda 0 it is evidence_mult's.
        one_sd = ({s["subject"]: [f["noise_sd"] for f in s["folds"]] for s in ridge["subjects"]} if lam == 2.0 else
                  {s["subject"]: [f["noise_sd"] for f in s["folds"]] for s in archived["subjects"]})
        seeds = [[[{"noise_sd": one_sd[sid][f], **{n: one_mult[sid][f] for n in NAMES}},
                   {"noise_sd": parent[s][f]["noise_sd"], **{n: 1.0 for n in NAMES}}]
                  for f in range(engine.N_FOLDS)] for s, sid in enumerate(data.ids)]
        continuous.evaluate = penalised_evaluate(lam)
        try:
            fit = continuous.search(data, cond, KINDS, make_point, seeds, args.threads)
        finally:
            continuous.evaluate = engine.evaluate
        loss = fit.losses(data)
        m = np.stack([fit.values(n) for n in NAMES], axis=-1)        # [subject, fold, phase]
        logm = np.log(m).mean(axis=1)                                  # per participant, geometric mean over folds
        dist = np.abs(logm)                                            # distance from 1, in log units
        base = loss_ridge if lam == 2.0 else loss_um
        late_vs_early = dist[:, 2] - dist[:, 0]
        p = paired(late_vs_early)
        per_fold = np.abs(np.log(m[:, :, 2])) - np.abs(np.log(m[:, :, 0]))  # [subject, fold]
        summary = {
            "heldout_log_loss_mean": float(loss.mean()),
            "minus_one_multiplier_model": paired(loss - base),
            "median_mult": {ph: float(np.median(np.exp(logm[:, k]))) for k, ph in enumerate(PHASES)},
            "median_abs_log_mult": {ph: float(np.median(dist[:, k])) for k, ph in enumerate(PHASES)},
            "late_minus_early_abs_log_mult": {**p, "sign_test_p": sign_test(p["positive"], p["negative"])},
            "middle_minus_early_abs_log_mult": paired(dist[:, 1] - dist[:, 0]),
            "late_minus_early_log_mult": paired(logm[:, 2] - logm[:, 0]),
            "participants_consistent_across_folds": {
                "closer_to_1_late_in_all_5_folds": int((per_fold < 0).all(axis=1).sum()),
                "farther_from_1_late_in_all_5_folds": int((per_fold > 0).all(axis=1).sum())},
            "folds_on_bounds": fit.folds_on_bounds(),
        }
        print(f"lambda {lam:g}: " + json.dumps(summary))
        out["fits"][str(lam)] = {
            "summary": summary,
            "subjects": [{
                "subject": data.ids[s],
                "misses_per_phase": misses[s].tolist(),
                "heldout_log_loss": float(loss[s]),
                "one_multiplier_heldout_log_loss": float(base[s]),
                "typical_mult": dict(zip(PHASES, np.exp(logm[s]).tolist())),
                "folds": [{"noise_sd": float(fit.values("noise_sd")[s, f]),
                           **{n: float(m[s, f, k]) for k, n in enumerate(NAMES)},
                           "params": dict(zip(data.param_names, fit.params[s, f].tolist())),
                           "penalised_train": float(fit.train_ll[s, f])} for f in range(engine.N_FOLDS)],
            } for s in range(len(data.ids))],
        }
    (HERE / "results.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
