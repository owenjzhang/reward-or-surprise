"""evidence_mult with a ridge penalty pulling the miss multiplier toward 1.

Run: python3 evaluate.py        (about 30 seconds; --threads N)

The same model, data, folds, seeds and continuous search as
models/evidence_mult. The only change is the score that picks each
participant-fold's learner setting: instead of the training log likelihood,

    training log likelihood - LAMBDA * ln(miss_evidence_mult) ** 2

so the log of the multiplier is shrunk toward 0 (a multiplier of 1, the
constant-noise model). The penalty is a Gaussian prior on ln(multiplier) with
SD tau, LAMBDA = 1 / (2 tau^2), applied once per fold's training blocks
(about 1,190 responses). noise_sd and the three response parameters are not
penalised. Held-out blocks are scored with the plain likelihood, as before.

The main setting is tau = 0.5 (LAMBDA = 2): a multiplier of 2 or 1/2 costs
0.96 nats of training likelihood, one of 4 or 1/4 costs 3.8. Other strengths
are run alongside as a sensitivity check; LAMBDA = 0 must reproduce the
archived evidence_mult exactly.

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

LAMBDAS = (0.0, 0.5, 2.0, 8.0, 32.0)
MAIN = 2.0
MISS = 4  # position of condition 0's multiplier (the paddle missed) in a learner setting; see engine.point
KINDS = {"noise_sd": engine.NOISE_SD, "miss_evidence_mult": engine.MULT}


def make_point(noise_sd, miss_evidence_mult):
    return engine.constant_noise(noise_sd, mults=(miss_evidence_mult, 1.0))


def penalised_evaluate(lam):
    """engine.evaluate with the penalty taken off every fold's training log likelihood."""
    plain = engine.evaluate

    def run(data, cond, subjects, settings, n_threads=engine.N_THREADS):
        train, heldout, params = plain(data, cond, subjects, settings, n_threads)
        mult = np.asarray(settings, float).reshape(len(subjects), engine.POINT_SIZE)[:, MISS]
        return train - lam * np.log(mult)[:, None] ** 2, heldout, params
    return run


def fit(data, cond, seeds, lam, threads):
    continuous.evaluate = penalised_evaluate(lam)
    try:
        result = continuous.search(data, cond, KINDS, make_point, seeds, threads)
    finally:
        continuous.evaluate = engine.evaluate
    mult = result.values("miss_evidence_mult")
    result.plain_train = result.train_ll + lam * np.log(mult) ** 2
    return result


def paired(diff):
    return {"mean": float(diff.mean()), "se": float(diff.std(ddof=1) / np.sqrt(diff.size)),
            "better": int((diff < 0).sum()), "worse": int((diff > 0).sum())}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--threads", type=int, default=engine.N_THREADS)
    args = parser.parse_args()

    data = engine.load_data()
    cond = data.hit  # 0 = missed, 1 = caught, as in evidence_mult
    parent = continuous._parent_values(BAYES / "models" / "constant_noise" / "results.json", data.ids)
    seeds = [[[{"noise_sd": parent[s][f]["noise_sd"], "miss_evidence_mult": 1.0}] for f in range(engine.N_FOLDS)]
             for s in range(len(data.ids))]
    archived = json.loads((BAYES / "models" / "evidence_mult" / "results.json").read_text())
    constant = json.loads((BAYES / "models" / "constant_noise" / "results.json").read_text())
    assert [s["subject"] for s in archived["subjects"]] == list(data.ids)
    old_loss = np.array([s["heldout_log_loss"] for s in archived["subjects"]])
    old_mult = np.array([[f["miss_evidence_mult"] for f in s["folds"]] for s in archived["subjects"]])
    cn_loss = np.array([s["heldout_log_loss"] for s in constant["subjects"]])

    runs = {}
    for lam in LAMBDAS:
        r = fit(data, cond, seeds, lam, args.threads)
        loss = r.losses(data)
        mult = r.values("miss_evidence_mult")
        geo = np.exp(np.log(mult).mean(axis=1))
        runs[lam] = (r, loss, mult)
        print(f"lambda {lam:5g}: held-out {loss.mean():.5f}  vs evidence_mult {loss.mean() - old_loss.mean():+.5f}"
              f"  vs constant_noise {loss.mean() - cn_loss.mean():+.5f}  median mult {np.median(geo):.2f}"
              f"  range {geo.min():.2f}-{geo.max():.2f}")

    r0, loss0, mult0 = runs[0.0]
    checks = {
        "lambda0_max_subject_loss_difference_from_archived": float(np.abs(loss0 - old_loss).max()),
        "lambda0_max_log_mult_difference_from_archived": float(np.abs(np.log(mult0 / old_mult)).max()),
    }
    print(json.dumps(checks))

    summary = {}
    for lam, (r, loss, mult) in runs.items():
        geo = np.exp(np.log(mult).mean(axis=1))
        summary[str(lam)] = {
            "tau": float(1 / np.sqrt(2 * lam)) if lam else None,
            "heldout_log_loss_mean": float(loss.mean()),
            "heldout_log_loss_sem": float(loss.std(ddof=1) / np.sqrt(loss.size)),
            "minus_evidence_mult": paired(loss - old_loss),
            "minus_constant_noise": paired(loss - cn_loss),
            "median_participant_mult": float(np.median(geo)),
            "participants_above_1": int((geo > 1).sum()),
            "participants_below_1": int((geo < 1).sum()),
            "folds_mult_on_bounds": r.folds_on_bounds()["miss_evidence_mult"],
        }

    r, loss, mult = runs[MAIN]
    nsd = r.values("noise_sd")
    out = {
        "model": "evidence_mult_ridge",
        "penalty": "LAMBDA * ln(miss_evidence_mult)^2 subtracted from each fold's training log likelihood",
        "main_lambda": MAIN,
        "lambdas": list(LAMBDAS),
        "checks": checks,
        "summary": summary,
        "subjects": [{
            "subject": data.ids[s],
            "heldout_log_loss": float(loss[s]),
            "evidence_mult_heldout_log_loss": float(old_loss[s]),
            "constant_noise_heldout_log_loss": float(cn_loss[s]),
            "evidence_mult_folds": old_mult[s].tolist(),
            "folds": [{
                "noise_sd": float(nsd[s, f]),
                "miss_evidence_mult": float(mult[s, f]),
                "params": dict(zip(data.param_names, r.params[s, f].tolist())),
                "heldout_log_loss": float(-r.heldout_ll[s, f] / (3 * (data.obs.shape[2] - 1))),
                "train_log_likelihood": float(r.plain_train[s, f]),
                "penalised_train": float(r.train_ll[s, f]),
            } for f in range(engine.N_FOLDS)],
            "mult_by_lambda": {str(lam): runs[lam][2][s].tolist() for lam in LAMBDAS},
        } for s in range(len(data.ids))],
    }
    (HERE / "results.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
