// Response model whose chance of moving is built from columns the model supplies.
//
// For each response,
//     log odds = sum over k of weight[k] * column[k]
//     chance of moving = kMoveFloor + (1 - 2 kMoveFloor) / (1 + exp(-log odds)).
// There is no built-in intercept: a model that wants one supplies a column of
// ones. The floor keeps the chance of moving between 0.0001 and 0.9999 whatever
// the weights say (the paper's own formula has the same lower limit on its stay
// probability), so that one response the weights called impossible cannot cost
// more than about 9 nats. The rest is the paper's response model: if the paddle
// moves, the next location is von Mises around the learner's ideal location with
// circular SD move_sd_deg; otherwise it is von Mises around the previous location
// with kappa = 3283. The fitted parameters are the weights and move_sd_deg.
// reference.py:location_log_likelihood_columns is the plain definition.
//
// Fitting. Maximum likelihood with every weight between -kWeightBound and
// +kWeightBound and move_sd_deg between 0.5 and 40, by Newton's method with the
// exact gradient and Hessian. A weight on its bound means the data push the
// chance of moving toward 0 or 1 on the trials where that column is switched on
// (the participant always, or never, moved there); the bound and the floor keep
// the fit finite. Weights that are both far from zero can also be trading off
// against each other (a large positive weight on one column cancelled by a large
// negative one on a column that is nearly always on with it), in which case only
// their sum is pinned down.
//
// Weights the data cannot determine. Each fit is given starting weights. A weight
// whose column is zero on every training response makes no difference to the
// training likelihood, so it is left exactly at its start. Combinations of
// weights that make no difference (columns that are equal, or sum to another, on
// the training responses) are pinned by a penalty of kRidge * |weights - start|^2,
// which is at most about 1e-6 nats and so does not move anything the data do
// determine. The log likelihoods returned never include the penalty.
//
// Header-only, no shared mutable state: every function may be called from many
// threads. Scratch memory is thread_local and allocated on a thread's first call.
#pragma once

#include <cmath>
#include <cstring>
#include <vector>

#include "response.hpp"

#if defined(__APPLE__) && !defined(EM_NO_ACCELERATE)
extern "C" void vvexp(double*, const double*, const int*);
extern "C" void vvlog(double*, const double*, const int*);
extern "C" void vvlog1p(double*, const double*, const int*);
#define EM_COLUMNS_VFORCE 1
#endif

namespace em {

inline constexpr int kMaxColumns = 16;
inline constexpr double kWeightBound = 12.0;
inline constexpr double kMoveFloor = 1e-4;

inline int column_param_count(int n_columns) { return n_columns + 1; }

namespace columns_detail {

using response_detail::bessel;
using response_detail::kappa_bounds;
using response_detail::kLog360;

inline constexpr int kP = kMaxColumns + 1;      // weights, then log kappa
inline constexpr double kRidge = 1e-9;          // see the top of the file
// A climb stops when Newton's method predicts less than this many nats from the
// next step. Close to an ordinary maximum the prediction falls off quadratically,
// so the fit is then within about this of the maximum.
inline constexpr double kStopGain = 1e-9;
// When a step is predicted to gain less than kLastStepGain and is itself shorter
// than kLastStepSize, it is taken and only the value is computed there: the step
// after it would be below kStopGain. (A small gain from a long step is something
// else, a nearly flat stretch, and is climbed in the ordinary way.)
inline constexpr double kLastStepGain = 1e-5;
inline constexpr double kLastStepSize = 2e-3;
inline constexpr int kMaxIter = 60;
// A fold's fit starts from the all-blocks solution, which is nearly always one
// or two Newton steps from the fold's own. There are two rare exceptions, and in
// both the fold is fitted a second time and the better fit is kept.
// (1) The all-blocks solution sits on a nearly flat stretch of the fold's
//     likelihood, from where the climb crawls: the climb is cut at kPolishIter
//     steps and the fold is fitted from its own start.
// (2) The fit may be on a second, lower peak, on which a few stays are explained
//     as moves that happened to land where the paddle already was. The sign of
//     it is training responses that stayed put (log stay density above
//     kStayedPut, about 3 degrees) although the weights give them log odds of
//     moving above kFarOdds. A quick estimate says whether treating them as stays
//     instead could pay: for each weight beyond kFarOdds, give the responses on
//     which its column is switched on and the log odds are above kFarOdds one
//     common chance of staying, and see how much the best such chance would gain
//     over the present ones. If that is more than kSecondPeakGain nats, the fold
//     is fitted again from where it ended with every weight beyond kFarOdds put
//     back at its start, or at zero if its start is itself beyond kFarOdds (a
//     start taken from a simpler model's fit can be on such a peak already).
inline constexpr int kPolishIter = 10;
inline constexpr int kSecondIter = 20;          // steps allowed to a second fit
inline constexpr double kFarOdds = 6.0;
inline constexpr double kSecondPeakGain = 1e-4;
inline constexpr double kStayedPut = -6.0;
inline constexpr double kMaxStepWeight = 5.0;   // longest Newton step in any weight
inline constexpr double kMaxStepLogKappa = 1.5;
// A weight beyond kRunFrom whose step still points outward by at least kRunStep is
// running along a tail of the logistic curve, where Newton's method only creeps:
// the step is first tried with such weights sent straight to their bound.
inline constexpr double kRunFrom = 4.0, kRunStep = 0.5;

inline void vec_exp(double* out, const double* in, int n) {
#ifdef EM_COLUMNS_VFORCE
    vvexp(out, in, &n);
#else
    for (int i = 0; i < n; ++i) out[i] = std::exp(in[i]);
#endif
}
inline void vec_log(double* out, const double* in, int n) {
#ifdef EM_COLUMNS_VFORCE
    vvlog(out, in, &n);
#else
    for (int i = 0; i < n; ++i) out[i] = std::log(in[i]);
#endif
}
inline void vec_log1p(double* out, const double* in, int n) {
#ifdef EM_COLUMNS_VFORCE
    vvlog1p(out, in, &n);
#else
    for (int i = 0; i < n; ++i) out[i] = std::log1p(in[i]);
#endif
}

// Sums over one block's responses: log likelihood, gradient, and the upper
// triangle of the Hessian, in the coordinates (weights..., log kappa).
struct Sums {
    double f;
    double g[kP];
    double h[kP][kP];
};

struct Workspace {
    const double* x = nullptr;     // [n][K] columns, row after row
    const double* log_stay = nullptr;
    int n = 0, K = 0, n_blocks = 0, m = 0;
    std::vector<double> cm1, z, e1, p, q, a, b, d, e2, l2;
    std::vector<Sums> pieces;      // per block, several sets

    void prepare(const double* x_, const double* log_stay_, const double* cos_err, int n_blocks_, int m_,
                 int K_, int n_sets) {
        x = x_;
        log_stay = log_stay_;
        n_blocks = n_blocks_;
        m = m_;
        K = K_;
        n = n_blocks * m;
        for (std::vector<double>* v : {&cm1, &z, &e1, &p, &q, &a, &b, &d, &e2, &l2})
            if ((int)v->size() < n) v->resize(n);
        if ((int)pieces.size() < n_sets * n_blocks) pieces.resize((size_t)n_sets * n_blocks);
        for (int i = 0; i < n; ++i) cm1[i] = cos_err[i] - 1.0;
    }
};


// The log likelihood at (weights, log kappa), summed per block into out[0..n_blocks),
// with the gradient and Hessian too when derivatives is true.
inline void evaluate(Workspace& w, const double* weights, double log_kappa, Sums* out, bool derivatives) {
    const int n = w.n, K = w.K, m = w.m;
    const double kappa = std::exp(log_kappa);
    const response_detail::Bessel bes = bessel(kappa);
    const double c0 = -bes.log_i0e - kLog360;
    const double omr = bes.one_minus_ratio;                 // 1 - I1/I0
    const double ratio = 1.0 - omr;
    const double ratio_slope = 1.0 - ratio / kappa - ratio * ratio;   // d(I1/I0)/d kappa
    const double span = 1.0 - 2.0 * kMoveFloor;
    double* z = w.z.data();
    double* e1 = w.e1.data();
    double* p = w.p.data();
    double* q = w.q.data();
    double* a = w.a.data();
    double* b = w.b.data();
    double* d = w.d.data();
    double* e2 = w.e2.data();
    double* l2 = w.l2.data();
    const double* x = w.x;
    // z = log odds; e1 = exp(-|z|); p = chance of moving, q = 1 - p.
    for (int i = 0; i < n; ++i) {
        const double* xi = x + (size_t)i * K;
        double acc = 0.0;
        for (int k = 0; k < K; ++k) acc += weights[k] * xi[k];
        z[i] = acc;
        d[i] = -std::fabs(acc);
    }
    vec_exp(e1, d, n);
    for (int i = 0; i < n; ++i) {
        const double inv = 1.0 / (1.0 + e1[i]);
        const double big = inv, small = e1[i] * inv;         // the logistic curve and its complement
        p[i] = kMoveFloor + span * (z[i] >= 0 ? big : small);
        q[i] = kMoveFloor + span * (z[i] >= 0 ? small : big);
        e1[i] = span * big * small;                          // from here on: dp/dz
    }
    vec_log(a, p, n);
    vec_log(b, q, n);
    // a = log(p) + log density if moved; b = log(q) + log density if stayed.
    const double* cm1 = w.cm1.data();
    const double* ls = w.log_stay;
    for (int i = 0; i < n; ++i) {
        a[i] += kappa * cm1[i] + c0;
        b[i] += ls[i];
        d[i] = -std::fabs(b[i] - a[i]);
    }
    vec_exp(e2, d, n);
    vec_log1p(l2, e2, n);
    const int P = K + 1;
    for (int blk = 0; blk < w.n_blocks; ++blk) {
        Sums& s = out[blk];
        double f = 0.0;
        const int lo = blk * m, hi = lo + m;
        if (!derivatives) {
            for (int i = lo; i < hi; ++i) f += (a[i] >= b[i] ? a[i] : b[i]) + l2[i];
            s.f = f;
            continue;
        }
        double g[kP] = {0.0};
        double h[kP][kP];
        for (int j = 0; j < P; ++j)
            for (int l = j; l < P; ++l) h[j][l] = 0.0;
        for (int i = lo; i < hi; ++i) {
            const bool moved_more = a[i] >= b[i];
            f += (moved_more ? a[i] : b[i]) + l2[i];
            const double inv2 = 1.0 / (1.0 + e2[i]);
            const double rho = moved_more ? inv2 : e2[i] * inv2;        // chance the response was a move
            const double rr = e2[i] * inv2 * inv2;                       // rho (1 - rho)
            // With D = p M + q S (M, S the two densities): (M - S) / D = rho / p - (1 - rho) / q.
            const double lift = rho / p[i] - (1.0 - rho) / q[i];
            const double dp = e1[i];
            const double gz = dp * lift;
            const double curve = dp * (q[i] - p[i]) / span;              // d2p/dz2 = dp (1 - 2 s)
            const double hz = curve * lift - gz * gz;
            const double t = kappa * (cm1[i] + omr);                     // d(log move density)/d log kappa
            const double hzu = dp * t * rr / (p[i] * q[i]);
            const double* xi = x + (size_t)i * K;
            for (int j = 0; j < K; ++j) {
                const double xj = xi[j];
                if (xj == 0.0) continue;
                g[j] += gz * xj;
                const double hx = hz * xj;
                for (int l = j; l < K; ++l) h[j][l] += hx * xi[l];
                h[j][K] += hzu * xj;
            }
            g[K] += rho * t;
            h[K][K] += rr * t * t + rho * (t - kappa * kappa * ratio_slope);
        }
        s.f = f;
        for (int j = 0; j < P; ++j) {
            s.g[j] = g[j];
            for (int l = j; l < P; ++l) s.h[j][l] = h[j][l];
        }
    }
}

// Sum the pieces of the blocks in use.
inline void gather(const Sums* pieces, const unsigned char* use, int n_blocks, int P, Sums& total, bool derivatives) {
    total.f = 0.0;
    for (int j = 0; j < P; ++j) {
        total.g[j] = 0.0;
        for (int l = j; l < P; ++l) total.h[j][l] = 0.0;
    }
    for (int blk = 0; blk < n_blocks; ++blk) {
        if (!use[blk]) continue;
        total.f += pieces[blk].f;
        if (!derivatives) continue;
        for (int j = 0; j < P; ++j) {
            total.g[j] += pieces[blk].g[j];
            for (int l = j; l < P; ++l) total.h[j][l] += pieces[blk].h[j][l];
        }
    }
}

struct Problem {
    Workspace* w;
    const unsigned char* use;      // [n_blocks] blocks whose responses are fitted
    int P;                         // K + 1
    double lo[kP], hi[kP];
    bool frozen[kP];               // weights left at their start
    double center[kP];             // the penalty pulls weights toward these
};

inline double penalty(const Problem& pr, const double* x) {
    double s = 0.0;
    for (int j = 0; j + 1 < pr.P; ++j) s += (x[j] - pr.center[j]) * (x[j] - pr.center[j]);
    return kRidge * s;
}

// Newton step from the summed gradient and Hessian at x (penalty included here).
// Writes the step, which stays inside the box, and returns the gain the quadratic
// model predicts for it. A variable on a bound with the gradient pushing outward,
// or frozen, does not move. A variable whose step would cross a bound is moved
// exactly onto the bound and the others are solved again given that, so that
// weights which trade off against it follow it instead of overshooting.
inline double newton_step(const Problem& pr, const Sums& s, const double* x, double* step) {
    const int P = pr.P;
    double g[kP];
    bool movable[kP];
    int n_movable = 0;
    for (int j = 0; j < P; ++j) {
        g[j] = s.g[j];
        if (j + 1 < P) g[j] -= 2.0 * kRidge * (x[j] - pr.center[j]);
        step[j] = 0.0;
        movable[j] = !pr.frozen[j] && !(x[j] <= pr.lo[j] && g[j] < 0) && !(x[j] >= pr.hi[j] && g[j] > 0);
        n_movable += movable[j];
    }
    if (n_movable == 0) return 0.0;
    auto hess = [&](int j, int l) {
        double v = j <= l ? s.h[j][l] : s.h[l][j];
        if (j == l && j + 1 < P) v -= 2.0 * kRidge;
        return v;
    };
    double scale = 0.0;
    for (int j = 0; j < P; ++j)
        if (movable[j] && std::fabs(s.h[j][j]) > scale) scale = std::fabs(s.h[j][j]);
    if (!(scale > 0)) scale = 1.0;
    // Solve (-H + mu I) step = g by Cholesky. mu is raised until the matrix is
    // positive definite, the step is no longer than the caps and the model
    // predicts a gain. That shortens the step along flat directions without
    // holding back the others, and with enough of it the step turns toward the gradient.
    double mu = 0.0;
    double L[kP][kP];
    double sol[kP], delta[kP];
    bool pinned[kP];
    int idx[kP];
    for (int attempt = 0; attempt < 80; ++attempt, mu = mu == 0.0 ? 1e-6 * scale : mu * 4.0) {
        for (int j = 0; j < P; ++j) {
            pinned[j] = false;
            delta[j] = 0.0;
        }
        bool ok = true;
        for (int pass = 0; pass <= P && ok; ++pass) {
            int nf = 0;
            for (int j = 0; j < P; ++j)
                if (movable[j] && !pinned[j]) idx[nf++] = j;
            if (nf == 0) break;
            for (int q = 0; q < nf && ok; ++q) {
                for (int r = 0; r <= q; ++r) {
                    double v = -hess(idx[q], idx[r]);
                    if (q == r) v += mu;
                    for (int c = 0; c < r; ++c) v -= L[q][c] * L[r][c];
                    if (q == r) {
                        if (!(v > 1e-13 * scale)) { ok = false; break; }
                        L[q][q] = std::sqrt(v);
                    } else {
                        L[q][r] = v / L[r][r];
                    }
                }
            }
            if (!ok) break;
            double y[kP];
            for (int q = 0; q < nf; ++q) {
                double v = g[idx[q]];
                for (int j = 0; j < P; ++j)
                    if (pinned[j]) v += hess(idx[q], j) * delta[j];
                for (int c = 0; c < q; ++c) v -= L[q][c] * y[c];
                y[q] = v / L[q][q];
            }
            for (int q = nf - 1; q >= 0; --q) {
                double v = y[q];
                for (int c = q + 1; c < nf; ++c) v -= L[c][q] * sol[c];
                sol[q] = v / L[q][q];
            }
            // The variable that reaches a bound first, if any, is put on it.
            int first = -1;
            double first_at = 1.0;
            for (int q = 0; q < nf; ++q) {
                const int j = idx[q];
                const double room = sol[q] > 0 ? pr.hi[j] - x[j] : x[j] - pr.lo[j];
                if (std::fabs(sol[q]) > room) {
                    const double at = room / std::fabs(sol[q]);
                    if (first < 0 || at < first_at) {
                        first = q;
                        first_at = at;
                    }
                }
            }
            if (first < 0) {
                for (int q = 0; q < nf; ++q) delta[idx[q]] = sol[q];
                break;
            }
            const int j = idx[first];
            pinned[j] = true;
            delta[j] = sol[first] > 0 ? pr.hi[j] - x[j] : pr.lo[j] - x[j];
        }
        if (!ok) continue;
        bool too_long = false;
        double gain = 0.0;
        for (int j = 0; j < P; ++j) {
            if (std::fabs(delta[j]) > (j + 1 < P ? kMaxStepWeight : kMaxStepLogKappa)) too_long = true;
            double curve = 0.0;
            for (int l = 0; l < P; ++l) curve += hess(j, l) * delta[l];
            gain += delta[j] * (g[j] + 0.5 * curve);
        }
        if (!too_long && gain >= 0.0) {
            for (int j = 0; j < P; ++j) step[j] = delta[j];
            return gain;
        }
    }
    return 0.0;
}

// Climb from x. `pieces` must hold the evaluation at x with derivatives when
// have_pieces is true (it is made here otherwise); on return it holds the
// evaluation at the final x (the value always; the derivatives unless the last
// step was a small one). Returns the penalized objective over the blocks in use.
// stepped: whether x moved. cut_short: whether max_iter stopped it.
inline double maximize(const Problem& pr, double* x, Sums* pieces, Sums* trial, bool have_pieces,
                       int max_iter = kMaxIter, bool* stepped = nullptr, bool* cut_short = nullptr) {
    Workspace& w = *pr.w;
    const int P = pr.P, K = P - 1;
    Sums total;
    if (!have_pieces) evaluate(w, x, x[K], pieces, true);
    gather(pieces, pr.use, w.n_blocks, P, total, true);
    double f = total.f - penalty(pr, x);
    if (stepped) *stepped = false;
    if (cut_short) *cut_short = false;
    bool no_jump[kP] = {false};
    for (int iter = 0;; ++iter) {
        if (iter == max_iter) {
            if (cut_short) *cut_short = true;
            break;
        }
        double step[kP];
        const double gain = newton_step(pr, total, x, step);
        if (!(gain > kStopGain)) break;
        // Weights running outward along a tail: first try them at their bound. The
        // jump is kept only if the fit improves and those weights still want to go
        // further out there; otherwise it has overshot a maximum, and the plain step
        // is taken instead (and that weight is not jumped again in this climb).
        double cand[kP];
        bool runner[kP];
        bool runners = false;
        for (int j = 0; j < P; ++j) {
            cand[j] = x[j] + step[j];
            runner[j] = j < K && !no_jump[j] && std::fabs(x[j]) >= kRunFrom && x[j] * step[j] > 0 &&
                        std::fabs(step[j]) >= kRunStep;
            if (runner[j]) {
                cand[j] = x[j] > 0 ? pr.hi[j] : pr.lo[j];
                runners = true;
            }
        }
        double longest = 0.0;
        for (int j = 0; j < P; ++j) longest = std::fmax(longest, std::fabs(step[j]));
        const bool last = !runners && gain < kLastStepGain && longest < kLastStepSize;
        bool accepted = false;
        double t = 1.0;
        for (int attempt = 0; attempt < 8 && !accepted; ++attempt) {
            const bool jumping = runners && attempt == 0;
            if (!jumping)
                for (int j = 0; j < P; ++j) cand[j] = x[j] + t * step[j];
            evaluate(w, cand, cand[K], trial, !last);
            Sums trial_total;
            gather(trial, pr.use, w.n_blocks, P, trial_total, !last);
            const double f_cand = trial_total.f - penalty(pr, cand);
            bool good = f_cand > f || (last && f_cand >= f - 1e-12 * std::fabs(f));
            if (jumping) {
                for (int j = 0; j < K; ++j) {
                    if (!runner[j]) continue;
                    const double slope = trial_total.g[j] - 2.0 * kRidge * (cand[j] - pr.center[j]);
                    if (slope * cand[j] < 0) good = false;   // it wants to come back in
                    no_jump[j] = true;
                }
            }
            if (good) {
                for (int j = 0; j < P; ++j) x[j] = cand[j];
                std::memcpy(pieces, trial, sizeof(Sums) * (size_t)w.n_blocks);
                total = trial_total;
                f = f_cand;
                accepted = true;
                if (stepped) *stepped = true;
            } else if (!jumping) {
                t *= 0.5;
            }
        }
        if (!accepted || last) break;
    }
    return f;
}

inline double weight_out(double v) {
    if (v >= kWeightBound) return kWeightBound;
    if (v <= -kWeightBound) return -kWeightBound;
    return v;
}

inline double move_sd_out(double log_kappa) {
    const response_detail::KappaBounds& kb = kappa_bounds();
    const double kappa = std::exp(log_kappa);
    if (kappa <= kb.lo) return response_detail::kMoveSdHi;
    if (kappa >= kb.hi) return response_detail::kMoveSdLo;
    return response_detail::move_sd_from_kappa(kappa);
}

inline double log_kappa_in(double move_sd_deg) {
    const response_detail::KappaBounds& kb = kappa_bounds();
    if (!(move_sd_deg > 0)) return std::log(kb.start);
    double kappa = response_detail::kappa_from_move_sd(move_sd_deg);
    if (kappa < kb.lo) kappa = kb.lo;
    if (kappa > kb.hi) kappa = kb.hi;
    return std::log(kappa);
}

// The estimate described at kPolishIter, case (2), made for each far-out weight
// in turn: over the training responses on which that weight's column is switched
// on and the log odds of moving are above kFarOdds, how many nats the best common
// chance of staying would gain over the chances the weights give now. Returns the
// largest such gain.
inline double second_peak_gain(const Workspace& w, const double* v, const bool* frozen,
                               const unsigned char* use_block) {
    const int K = w.K, m = w.m;
    const double kappa = std::exp(v[K]);
    const double c0 = -bessel(kappa).log_i0e - kLog360;
    const double span = 1.0 - 2.0 * kMoveFloor;
    constexpr int kTries = 12;                  // common chances of staying: 2e-4, 4e-4, ... up to 0.41
    int far[kMaxColumns], n_far = 0;
    for (int k = 0; k < K; ++k)
        if (!frozen[k] && std::fabs(v[k]) > kFarOdds) far[n_far++] = k;
    double gain[kMaxColumns][kTries];           // from the responses that stayed put
    double moved_now[kMaxColumns];              // sum of log(1 - chance of staying now) over the others
    int n_moved[kMaxColumns];
    bool any_stayed[kMaxColumns];
    for (int c = 0; c < n_far; ++c) {
        for (int j = 0; j < kTries; ++j) gain[c][j] = 0.0;
        moved_now[c] = 0.0;
        n_moved[c] = 0;
        any_stayed[c] = false;
    }
    for (int blk = 0; blk < w.n_blocks; ++blk) {
        if (!use_block[blk]) continue;
        for (int i = blk * m; i < (blk + 1) * m; ++i) {
            const double* xi = w.x + (size_t)i * K;
            double z = 0.0;
            for (int k = 0; k < K; ++k) z += v[k] * xi[k];
            if (!(z > kFarOdds)) continue;
            const double q_now = kMoveFloor + span / (1.0 + std::exp(z));
            if (w.log_stay[i] > kStayedPut) {
                // Density if stayed over density if moved.
                const double ratio = std::exp(w.log_stay[i] - (kappa * w.cm1[i] + c0));
                const double now = std::log(q_now * ratio + (1.0 - q_now));
                double terms[kTries];
                double q = 2e-4;
                for (int j = 0; j < kTries; ++j, q *= 2.0) terms[j] = std::log(q * ratio + (1.0 - q)) - now;
                for (int c = 0; c < n_far; ++c) {
                    if (xi[far[c]] == 0.0) continue;
                    any_stayed[c] = true;
                    for (int j = 0; j < kTries; ++j) gain[c][j] += terms[j];
                }
            } else {
                // A clear move: log(1 - q_now), with q_now below 0.003, by its series.
                const double log_now = -q_now * (1.0 + q_now * (0.5 + q_now / 3.0));
                for (int c = 0; c < n_far; ++c) {
                    if (xi[far[c]] == 0.0) continue;
                    moved_now[c] += log_now;
                    ++n_moved[c];
                }
            }
        }
    }
    double best = 0.0;
    for (int c = 0; c < n_far; ++c) {
        if (!any_stayed[c]) continue;
        double q = 2e-4;
        for (int j = 0; j < kTries; ++j, q *= 2.0)
            best = std::fmax(best, gain[c][j] + n_moved[c] * std::log1p(-q) - moved_now[c]);
    }
    return best;
}

}  // namespace columns_detail

// Summed log density of n responses. x: n rows of n_columns values;
// log_stay and cos_err as in response.hpp; params: the weights, then move_sd_deg.
// Writes the n terms to per_response if it is not null.
inline double location_loglik_columns(const double* x, const double* log_stay, const double* cos_err,
                                      int n, int n_columns, const double* params,
                                      double* per_response = nullptr) {
    using namespace response_detail;
    const double kappa = kappa_from_move_sd(params[n_columns]);
    const double log_norm = kLog360 + bessel(kappa).log_i0e;
    const double span = 1.0 - 2.0 * kMoveFloor;
    double total = 0.0;
    for (int i = 0; i < n; ++i) {
        double z = 0.0;
        for (int k = 0; k < n_columns; ++k) z += params[k] * x[(size_t)i * n_columns + k];
        const double e = std::exp(-std::fabs(z));
        const double big = 1.0 / (1.0 + e), small = e / (1.0 + e);
        const double p = kMoveFloor + span * (z >= 0 ? big : small);
        const double q = kMoveFloor + span * (z >= 0 ? small : big);
        const double moved = std::log(p) + kappa * (cos_err[i] - 1.0) - log_norm;
        const double stayed = std::log(q) + log_stay[i];
        const double hi = moved > stayed ? moved : stayed, lo = moved > stayed ? stayed : moved;
        const double ll = hi + std::log1p(std::exp(lo - hi));
        if (per_response) per_response[i] = ll;
        total += ll;
    }
    return total;
}

// One fit of the given responses from one starting point (for tests and checks).
// start: n_columns weights then move_sd_deg (0 or less: the default start).
// Returns the log likelihood; out_params gets n_columns + 1 numbers.
inline double fit_columns(const double* x, const double* log_stay, const double* cos_err, int n, int n_columns,
                          const double* start, double* out_params) {
    using namespace columns_detail;
    thread_local Workspace w;
    w.prepare(x, log_stay, cos_err, 1, n, n_columns, 2);
    const int K = n_columns, P = K + 1;
    const unsigned char use = 1;
    Problem pr;
    pr.w = &w;
    pr.use = &use;
    pr.P = P;
    double v[kP];
    for (int k = 0; k < K; ++k) {
        pr.lo[k] = -kWeightBound;
        pr.hi[k] = kWeightBound;
        pr.center[k] = start[k];
        v[k] = start[k] < -kWeightBound ? -kWeightBound : start[k] > kWeightBound ? kWeightBound : start[k];
        bool any = false;
        for (int i = 0; i < n && !any; ++i) any = x[(size_t)i * K + k] != 0.0;
        pr.frozen[k] = !any;
    }
    pr.lo[K] = std::log(kappa_bounds().lo);
    pr.hi[K] = std::log(kappa_bounds().hi);
    pr.frozen[K] = false;
    v[K] = log_kappa_in(start[K]);
    Sums* pieces = w.pieces.data();
    const double f = maximize(pr, v, pieces, pieces + 1, false);
    for (int k = 0; k < K; ++k) out_params[k] = weight_out(v[k]);
    out_params[K] = move_sd_out(v[K]);
    return f + penalty(pr, v);
}

// Cross-validation over blocks for one participant and one learner setting.
//
// x: n_blocks * m rows of n_columns values, block after block; log_stay and
// cos_err as in response.hpp. Fold f holds out blocks f, f + n_folds, ...
// starts: per fold, n_columns starting weights then a starting move_sd_deg
// (0 or less: none). For each fold: fit the other blocks, then score the
// held-out ones. A fold's fit is never worse on its training blocks than its
// start (when the start gives a move_sd_deg), so a model started from a simpler
// model's fitted weights never fits worse than that model.
// Outputs per fold: train_ll, heldout_ll, and n_columns + 1 parameters.
inline void fit_folds_columns(const double* x, const double* log_stay, const double* cos_err,
                              int n_blocks, int m, int n_folds, int n_columns, const double* starts,
                              double* train_ll, double* heldout_ll, double* params) {
    using namespace columns_detail;
    const int K = n_columns, P = K + 1;
    thread_local Workspace w;
    w.prepare(x, log_stay, cos_err, n_blocks, m, K, 4);
    Sums* kept = w.pieces.data();                       // evaluation at the all-blocks solution
    Sums* cur = kept + n_blocks;
    Sums* trial = cur + n_blocks;
    Sums* spare = trial + n_blocks;

    // Which columns are switched on anywhere in each block, and which blocks are in use.
    thread_local std::vector<unsigned char> flags;
    if ((int)flags.size() < n_blocks * (kMaxColumns + 1)) flags.resize((size_t)n_blocks * (kMaxColumns + 1));
    unsigned char* col_on = flags.data();               // [n_blocks][kMaxColumns]
    unsigned char* use_block = col_on + (size_t)n_blocks * kMaxColumns;
    for (int blk = 0; blk < n_blocks; ++blk)
        for (int k = 0; k < K; ++k) {
            bool any = false;
            for (int i = blk * m; i < (blk + 1) * m && !any; ++i) any = x[(size_t)i * K + k] != 0.0;
            col_on[blk * kMaxColumns + k] = any;
        }

    Problem pr;
    pr.w = &w;
    pr.use = use_block;
    pr.P = P;
    for (int k = 0; k < K; ++k) {
        pr.lo[k] = -kWeightBound;
        pr.hi[k] = kWeightBound;
    }
    pr.lo[K] = std::log(kappa_bounds().lo);
    pr.hi[K] = std::log(kappa_bounds().hi);
    pr.frozen[K] = false;
    auto clip = [&](double v, int j) { return v < pr.lo[j] ? pr.lo[j] : v > pr.hi[j] ? pr.hi[j] : v; };

    // All blocks, from the average of the folds' starts. This only finds a good
    // place for the folds to begin from; nothing of it is reported.
    double all[kP];
    for (int k = 0; k < K; ++k) {
        double sum = 0.0;
        for (int f = 0; f < n_folds; ++f) sum += starts[f * P + k];
        pr.center[k] = sum / n_folds;
        all[k] = clip(pr.center[k], k);
        bool any = false;
        for (int blk = 0; blk < n_blocks && !any; ++blk) any = col_on[blk * kMaxColumns + k];
        pr.frozen[k] = !any;
    }
    all[K] = log_kappa_in(starts[K]);                   // the first fold's starting move_sd_deg
    for (int blk = 0; blk < n_blocks; ++blk) use_block[blk] = 1;
    maximize(pr, all, kept, trial, false);
    // The folds' first Newton step is taken from this evaluation, so it needs its derivatives.
    evaluate(w, all, all[K], kept, true);

    for (int f = 0; f < n_folds; ++f) {
        const double* start = starts + f * P;
        for (int blk = 0; blk < n_blocks; ++blk) use_block[blk] = (blk % n_folds) != f;
        double v[kP];
        bool any_frozen = false;
        for (int k = 0; k < K; ++k) {
            bool any = false;
            for (int blk = 0; blk < n_blocks && !any; ++blk) any = use_block[blk] && col_on[blk * kMaxColumns + k];
            pr.frozen[k] = !any;
            pr.center[k] = start[k];
            v[k] = pr.frozen[k] ? clip(start[k], k) : all[k];
            any_frozen = any_frozen || (pr.frozen[k] && v[k] != all[k]);
        }
        v[K] = all[K];
        // The all-blocks evaluation is still right for this fold's training blocks:
        // a frozen weight's column is zero on all of them.
        std::memcpy(cur, kept, sizeof(Sums) * (size_t)n_blocks);
        bool stepped = false, cut_short = false;
        double best = maximize(pr, v, cur, trial, true, kPolishIter, &stepped, &cut_short);
        // `cur` is an evaluation at v unless the climb did not move and a frozen weight
        // differs from its all-blocks value (which matters only for the held-out blocks).
        bool cur_at_v = stepped || !any_frozen;
        // Second climbs, in the two cases described at kPolishIter. (1) The first
        // climb was cut short: from the fold's own start.
        double s[kP];
        auto climb_again = [&]() {
            const double other = maximize(pr, s, spare, trial, false, kSecondIter);
            if (other > best) {
                best = other;
                for (int j = 0; j < P; ++j) v[j] = s[j];
                std::memcpy(cur, spare, sizeof(Sums) * (size_t)n_blocks);
                cur_at_v = true;
            }
        };
        if (cut_short) {
            for (int k = 0; k < K; ++k) s[k] = clip(start[k], k);
            s[K] = v[K];
            climb_again();
        }
        // (2) The fit may be on a second peak: from where it ended, but with every
        // far-out weight put back at its start, or at zero if the start is far out too.
        bool far = false;
        for (int k = 0; k < K; ++k) far = far || (!pr.frozen[k] && std::fabs(v[k]) > kFarOdds);
        if (far && second_peak_gain(w, v, pr.frozen, use_block) > kSecondPeakGain) {
            for (int k = 0; k < K; ++k) {
                const bool reset = !pr.frozen[k] && std::fabs(v[k]) > kFarOdds;
                s[k] = !reset ? v[k] : std::fabs(start[k]) > kFarOdds ? 0.0 : start[k];
            }
            s[K] = v[K];
            climb_again();
        }
        // In any case the fit must not end below the fold's start.
        if (start[K] > 0) {
            for (int k = 0; k < K; ++k) s[k] = clip(start[k], k);
            s[K] = log_kappa_in(start[K]);
            evaluate(w, s, s[K], spare, false);
            Sums at_start;
            gather(spare, use_block, n_blocks, P, at_start, false);
            if (at_start.f - penalty(pr, s) > best + 1e-9) {
                const double other = maximize(pr, s, spare, trial, false);
                if (other > best) {
                    best = other;
                    for (int j = 0; j < P; ++j) v[j] = s[j];
                    std::memcpy(cur, spare, sizeof(Sums) * (size_t)n_blocks);
                    cur_at_v = true;
                }
            }
        }
        if (!cur_at_v) evaluate(w, v, v[K], cur, false);
        double train = 0.0, heldout = 0.0;
        for (int blk = 0; blk < n_blocks; ++blk) (use_block[blk] ? train : heldout) += cur[blk].f;
        train_ll[f] = train;
        heldout_ll[f] = heldout;
        for (int k = 0; k < K; ++k) params[f * P + k] = weight_out(v[k]);
        params[f * P + K] = move_sd_out(v[K]);
    }
}

}  // namespace em
