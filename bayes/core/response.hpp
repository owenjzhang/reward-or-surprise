// Location-only response model of baseline_paper, and a fast maximum-likelihood fit.
//
// After each beam the paddle moves with probability
//     p_move = (1 - p_stay_lapse) * (Phi(miss / sigma_resp) - 1/2) / (Phi(180 / sigma_resp) - 1/2).
// If it moves, the next location is von Mises around the learner's ideal location with circular
// SD move_sd_deg; otherwise it is von Mises around the previous location with kappa = 3283.
// Densities are per degree. This is baseline_paper/model.py:location_log_likelihood.
//
// Header-only, no shared mutable state: every function may be called from many threads.
#pragma once

#include <cmath>
#include <cstdlib>
#include <limits>
#include <vector>
#ifdef EM_RESPONSE_TRACE  // test builds only
#include <cstdio>
#endif

namespace em {

struct ResponseParams {
    double sigma_resp, p_stay_lapse, move_sd_deg;
};
struct FitResult {
    ResponseParams params;
    double loglik;
};

namespace response_detail {

inline constexpr double kPi = 3.14159265358979323846;
inline constexpr double kInvSqrt2 = 0.70710678118654752440;
inline constexpr double kInvSqrt2Pi = 0.39894228040143267794;
inline constexpr double kKappaNoMove = 3283.0;
inline constexpr double kLog360 = 5.886104031450156;  // log(2 pi) - log(pi / 180)

// Bounds of the fit (baseline_paper/evaluate.py) and its first starting point.
inline constexpr double kSigmaLo = 1.0, kSigmaHi = 60.0, kSigmaStart = 8.0;
inline constexpr double kLapseLo = 1e-4, kLapseHi = 0.59, kLapseStart = 0.05;
inline constexpr double kMoveSdLo = 0.5, kMoveSdHi = 40.0, kMoveSdStart = 8.0;
// The fit is restarted from sigma_resp's lower bound when the first optimum has sigma_resp below this.
inline constexpr double kSecondStartBelow = 20.0;

inline double circ_diff(double a, double b) {
    double d = std::fmod(a - b + 180.0, 360.0);
    if (d < 0) d += 360.0;
    return d - 180.0;
}

// Modified Bessel functions of the first kind, in the two forms the model needs:
// log(exp(-x) I0(x)) and 1 - I1(x) / I0(x). The second is computed without cancellation.
struct Bessel {
    double log_i0e, one_minus_ratio;
};

inline Bessel bessel(double x) {
    if (x < 30.0) {  // power series, all terms positive
        const double q = 0.25 * x * x;
        double t0 = 1.0, s0 = 1.0;  // I0          = sum q^k / (k!)^2
        double t1 = 1.0, s1 = 1.0;  // I1 / (x/2)  = sum q^k / (k! (k+1)!)
        for (int k = 1; k < 400; ++k) {
            t0 *= q / (double(k) * k);
            t1 *= q / (double(k) * (k + 1));
            s0 += t0;
            s1 += t1;
            if (t0 < 1e-18 * s0) break;
        }
        const double i1 = 0.5 * x * s1;
        return {std::log(s0) - x, (s0 - i1) / s0};
    }
    // Asymptotic series: I_nu(x) exp(-x) sqrt(2 pi x) = sum_k prod_{j<=k} ((2j-1)^2 - 4 nu^2) / (k! (8x)^k).
    double t0 = 1.0, t1 = 1.0, s0 = 1.0, diff = 0.0;
    for (int k = 1; k < 60; ++k) {
        const double odd2 = double(2 * k - 1) * (2 * k - 1), den = 8.0 * k * x;
        t0 *= odd2 / den;
        t1 *= (odd2 - 4.0) / den;
        s0 += t0;
        diff += t0 - t1;  // every term is positive
        if (t0 < 1e-18) break;
    }
    return {std::log(s0) - 0.5 * std::log(2.0 * kPi * x), diff / s0};
}

// Phi(z) - 1/2 for z >= 0 (the standard normal CDF minus one half), about 3 times faster than
// std::erf and accurate to about 1e-16: a degree-11 Taylor polynomial on each interval of width
// 1/8. The first interval is expanded about 0, so the result keeps full relative accuracy as z -> 0.
struct NormalTable {
    static constexpr int kIntervals = 68, kTerms = 12;  // covers z < 8.5; beyond that the value is 1/2
    double center[kIntervals];
    double coef[kIntervals][kTerms];
    NormalTable() {
        for (int j = 0; j < kIntervals; ++j) {
            const double c = j == 0 ? 0.0 : (j + 0.5) / 8.0;
            center[j] = c;
            const double phi = std::exp(-0.5 * c * c) * kInvSqrt2Pi;
            coef[j][0] = j == 0 ? 0.0 : 0.5 * std::erf(c * kInvSqrt2);
            // k-th derivative of Phi at c is (-1)^(k-1) He_{k-1}(c) phi(c).
            double he_prev = 0.0, he = 1.0, factorial = 1.0, sign = 1.0;
            for (int k = 1; k < kTerms; ++k) {
                factorial *= k;
                coef[j][k] = sign * he * phi / factorial;
                const double he_next = c * he - (k - 1) * he_prev;
                he_prev = he;
                he = he_next;
                sign = -sign;
            }
            if (j == 0)
                for (int k = 0; k < kTerms; k += 2) coef[j][k] = 0.0;  // odd function: exact zeros
        }
    }
    double operator()(double z) const {
        if (!(z < 8.5)) return 0.5;
        const int j = static_cast<int>(z * 8.0);
        const double d = z - center[j];
        const double* a = coef[j];
        double v = a[kTerms - 1];
        for (int k = kTerms - 2; k >= 0; --k) v = v * d + a[k];
        return v;
    }
};
inline const NormalTable& normal_table() {
    static const NormalTable t;  // thread-safe one-time initialization
    return t;
}

// Circular SD in degrees of a von Mises with concentration kappa, and the inverse map.
inline double move_sd_from_kappa(double kappa) {
    return std::sqrt(-2.0 * std::log1p(-bessel(kappa).one_minus_ratio)) * (180.0 / kPi);
}

inline double kappa_from_move_sd(double sd_deg) {
    const double sd_rad = sd_deg * (kPi / 180.0);
    const double target = -std::expm1(-0.5 * sd_rad * sd_rad);  // 1 - I1/I0
    // 1 - I1/I0 decreases in kappa; bracket the root, then bisect on log(kappa) with Newton polish.
    double lo = 1e-6, hi = std::fmax(1.0, 2.0 / (sd_rad * sd_rad));
    while (bessel(hi).one_minus_ratio > target) hi *= 2.0;
    double kappa = hi;
    for (int it = 0; it < 200; ++it) {
        const double r = 1.0 - bessel(kappa).one_minus_ratio;
        const double f = (1.0 - r) - target;                    // decreasing in kappa
        if (f > 0) lo = kappa; else hi = kappa;
        const double slope = -(1.0 - r / kappa - r * r);        // d(1 - r) / d kappa
        double next = kappa - f / slope;
        if (!(next > lo && next < hi)) next = std::sqrt(lo * hi);
        if (std::fabs(next - kappa) <= 4e-16 * kappa) { kappa = next; break; }
        kappa = next;
    }
    return kappa;
}

struct KappaBounds {
    double lo, hi, start;
    KappaBounds()
        : lo(kappa_from_move_sd(kMoveSdHi)), hi(kappa_from_move_sd(kMoveSdLo)),
          start(kappa_from_move_sd(kMoveSdStart)) {}
};
inline const KappaBounds& kappa_bounds() {
    static const KappaBounds b;  // thread-safe one-time initialization
    return b;
}

// Value, gradient and Hessian of the log likelihood in the fit's own coordinates
// x = (log sigma_resp, p_stay_lapse, log kappa_move).
struct Eval {
    double f;
    double g[3];
    double h[3][3];
};

#ifdef EM_RESPONSE_PROFILE  // test builds only: counts likelihood evaluations per thread
inline thread_local long n_value_evals = 0, n_derivative_evals = 0;
#endif

// stay[i] = exp(log_stay[i]) and cm1[i] = cos_err[i] - 1, precomputed once per fit.
inline void evaluate(const double* miss, const double* log_stay, const double* stay,
                     const double* cm1, int n, const double x[3], bool derivatives, Eval& out) {
#ifdef EM_RESPONSE_PROFILE
    ++(derivatives ? n_derivative_evals : n_value_evals);
#endif
    const NormalTable& normal = normal_table();
    const double sigma = std::exp(x[0]), lapse = x[1], kappa = std::exp(x[2]);
    const double inv_sigma = 1.0 / sigma, keep = 1.0 - lapse;
    const double z0 = 180.0 * inv_sigma;
    const double Z = 0.5 * std::erf(z0 * kInvSqrt2), inv_Z = 1.0 / Z;
    const double phi0 = std::exp(-0.5 * z0 * z0) * kInvSqrt2Pi;
    const double Z_u = -z0 * phi0, Z_uu = z0 * phi0 * (1.0 - z0 * z0);
    const Bessel bes = bessel(kappa);
    const double log_norm = kLog360 + bes.log_i0e;        // move density = exp(kappa (c - 1) - log_norm)
    const double omr = bes.one_minus_ratio, r = 1.0 - omr;
    const double r_prime = 1.0 - r / kappa - r * r;

    // The log likelihood is sum log D_i. Most logs are taken on a running product instead of
    // one by one; `product` stays within [1e-300, 1].
    double f = 0, product = 1.0;
    double gu = 0, gl = 0, gk = 0, huu = 0, hul = 0, huk = 0, hll = 0, hlk = 0, hkk = 0;
    for (int i = 0; i < n; ++i) {
        const double z = miss[i] * inv_sigma;
        const double N = normal(z);
        if (!(N > 0)) {  // miss == 0: the paddle cannot move, whatever the parameters
            f += log_stay[i];
            continue;
        }
        const double q = N * inv_Z, p = keep * q;
        const double E = std::exp(kappa * cm1[i] - log_norm);
        const double D = stay[i] + p * (E - stay[i]);
        double wa, rho, wa_over_p;  // wa = share of the "moved" component in D
        if (D > 1e-30) {
            product *= D;
            if (product < 1e-270) {
                f += std::log(product);
                product = 1.0;
            }
            wa_over_p = E / D;
            wa = p * wa_over_p;
            rho = (E - stay[i]) / D;
        } else if (D > 1e-280) {
            f += std::log(D);
            wa_over_p = E / D;
            wa = p * wa_over_p;
            rho = (E - stay[i]) / D;
        } else {  // both components underflow: same sum in log space
            const double a = std::log(p) + kappa * cm1[i] - log_norm;
            const double b = std::log1p(-p) + log_stay[i];
            const double top = a > b ? a : b;
            const double L = top + std::log1p(std::exp(-std::fabs(a - b)));
            f += L;
            wa = std::exp(a - L);
            wa_over_p = wa / p;
            rho = wa_over_p - std::exp(b - L) / (1.0 - p);
        }
        if (!derivatives) continue;

        const double zphi = z * std::exp(-0.5 * z * z) * kInvSqrt2Pi;
        const double q_u = (-zphi - q * Z_u) * inv_Z;
        const double q_uu = (zphi * (1.0 - z * z) - 2.0 * q_u * Z_u - q * Z_uu) * inv_Z;
        const double p_u = keep * q_u;
        const double Lu = p_u * rho, Ll = -q * rho;
        const double ck = cm1[i] + omr;  // cos_err - I1/I0
        const double Lk = wa * ck;
        gu += Lu;
        gl += Ll;
        gk += Lk;
        huu += keep * q_uu * rho - Lu * Lu;
        hul += -q_u * rho - Lu * Ll;
        hll += -Ll * Ll;
        huk += p_u * wa_over_p * ck - Lu * Lk;
        hlk += -q * wa_over_p * ck - Ll * Lk;
        hkk += wa * (ck * ck - r_prime) - Lk * Lk;
    }
    out.f = f + std::log(product);
    if (!derivatives) return;
    out.g[0] = gu;
    out.g[1] = gl;
    out.g[2] = kappa * gk;
    out.h[0][0] = huu;
    out.h[0][1] = out.h[1][0] = hul;
    out.h[0][2] = out.h[2][0] = kappa * huk;
    out.h[1][1] = hll;
    out.h[1][2] = out.h[2][1] = kappa * hlk;
    out.h[2][2] = kappa * kappa * hkk + kappa * gk;
}

// Solves (mu I - H) d = g on the free coordinates by Cholesky. False if the matrix is not
// positive definite. d is zero on the fixed coordinates.
inline bool newton_direction(const Eval& e, const bool free_[3], double mu, double d[3]) {
    int idx[3], m = 0;
    for (int i = 0; i < 3; ++i) {
        d[i] = 0;
        if (free_[i]) idx[m++] = i;
    }
    double a[3][3], l[3][3] = {}, y[3];
    for (int i = 0; i < m; ++i)
        for (int j = 0; j < m; ++j) a[i][j] = -e.h[idx[i]][idx[j]] + (i == j ? mu : 0.0);
    for (int i = 0; i < m; ++i) {
        for (int j = 0; j <= i; ++j) {
            double s = a[i][j];
            for (int k = 0; k < j; ++k) s -= l[i][k] * l[j][k];
            if (i == j) {
                if (!(s > 1e-12 * (std::fabs(a[i][i]) + 1e-300))) return false;
                l[i][i] = std::sqrt(s);
            } else {
                l[i][j] = s / l[j][j];
            }
        }
    }
    for (int i = 0; i < m; ++i) {
        double s = e.g[idx[i]];
        for (int k = 0; k < i; ++k) s -= l[i][k] * y[k];
        y[i] = s / l[i][i];
    }
    for (int i = m - 1; i >= 0; --i) {
        double s = y[i];
        for (int k = i + 1; k < m; ++k) s -= l[k][i] * d[idx[k]];
        d[idx[i]] = s / l[i][i];
    }
    return true;
}

// Newton ascent from x within the box [lo, hi]. Leaves the maximizer in x and returns its value.
//
// Each step is a Newton step on the coordinates that are free to move, damped if the Hessian is
// not negative definite, capped in length, and clipped to the box. A coordinate on a bound is
// held there while the gradient, or the step itself, pushes it outward.
inline double maximize(const double* miss, const double* log_stay, const double* stay,
                       const double* cm1, int n, const double lo[3], const double hi[3],
                       double x[3]) {
    static constexpr double kMaxStep[3] = {1.0, 0.2, 1.0};  // per step, in (log sigma, lapse, log kappa)
    Eval e, trial;
    evaluate(miss, log_stay, stay, cm1, n, x, true, e);
    for (int iter = 0; iter < 200; ++iter) {
        if (!std::isfinite(e.f)) break;
        bool inward[3], free_[3];  // inward: on a bound, or inside, with room to follow the gradient
        for (int i = 0; i < 3; ++i) {
            inward[i] = !((x[i] <= lo[i] && e.g[i] <= 0) || (x[i] >= hi[i] && e.g[i] >= 0));
            free_[i] = inward[i];
        }

        // Newton direction on the free coordinates. Drop any coordinate the step would push
        // out of the box and solve again, so that a short enough step never needs clipping.
        double d[3] = {0, 0, 0}, mu = 0.0, predicted = 0.0;
        for (;;) {
            int n_free = 0;
            double scale = 0.0;
            for (int i = 0; i < 3; ++i)
                if (free_[i]) {
                    ++n_free;
                    scale = std::fmax(scale, std::fabs(e.h[i][i]));
                }
            if (n_free == 0) break;
            mu = 0.0;
            while (!newton_direction(e, free_, mu, d)) {
                mu = mu == 0.0 ? 1e-3 * scale + 1e-12 : 10.0 * mu;
                if (!(mu < 1e200)) return e.f;  // derivatives are not finite: give up here
            }
            bool dropped = false;
            for (int i = 0; i < 3; ++i)
                if (free_[i] && ((x[i] <= lo[i] && d[i] < 0) || (x[i] >= hi[i] && d[i] > 0))) {
                    free_[i] = false;
                    dropped = true;
                }
            if (!dropped) break;
        }
        double shrink = 1.0;
        for (int i = 0; i < 3; ++i) {
            if (!free_[i]) d[i] = 0.0;
            shrink = std::fmax(shrink, std::fabs(d[i]) / kMaxStep[i]);
        }
        for (int i = 0; i < 3; ++i) {
            d[i] /= shrink;
            predicted += e.g[i] * d[i];
        }
        if (predicted < 1e-11) {
            // Stationary on the free coordinates. A coordinate that was dropped above may still
            // have room to follow its own gradient; if so, move along those alone.
            predicted = 0.0;
            for (int i = 0; i < 3; ++i) {
                d[i] = 0.0;
                if (inward[i] && !free_[i]) {
                    const double step = e.g[i] / std::fmax(std::fabs(e.h[i][i]), 1e-12);
                    d[i] = std::fmin(kMaxStep[i], std::fmax(-kMaxStep[i], step));
                    predicted += e.g[i] * d[i];
                }
            }
            if (predicted < 1e-11) break;  // converged
            mu = 1.0;                      // not a pure Newton step
        }

        // Backtrack along the clipped path until the value improves enough.
        double t = 1.0, xn[3], gain = 0.0;
        bool accepted = false;
        for (int ls = 0; ls < 50; ++ls, t *= 0.5) {
            gain = 0.0;
            for (int i = 0; i < 3; ++i) {
                xn[i] = std::fmin(hi[i], std::fmax(lo[i], x[i] + t * d[i]));
                gain += e.g[i] * (xn[i] - x[i]);
            }
            if (gain <= 0) continue;  // clipping reversed the direction: shorten the step
            evaluate(miss, log_stay, stay, cm1, n, xn, true, trial);
            if (trial.f >= e.f + 1e-4 * gain) {
                accepted = true;
                break;
            }
        }
        if (!accepted) break;
        for (int i = 0; i < 3; ++i) x[i] = xn[i];
        e = trial;
        // Newton converges quadratically, so after a full undamped step this small the rest is noise.
        if (gain < 1e-7 && mu == 0.0 && t == 1.0 && shrink == 1.0) break;
    }
    return e.f;
}

}  // namespace response_detail

// Log density per degree of the next paddle location around the previous one under the
// "did not move" component.
inline double log_stay_density(double next_deg, double prev_deg) {
    using namespace response_detail;
    static const double log_norm = kLog360 + bessel(kKappaNoMove).log_i0e;
    const double delta = circ_diff(next_deg, prev_deg) * (kPi / 180.0);
    return kKappaNoMove * (std::cos(delta) - 1.0) - log_norm;
}

// Summed log density of n responses. Inputs, each of length n:
//   miss[i]     = |circ_diff(obs[t], paddle[t])|, in [0, 180]
//   log_stay[i] = log_stay_density(paddle[t+1], paddle[t])
//   cos_err[i]  = cos(deg2rad(circ_diff(paddle[t+1], ideal[t])))
// If per_response is not null, the n terms are written there.
inline double location_loglik(const double* miss, const double* log_stay, const double* cos_err,
                              int n, const ResponseParams& p, double* per_response = nullptr) {
    using namespace response_detail;
    const double kappa = kappa_from_move_sd(p.move_sd_deg);
    const double log_norm = kLog360 + bessel(kappa).log_i0e;
    const double inv_sigma = 1.0 / p.sigma_resp;
    const double scale = (1.0 - p.p_stay_lapse) / (0.5 * std::erf(180.0 * inv_sigma * kInvSqrt2));
    double total = 0.0;
    for (int i = 0; i < n; ++i) {
        const double p_move = scale * 0.5 * std::erf(miss[i] * inv_sigma * kInvSqrt2);
        const double stayed = std::log1p(-p_move) + log_stay[i];
        double ll = stayed;
        if (p_move > 0) {
            const double moved = std::log(p_move) + kappa * (cos_err[i] - 1.0) - log_norm;
            const double top = moved > stayed ? moved : stayed;
            ll = top + std::log1p(std::exp(-std::fabs(moved - stayed)));
        }
        if (per_response) per_response[i] = ll;
        total += ll;
    }
    return total;
}

// Maximum-likelihood parameters within the baseline's bounds:
// sigma_resp in [1, 60], p_stay_lapse in [0.0001, 0.59], move_sd_deg in [0.5, 40].
inline FitResult fit_response(const double* miss, const double* log_stay, const double* cos_err,
                              int n) {
    using namespace response_detail;
    const KappaBounds& kb = kappa_bounds();
    const double lo[3] = {std::log(kSigmaLo), kLapseLo, std::log(kb.lo)};
    const double hi[3] = {std::log(kSigmaHi), kLapseHi, std::log(kb.hi)};

    constexpr int kStack = 2048;
    double stack_buf[2 * kStack];
    std::vector<double> heap_buf;
    double* stay = stack_buf;
    if (n > kStack) {
        heap_buf.resize(2 * static_cast<size_t>(n));
        stay = heap_buf.data();
    }
    double* cm1 = stay + (n > kStack ? n : kStack);
    for (int i = 0; i < n; ++i) {
        stay[i] = std::exp(log_stay[i]);
        cm1[i] = cos_err[i] - 1.0;
    }

    // First start: the baseline's.
    double best_x[3] = {std::log(kSigmaStart), kLapseStart, std::log(kb.start)};
    double best_f = maximize(miss, log_stay, stay, cm1, n, lo, hi, best_x);

    // Second start. The likelihood occasionally (about 1.5% of data sets) has a second local
    // maximum, and whenever it does, one of the two has sigma_resp on its lower bound or close to
    // it. The first start comes down from sigma_resp = 8 and finds the upper one; starting again
    // from the lower bound finds the other.
    if (best_x[0] > lo[0] && best_x[0] < std::log(kSecondStartBelow)) {
        double x[3] = {lo[0], best_x[1], best_x[2]};
        const double f = maximize(miss, log_stay, stay, cm1, n, lo, hi, x);
        if (f > best_f || !std::isfinite(best_f)) {
            best_f = f;
            for (int i = 0; i < 3; ++i) best_x[i] = x[i];
        }
    }

    FitResult out;
    out.params.sigma_resp = best_x[0] <= lo[0] ? kSigmaLo : best_x[0] >= hi[0] ? kSigmaHi : std::exp(best_x[0]);
    out.params.p_stay_lapse = best_x[1];
    out.params.move_sd_deg = best_x[2] <= lo[2] ? kMoveSdHi
                             : best_x[2] >= hi[2] ? kMoveSdLo
                             : move_sd_from_kappa(std::exp(best_x[2]));
    out.loglik = best_f;
    return out;
}

// Cross-validation over blocks for one participant and one learner setting.
//
// miss, log_stay, cos_err: n_blocks * m values each, block after block (m scored
// responses per block). Fold f holds out blocks f, f + n_folds, f + 2 n_folds, ...
// For each fold: fit on the other blocks, then score the held-out ones.
// Outputs, one per fold: train_ll (log likelihood of the training blocks at the
// fit), heldout_ll (log likelihood of the held-out blocks at that same fit), and
// params (sigma_resp, p_stay_lapse, move_sd_deg; 3 per fold).
// scratch: room for 3 * n_blocks * m doubles.
inline void fit_folds(const double* miss, const double* log_stay, const double* cos_err,
                      int n_blocks, int m, int n_folds, double* scratch,
                      double* train_ll, double* heldout_ll, double* params) {
    const long total = (long)n_blocks * m;
    double* a_miss = scratch;
    double* a_stay = scratch + total;
    double* a_cos = scratch + 2 * total;
    for (int f = 0; f < n_folds; ++f) {
        // Pack training blocks at the front and held-out blocks at the back.
        long n_train = 0, n_test = 0;
        for (int b = 0; b < n_blocks; ++b) {
            const bool test = (b % n_folds) == f;
            if (test) n_test += m;
            const long dst = test ? total - n_test : n_train;
            for (int t = 0; t < m; ++t) {
                a_miss[dst + t] = miss[(long)b * m + t];
                a_stay[dst + t] = log_stay[(long)b * m + t];
                a_cos[dst + t] = cos_err[(long)b * m + t];
            }
            if (!test) n_train += m;
        }
        const FitResult fit = fit_response(a_miss, a_stay, a_cos, (int)n_train);
        train_ll[f] = fit.loglik;
        heldout_ll[f] = location_loglik(a_miss + n_train, a_stay + n_train, a_cos + n_train,
                                        (int)n_test, fit.params);
        params[3 * f] = fit.params.sigma_resp;
        params[3 * f + 1] = fit.params.p_stay_lapse;
        params[3 * f + 2] = fit.params.move_sd_deg;
    }
}

// ---------------------------------------------------------------------------
// Grouped response model
// ---------------------------------------------------------------------------
// Each response belongs to a group chosen by the model (for example 0 = the
// response follows a missed beam, 1 = it follows a caught one). The move
// probability uses the group's own sigma_resp and p_stay_lapse; move_sd_deg is
// shared by all groups. Parameters are laid out as n_groups pairs
// (sigma_resp, p_stay_lapse) followed by move_sd_deg: 2 * n_groups + 1 numbers.
// With one group this is exactly the plain model above.
//
// A group with no responses in the data being fitted has no say in the
// likelihood, so its two parameters cannot be estimated; the fit returns the
// starting values for it (sigma_resp 8, p_stay_lapse 0.05).
inline constexpr int kMaxResponseGroups = 4;

inline int response_param_count(int n_groups) { return 2 * n_groups + 1; }

// Summed log density of n responses; group[i] < n_groups. Writes the n terms to
// per_response if it is not null. Plain formula, one response at a time.
inline double location_loglik_grouped(const double* miss, const double* log_stay, const double* cos_err,
                                      const unsigned char* group, int n, int n_groups,
                                      const double* params, double* per_response = nullptr) {
    using namespace response_detail;
    const double kappa = kappa_from_move_sd(params[2 * n_groups]);
    const double log_norm = kLog360 + bessel(kappa).log_i0e;
    double inv_sigma[kMaxResponseGroups], scale[kMaxResponseGroups];
    for (int g = 0; g < n_groups; ++g) {
        inv_sigma[g] = 1.0 / params[2 * g];
        scale[g] = (1.0 - params[2 * g + 1]) / (0.5 * std::erf(180.0 * inv_sigma[g] * kInvSqrt2));
    }
    double total = 0.0;
    for (int i = 0; i < n; ++i) {
        const int g = n_groups == 1 ? 0 : group[i];
        const double p_move = scale[g] * 0.5 * std::erf(miss[i] * inv_sigma[g] * kInvSqrt2);
        const double stayed = std::log1p(-p_move) + log_stay[i];
        double ll = stayed;
        if (p_move > 0) {
            const double moved = std::log(p_move) + kappa * (cos_err[i] - 1.0) - log_norm;
            const double top = moved > stayed ? moved : stayed;
            ll = top + std::log1p(std::exp(-std::fabs(moved - stayed)));
        }
        if (per_response) per_response[i] = ll;
        total += ll;
    }
    return total;
}

// The engine behind fit_folds_grouped.
//
// What makes it fast:
// 1. The blocks are fitted together once, from the standard starting point. Each
//    fold then starts from that solution: folds share 80% of their data, so two or
//    three Newton steps finish the job. Every evaluation is kept block by block,
//    so the value, gradient and Hessian a fold needs at the shared starting point
//    are sums of pieces already computed, and its first Newton step costs nothing.
// 2. Most responses are plain moves: the paddle went far enough that the "did
//    not move" density is negligible beside the "moved" one. For those the log
//    density is log p_move + log(move density) exactly (to double precision), so
//    their sums need no exp, log or mixture arithmetic per response. Which
//    responses qualify is checked per evaluation with a rigorous bound; the rest
//    go through the same arithmetic as response_detail::evaluate. The normal CDF
//    comes from a table built for throughput (NormalPair).
//
// What makes the one-group fit reliable (and equal to fit_response):
// 3. Second maxima near the bound. In real data the one-group likelihood
//    sometimes has two local maxima in sigma_resp, and when it does they are
//    always the same pair: one with sigma_resp on its lower bound and one just
//    above it (between 1.08 and 1.93 in 14,220 fits of real data; never anywhere
//    else). So after a fold's fit converges, a sigma_resp that ended on the lower
//    bound is tried again from kFromAbove, and one that ended below kNearBound is
//    tried again from the lower bound; the better result is kept. On 52,149 real
//    fits this gave the same maximum as fit_response's rule (restart from the
//    bound whenever sigma_resp ends below 20) every time, at a fraction of the cost.
//
// What several groups need on top of that:
// 4. Flat directions. A group whose responses all follow large errors does not
//    care about sigma_resp at all below some value (Phi(miss / sigma) is exactly
//    1 in double precision once miss / sigma >= 8.5), and barely cares somewhat
//    above it. With more than one group this is the usual case (after a missed
//    beam the error is at least half the paddle width). Newton's method creeps
//    along such a direction, so a creeping sigma_resp is walked with doubling
//    strides for as long as its group's likelihood keeps rising; a sigma_resp
//    that ends on the exactly flat stretch is reported as the lower bound, so the
//    answer does not depend on the path; and a group whose own part of the
//    Hessian is not negative definite is handled apart from the others
//    (block_direction), so one poorly determined group does not slow the rest.
// 5. Several hills. Given kappa, each group's likelihood depends on its own two
//    parameters only, and it often has more than one local maximum: the stays a
//    group shows can be put down to lapses, with sigma_resp small, or to a larger
//    sigma_resp, with few lapses. A random-start search finds these, but costs
//    far too much. Instead, after every joint ascent, each group gets a coarse
//    map of its likelihood over (sigma_resp, p_stay_lapse), made from histograms
//    and tables in a few microseconds (ScanTable, scan_group); every hill of the
//    map that is not the one the group is on is climbed on the exact likelihood,
//    evaluating that group's responses only; where the map is too level to trust,
//    the exact likelihood is sampled instead (for the smaller groups, which are
//    the ones this happens to); and the near-bound retries of 3 are made too. The
//    best maximum found replaces the group's, and the joint ascent is repeated.
//    Against the best of 40 random starts per fold on real data this reaches the
//    same maximum in 99.97% of folds with two groups (after a miss, after a
//    catch), 99.4% with three and 99.1% with four; the misses that remain are
//    hills narrower than the map's resolution.
namespace grouped_detail {

using namespace response_detail;

inline constexpr int kG = kMaxResponseGroups;
inline constexpr int kDim = 2 * kG + 1;
// A fold's Newton iteration stops, without a final evaluation, when a full step
// promises less than this gain and is short; the value is then taken from the
// quadratic model. The error left is of the order of the square of that last step.
#ifndef EM_RESPONSE_FINISH_GAIN  // test builds may override it
#define EM_RESPONSE_FINISH_GAIN 1e-8
#endif
inline constexpr double kFinishGain = EM_RESPONSE_FINISH_GAIN;
inline constexpr double kFinishStep = 3e-5;  // and only if no coordinate moves by more than this
// Second maxima near the bound (see 3 above): where the retry from above starts, and below
// which an interior sigma_resp is retried from the lower bound. Both in sigma_resp units.
inline constexpr double kFromAbove = 3.5, kNearBound = 3.0;
// Phi(z) - 1/2 is exactly 1/2 in double precision from this z on (as NormalTable has it).
inline constexpr double kSaturation = 8.5;
// Flat directions (see 4 above): a sigma_resp step longer than kCreepStep that promises
// less than kCreepGain is likely creeping, and is replaced by a walk with doubling
// strides, at most kProbes times per group in one ascent.
inline constexpr double kCreepGain = 1e-2, kCreepStep = 1e-3;
inline constexpr int kProbes = 2;
// Several hills (see 5 above): hills of a group's coarse map within this many nats of the
// highest are climbed.
inline constexpr double kMapMargin = 3.0;
// Where a group's coarse map is within this many nats of its highest value, it is too
// level to trust, and the exact likelihood is sampled instead.
inline constexpr double kMapLevel = 1.0;
inline constexpr double kSmallGroup = 0.5;  // as a share of the responses being fitted

// Phi(z) - 1/2 and phi(z) for z >= 0, as response_detail::NormalTable but built for speed:
// intervals of width 1/16 with a degree-8 Taylor polynomial each (truncation below 1e-17),
// evaluated in halves so that consecutive responses overlap in the processor instead of
// waiting on one long chain. phi comes from the polynomial's derivative. Like NormalTable,
// the value is exactly 1/2 from z = 8.5 on, and keeps full relative accuracy as z -> 0
// (below 1/16 it is z times a polynomial in z^2).
struct NormalPair {
    static constexpr int kIntervals = 136, kTerms = 9;
    struct Row {
        double center;
        double a[kTerms];      // Phi - 1/2
        double b[kTerms - 1];  // phi
    };
    Row row[kIntervals];
    NormalPair() {
        for (int j = 0; j < kIntervals; ++j) {
            const double c = j == 0 ? 0.0 : (j + 0.5) / 16.0;
            Row& r = row[j];
            r.center = c;
            const double phi = std::exp(-0.5 * c * c) * kInvSqrt2Pi;
            r.a[0] = j == 0 ? 0.0 : 0.5 * std::erf(c * kInvSqrt2);
            // k-th derivative of Phi at c is (-1)^(k-1) He_{k-1}(c) phi(c).
            double he_prev = 0.0, he = 1.0, factorial = 1.0, sign = 1.0;
            for (int k = 1; k < kTerms; ++k) {
                factorial *= k;
                r.a[k] = sign * he * phi / factorial;
                const double he_next = c * he - (k - 1) * he_prev;
                he_prev = he;
                he = he_next;
                sign = -sign;
            }
            if (j == 0)
                for (int k = 0; k < kTerms; k += 2) r.a[k] = 0.0;  // odd function: exact zeros
            for (int k = 0; k + 1 < kTerms; ++k) r.b[k] = (k + 1) * r.a[k + 1];
        }
    }
    static double poly9(const double* a, double d) {
        const double d2 = d * d, d4 = d2 * d2;
        const double p01 = a[0] + a[1] * d, p23 = a[2] + a[3] * d, p45 = a[4] + a[5] * d, p67 = a[6] + a[7] * d;
        return (p01 + p23 * d2) + (p45 + p67 * d2 + a[8] * d4) * d4;
    }
    static double poly8(const double* b, double d) {
        const double d2 = d * d, d4 = d2 * d2;
        const double p01 = b[0] + b[1] * d, p23 = b[2] + b[3] * d, p45 = b[4] + b[5] * d, p67 = b[6] + b[7] * d;
        return (p01 + p23 * d2) + (p45 + p67 * d2) * d4;
    }
    // For z < 1/16: Phi(z) - 1/2 = z phi(0) (1 - t/6 + t^2/40 - ...) and phi(z) = phi(0) exp(-t/2), t = z^2.
    static double small_value(double z) {
        const double t = z * z;
        return z * kInvSqrt2Pi *
               (1.0 + t * (-1.0 / 6 + t * (1.0 / 40 + t * (-1.0 / 336 + t * (1.0 / 3456 + t * (-1.0 / 42240))))));
    }
    static double small_density(double z) {
        const double t = z * z;
        return kInvSqrt2Pi *
               (1.0 + t * (-1.0 / 2 + t * (1.0 / 8 + t * (-1.0 / 48 + t * (1.0 / 384 + t * (-1.0 / 3840))))));
    }
    double value(double z) const {
        if (!(z < kSaturation)) return 0.5;
        if (z < 0.0625) return small_value(z);
        const Row& r = row[static_cast<int>(z * 16.0)];
        return poly9(r.a, z - r.center);
    }
    void both(double z, double& value_out, double& density_out) const {
        if (!(z < kSaturation)) {
            value_out = 0.5;
            density_out = 0.0;
            return;
        }
        if (z < 0.0625) {
            value_out = small_value(z);
            density_out = small_density(z);
            return;
        }
        const Row& r = row[static_cast<int>(z * 16.0)];
        const double d = z - r.center;
        value_out = poly9(r.a, d);
        density_out = poly8(r.b, d);
    }
};
inline const NormalPair& normal_pair() {
    static const NormalPair t;  // thread-safe one-time initialization
    return t;
}

// A coarse map of one group's likelihood over (sigma_resp, p_stay_lapse), used only to
// find which hills are worth climbing; every number that is reported comes from the
// exact likelihood afterwards.
//
// Given kappa, a response's density is stay + keep q (move - stay), where keep =
// 1 - p_stay_lapse, q = (Phi(miss / sigma) - 1/2) / (Phi(180 / sigma) - 1/2), and stay and
// move are its "did not move" and "moved" densities. Up to a constant its log is
// log(keep q) if it clearly moved, and log(1 - keep q (1 - r)) with r = move / stay
// otherwise. So with the responses sorted into bins by miss (and the second kind also by
// r), the group's log likelihood at any (sigma, lapse) is, up to a constant, a weighted
// sum of numbers that do not depend on the data. Those numbers are tabulated once, for
// kU values of sigma_resp spread evenly in the log from 1 to 60 and kKeep values of
// p_stay_lapse.
struct ScanTable {
    static constexpr int kU = 21, kBins = 40, kKeep = 12, kR = 5;
    static constexpr double kFirstMiss = 0.25;  // miss bins are a factor 2^(1/4) wide, from here up
    static constexpr double kMoved = 1.5;       // r from which a response counts as a clear move
    double u[kU], lapse[kKeep], log_keep[kKeep];
    double log_q[kU][kBins];                  // a clear move's term, without log keep
    double log_rest[kU][kKeep][kR][kBins];    // any other response's term
    static int bin(double miss) {
        const int b = static_cast<int>(std::floor(4.0 * std::log2(miss / kFirstMiss)));
        return b < 0 ? 0 : b >= kBins ? kBins - 1 : b;
    }
    static int r_bin(double r) { return r < 0.003 ? 0 : r < 0.02 ? 1 : r < 0.08 ? 2 : r < 0.3 ? 3 : 4; }
    ScanTable() {
        static constexpr double kLapse[kKeep] = {1e-4, 1e-3, 3e-3, 0.01, 0.02, 0.04, 0.07, 0.11, 0.16, 0.24, 0.38, 0.59};
        static constexpr double kRatio[kR] = {0.0, 0.008, 0.04, 0.15, 0.6};
        const NormalPair& normal = normal_pair();
        for (int j = 0; j < kKeep; ++j) {
            lapse[j] = kLapse[j];
            log_keep[j] = std::log1p(-kLapse[j]);
        }
        for (int k = 0; k < kU; ++k) {
            u[k] = std::log(kSigmaHi / kSigmaLo) * k / (kU - 1) + std::log(kSigmaLo);
            const double sigma = std::exp(u[k]);
            const double Z = 0.5 * std::erf(180.0 / sigma * kInvSqrt2);
            for (int b = 0; b < kBins; ++b) {
                const double center = kFirstMiss * std::exp2((b + 0.5) / 4.0);
                const double q = std::fmin(1.0, normal.value(center / sigma) / Z);
                log_q[k][b] = std::log(q);
                for (int j = 0; j < kKeep; ++j)
                    for (int r = 0; r < kR; ++r)
                        log_rest[k][j][r][b] = std::log1p(-(1.0 - kLapse[j]) * q * (1.0 - kRatio[r]));
            }
        }
    }
};
inline const ScanTable& scan_table() {
    static const ScanTable t;  // thread-safe one-time initialization
    return t;
}

// Sums over a set of responses: the value, and the pieces of the gradient and
// Hessian in (log sigma_g, lapse_g) per group and kappa (not yet log kappa).
struct Sums {
    double f, gk, hkk;
    double fg[kG];  // each group's share of f
    double gu[kG], gl[kG], huu[kG], hul[kG], hll[kG], huk[kG], hlk[kG];
    void clear(int G) {
        (void)G;
        f = gk = hkk = 0;
        for (int g = 0; g < kG; ++g) fg[g] = gu[g] = gl[g] = huu[g] = hul[g] = hll[g] = huk[g] = hlk[g] = 0;
    }
    void add(const Sums& o, int G) {
        f += o.f;
        gk += o.gk;
        hkk += o.hkk;
        for (int g = 0; g < G; ++g) {
            fg[g] += o.fg[g];
            gu[g] += o.gu[g];
            gl[g] += o.gl[g];
            huu[g] += o.huu[g];
            hul[g] += o.hul[g];
            hll[g] += o.hll[g];
            huk[g] += o.huk[g];
            hlk[g] += o.hlk[g];
        }
    }
};

struct Derivs {
    double f;
    double g[kDim];
    double h[kDim][kDim];
};

// One participant's responses, regrouped for evaluation: block by block, within
// a block group by group, and within a group the candidates for the plain-move
// shortcut first.
struct Workspace {
    int n_blocks = 0, m = 0, G = 0;
    std::vector<double> miss, cm1, stay, log_stay, thr;
    std::vector<int> seg;     // [(b * G + g) * 3 + k]: k = 0 begin, 1 end of candidates, 2 end
    std::vector<int> count;   // [b * G + g] responses
    std::vector<double> min_miss;  // [b * G + g] smallest positive miss (infinity if none)
    // [(b * G + g)][bin]: how many of the shortcut candidates (clear moves) fall in each
    // miss bin of the coarse map. The other responses are sorted when a map is made.
    std::vector<float> hist;
    std::vector<Sums> pieces; // per-block pieces of evaluations, several buffers of n_blocks each
    std::vector<unsigned char> mask;

    void prepare(const double* miss_in, const double* log_stay_in, const double* cos_err,
                 const unsigned char* group, int n_blocks_in, int m_in, int G_in, int n_piece_buffers) {
        n_blocks = n_blocks_in;
        m = m_in;
        G = G_in;
        const size_t total = (size_t)n_blocks * m;
        miss.resize(total);
        cm1.resize(total);
        stay.resize(total);
        log_stay.resize(total);
        thr.resize(total);
        seg.resize((size_t)n_blocks * G * 3);
        count.resize((size_t)n_blocks * G);
        min_miss.resize((size_t)n_blocks * G);
        hist.assign((size_t)n_blocks * G * ScanTable::kBins, 0.0f);
        pieces.resize((size_t)n_piece_buffers * n_blocks);
        mask.resize(n_blocks);
        int at = 0;
        for (int b = 0; b < n_blocks; ++b) {
            const long base = (long)b * m;
            for (int g = 0; g < G; ++g) {
                const int begin = at;
                double smallest = std::numeric_limits<double>::infinity();
                for (int pass = 0; pass < 2; ++pass) {
                    for (int t = 0; t < m; ++t) {
                        const long i = base + t;
                        if (G > 1 && group[i] != g) continue;
                        // The shortcut needs log(stay) + 44 <= log(p_move) + log(move density).
                        // p_move >= 2 keep (Phi(z) - 1/2), and Phi(z) - 1/2 >= phi(1) min(z, 1)
                        // with z >= miss / 64. Everything that does not depend on the
                        // parameters goes into thr; see eval_segment for the rest.
                        double threshold = 1.0;
                        if (miss_in[i] > 0) {
                            const int e = std::ilogb(miss_in[i]) - 6;
                            threshold = log_stay_in[i] + 44.8 - 0.6931471805599453 * (e < 0 ? e : 0);
                        }
                        if ((threshold < 0) != (pass == 0)) continue;
                        if (miss_in[i] > 0) {
                            if (miss_in[i] < smallest) smallest = miss_in[i];
                            if (pass == 0) hist[((size_t)b * G + g) * ScanTable::kBins + ScanTable::bin(miss_in[i])] += 1.0f;
                        }
                        miss[at] = miss_in[i];
                        cm1[at] = cos_err[i] - 1.0;
                        log_stay[at] = log_stay_in[i];
                        thr[at] = threshold;
                        stay[at] = pass == 0 ? 0.0 : std::exp(log_stay_in[i]);  // candidates: on demand
                        ++at;
                    }
                    if (pass == 0) seg[((size_t)b * G + g) * 3 + 1] = at;
                }
                seg[((size_t)b * G + g) * 3] = begin;
                seg[((size_t)b * G + g) * 3 + 2] = at;
                count[(size_t)b * G + g] = at - begin;
                min_miss[(size_t)b * G + g] = smallest;
            }
        }
    }
};

// The parameter point, unpacked.
struct Point {
    double kappa, log_norm, omr, r_prime;
    double inv_sigma[kG], keep[kG], inv_Z[kG], Z_u[kG], Z_uu[kG];
    double log_scale[kG];  // log(keep / Z) - log_norm: the constant part of a plain move's log density
    double c0[kG];         // threshold of the shortcut check
    Point(const double* x, int G) {
        kappa = std::exp(x[2 * G]);
        const Bessel bes = bessel(kappa);
        log_norm = kLog360 + bes.log_i0e;
        omr = bes.one_minus_ratio;
        const double r = 1.0 - omr;
        r_prime = 1.0 - r / kappa - r * r;
        for (int g = 0; g < G; ++g) {
            const double sigma = std::exp(x[2 * g]);
            inv_sigma[g] = 1.0 / sigma;
            keep[g] = 1.0 - x[2 * g + 1];
            const double z0 = 180.0 * inv_sigma[g];
            const double Z = 0.5 * std::erf(z0 * kInvSqrt2);
            inv_Z[g] = 1.0 / Z;
            const double phi0 = std::exp(-0.5 * z0 * z0) * kInvSqrt2Pi;
            Z_u[g] = -z0 * phi0;
            Z_uu[g] = z0 * phi0 * (1.0 - z0 * z0);
            const double log_keep = std::log(keep[g]);
            log_scale[g] = log_keep - std::log(Z) - log_norm;
            c0[g] = log_norm - log_keep;
        }
    }
};

// Adds the responses of one group in one block to `out`.
inline void eval_segment(const Workspace& w, const int* s, int g, const Point& pt, bool derivatives,
                         Sums& out) {
    const NormalPair& normal = normal_pair();
    const double inv_sigma = pt.inv_sigma[g], keep = pt.keep[g], inv_Z = pt.inv_Z[g];
    const double Z_u = pt.Z_u[g], Z_uu = pt.Z_uu[g];
    const double kappa = pt.kappa, log_norm = pt.log_norm, omr = pt.omr, r_prime = pt.r_prime;
    const double* miss = w.miss.data();
    const double* cm1 = w.cm1.data();
    const double* stay = w.stay.data();
    const double* log_stay = w.log_stay.data();
    const double* thr = w.thr.data();

    double f = 0, product = 1.0;
    double gu = 0, gl = 0, gk = 0, huu = 0, hul = 0, huk = 0, hll = 0, hlk = 0, hkk = 0;

    // The same arithmetic as response_detail::evaluate, for one response.
    auto general = [&](int i, double stay_i) {
        const double z = miss[i] * inv_sigma;
        double N, phi;
        if (derivatives) {
            normal.both(z, N, phi);
        } else {
            N = normal.value(z);
            phi = 0;
        }
        if (!(N > 0)) {  // miss == 0: the paddle cannot move, whatever the parameters
            f += log_stay[i];
            return;
        }
        const double q = N * inv_Z, p = keep * q;
        const double E = std::exp(kappa * cm1[i] - log_norm);
        const double D = stay_i + p * (E - stay_i);
        double wa, rho, wa_over_p;
        if (D > 1e-30) {
            product *= D;
            if (product < 1e-270) {
                f += std::log(product);
                product = 1.0;
            }
            if (!derivatives) return;
            wa_over_p = E / D;
            wa = p * wa_over_p;
            rho = (E - stay_i) / D;
        } else if (D > 1e-280) {
            f += std::log(D);
            if (!derivatives) return;
            wa_over_p = E / D;
            wa = p * wa_over_p;
            rho = (E - stay_i) / D;
        } else {  // both components underflow: same sum in log space
            const double a = std::log(p) + kappa * cm1[i] - log_norm;
            const double b = std::log1p(-p) + log_stay[i];
            const double top = a > b ? a : b;
            const double L = top + std::log1p(std::exp(-std::fabs(a - b)));
            f += L;
            wa = std::exp(a - L);
            wa_over_p = wa / p;
            rho = wa_over_p - std::exp(b - L) / (1.0 - p);
        }
        if (!derivatives) return;
        const double zphi = z * phi;
        const double q_u = (-zphi - q * Z_u) * inv_Z;
        const double q_uu = (zphi * (1.0 - z * z) - 2.0 * q_u * Z_u - q * Z_uu) * inv_Z;
        const double p_u = keep * q_u;
        const double Lu = p_u * rho, Ll = -q * rho;
        const double ck = cm1[i] + omr;
        const double Lk = wa * ck;
        gu += Lu;
        gl += Ll;
        gk += Lk;
        huu += keep * q_uu * rho - Lu * Lu;
        hul += -q_u * rho - Lu * Ll;
        hll += -Ll * Ll;
        huk += p_u * wa_over_p * ck - Lu * Lk;
        hlk += -q * wa_over_p * ck - Ll * Lk;
        hkk += wa * (ck * ck - r_prime) - Lk * Lk;
    };

    // Plain moves. Their log density is log_scale + log(Phi(z) - 1/2) + kappa cm1; the sums
    // below are what the value and the derivatives need.
    const double c0 = pt.c0[g];
    double n_plain = 0, product_N = 1.0, sum_cm1 = 0, sum_w = 0, sum_w2 = 0;
    if (derivatives) {
        for (int i = s[0]; i < s[1]; ++i) {
            if (!(kappa * cm1[i] - thr[i] >= c0)) {
                general(i, std::exp(log_stay[i]));
                continue;
            }
            const double z = miss[i] * inv_sigma;
            double N, phi;
            normal.both(z, N, phi);
            product_N *= N;
            if (product_N < 1e-270) {
                f += std::log(product_N);
                product_N = 1.0;
            }
            n_plain += 1.0;
            sum_cm1 += cm1[i];
            const double wz = z * phi / N;
            sum_w += wz;
            sum_w2 += wz * (1.0 - z * z) - wz * wz;
        }
    } else {
        for (int i = s[0]; i < s[1]; ++i) {
            if (!(kappa * cm1[i] - thr[i] >= c0)) {
                general(i, std::exp(log_stay[i]));
                continue;
            }
            product_N *= normal.value(miss[i] * inv_sigma);
            if (product_N < 1e-270) {
                f += std::log(product_N);
                product_N = 1.0;
            }
            n_plain += 1.0;
            sum_cm1 += cm1[i];
        }
    }
    for (int i = s[1]; i < s[2]; ++i) general(i, stay[i]);

    f += std::log(product) + std::log(product_N) + n_plain * pt.log_scale[g] + kappa * sum_cm1;
    out.f += f;
    out.fg[g] += f;
    if (!derivatives) return;
    const double zu_over_z = Z_u * inv_Z, inv_keep = 1.0 / keep;
    gu += -sum_w - n_plain * zu_over_z;
    gl += -n_plain * inv_keep;
    gk += sum_cm1 + n_plain * omr;
    huu += sum_w2 - n_plain * (Z_uu * inv_Z - zu_over_z * zu_over_z);
    hll += -n_plain * inv_keep * inv_keep;
    hkk += -n_plain * r_prime;
    out.gu[g] += gu;
    out.gl[g] += gl;
    out.gk += gk;
    out.huu[g] += huu;
    out.hul[g] += hul;
    out.hll[g] += hll;
    out.huk[g] += huk;
    out.hlk[g] += hlk;
    out.hkk += hkk;
}

#ifdef EM_RESPONSE_PROFILE  // test builds only: counters per thread
inline thread_local long n_response_evals[2] = {0, 0};  // responses evaluated: value only, with derivatives
inline thread_local long n_maximize_calls = 0, n_maximize_iters = 0, n_probes = 0, n_retries = 0;
inline thread_local int stage = 0;                 // 0 all blocks, 1 fold polish, 2 retry, 3 held-out
inline thread_local long n_stage_evals[4] = {0, 0, 0, 0};
#define EM_STAGE(k) (::em::grouped_detail::stage = (k))
#else
#define EM_STAGE(k) ((void)0)
#endif

// Sums over the blocks with use_block set. If pieces is not null, also keeps each block's own sums.
// only_group: -1 for every group, or the one group whose responses are to be summed.
inline void eval_blocks(const Workspace& w, const double* x, bool derivatives,
                        const unsigned char* use_block, Sums* pieces, Sums& total, int only_group = -1) {
    const int G = w.G;
    const Point pt(x, G);
    total.clear(G);
    const int g_begin = only_group < 0 ? 0 : only_group, g_end = only_group < 0 ? G : only_group + 1;
    for (int b = 0; b < w.n_blocks; ++b) {
        if (!use_block[b]) continue;
        Sums local;
        local.clear(G);
        for (int g = g_begin; g < g_end; ++g) {
            const int* s = &w.seg[((size_t)b * G + g) * 3];
#ifdef EM_RESPONSE_PROFILE
            n_response_evals[derivatives] += s[2] - s[0];
            n_stage_evals[stage] += s[2] - s[0];
#endif
            if (s[2] > s[0]) eval_segment(w, s, g, pt, derivatives, local);
        }
        if (pieces) pieces[b] = local;
        total.add(local, G);
    }
}

// One group's share of the value over the blocks with use_block set.
inline double eval_group_value(const Workspace& w, const double* x, int g, const unsigned char* use_block) {
    const int G = w.G;
    const Point pt(x, G);
    Sums local;
    local.clear(G);
    for (int b = 0; b < w.n_blocks; ++b) {
        if (!use_block[b]) continue;
        const int* s = &w.seg[((size_t)b * G + g) * 3];
#ifdef EM_RESPONSE_PROFILE
        n_response_evals[0] += s[2] - s[0];
        n_stage_evals[stage] += s[2] - s[0];
#endif
        if (s[2] > s[0]) eval_segment(w, s, g, pt, false, local);
    }
    return local.f;
}

// Value, gradient and Hessian in x = (log sigma_g, lapse_g, ..., log kappa) from the sums.
inline void assemble(const Sums& s, int G, double kappa, Derivs& e) {
    const int P = 2 * G + 1, ik = 2 * G;
    e.f = s.f;
    for (int i = 0; i < P; ++i)
        for (int j = 0; j < P; ++j) e.h[i][j] = 0;
    for (int g = 0; g < G; ++g) {
        const int iu = 2 * g, il = iu + 1;
        e.g[iu] = s.gu[g];
        e.g[il] = s.gl[g];
        e.h[iu][iu] = s.huu[g];
        e.h[iu][il] = e.h[il][iu] = s.hul[g];
        e.h[il][il] = s.hll[g];
        e.h[iu][ik] = e.h[ik][iu] = kappa * s.huk[g];
        e.h[il][ik] = e.h[ik][il] = kappa * s.hlk[g];
    }
    e.g[ik] = kappa * s.gk;
    e.h[ik][ik] = kappa * kappa * s.hkk + kappa * s.gk;
}

// One group: solves (mu I - H) d = g on the free coordinates by Cholesky, exactly as
// response_detail::newton_direction. False if the matrix is not positive definite.
inline bool newton_direction(const Derivs& e, int P, const bool* free_, double mu, double* d) {
    int idx[kDim], n = 0;
    for (int i = 0; i < P; ++i) {
        d[i] = 0;
        if (free_[i]) idx[n++] = i;
    }
    double a[kDim][kDim], l[kDim][kDim], y[kDim];
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j) {
            a[i][j] = -e.h[idx[i]][idx[j]] + (i == j ? mu : 0.0);
            l[i][j] = 0;
        }
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j <= i; ++j) {
            double s = a[i][j];
            for (int k = 0; k < j; ++k) s -= l[i][k] * l[j][k];
            if (i == j) {
                if (!(s > 1e-12 * (std::fabs(a[i][i]) + 1e-300))) return false;
                l[i][i] = std::sqrt(s);
            } else {
                l[i][j] = s / l[j][j];
            }
        }
    }
    for (int i = 0; i < n; ++i) {
        double s = e.g[idx[i]];
        for (int k = 0; k < i; ++k) s -= l[i][k] * y[k];
        y[i] = s / l[i][i];
    }
    for (int i = n - 1; i >= 0; --i) {
        double s = y[i];
        for (int k = i + 1; k < n; ++k) s -= l[k][i] * d[idx[k]];
        d[idx[i]] = s / l[i][i];
    }
    return true;
}

// Several groups: the Newton direction using the Hessian's shape. Each group's two
// parameters interact only with each other and with kappa, so the system is solved
// group by group and then for kappa.
//
// A group whose own 2 x 2 part is not negative definite is handled by itself, one
// coordinate at a time and apart from kappa: a coordinate with real downward curvature
// takes its own Newton step, and one without (a flat or upward-curving direction) is
// sent as far as the step cap allows in the direction of its gradient. The line search
// and the bound probe in maximize take it from there. Likewise kappa.
// pure: every group, and kappa, took the plain Newton step.
inline void block_direction(const Derivs& e, int G, const bool* free_, double* d, bool& pure) {
    const int ik = 2 * G;
    constexpr double kFar = 1e30;  // "as far as the cap allows"
    pure = true;
    for (int i = 0; i <= ik; ++i) d[i] = 0.0;
    int n[kG], idx[kG][2];
    bool coupled[kG];
    double y[kG][2], v[kG][2];  // A^-1 g and A^-1 b, per group
    double schur = -e.h[ik][ik], rhs = e.g[ik];
    auto positive = [](double a) { return a > 1e-12 * (std::fabs(a) + 1e-300); };
    for (int g = 0; g < G; ++g) {
        n[g] = 0;
        coupled[g] = false;
        for (int j = 0; j < 2; ++j)
            if (free_[2 * g + j]) idx[g][n[g]++] = 2 * g + j;
        if (n[g] == 0) continue;
        const int i0 = idx[g][0], i1 = idx[g][n[g] - 1];
        const double a00 = -e.h[i0][i0], a01 = n[g] == 2 ? -e.h[i0][i1] : 0.0, a11 = -e.h[i1][i1];
        const double b0 = free_[ik] ? -e.h[i0][ik] : 0.0, b1 = free_[ik] ? -e.h[i1][ik] : 0.0;
        if (n[g] == 1 && positive(a00)) {
            y[g][0] = e.g[i0] / a00;
            v[g][0] = b0 / a00;
            coupled[g] = true;
        } else if (n[g] == 2 && positive(a00)) {
            const double s11 = a11 - a01 * a01 / a00;
            if (s11 > 1e-12 * (std::fabs(a11) + 1e-300)) {
                y[g][1] = (e.g[i1] - a01 * e.g[i0] / a00) / s11;
                y[g][0] = (e.g[i0] - a01 * y[g][1]) / a00;
                v[g][1] = (b1 - a01 * b0 / a00) / s11;
                v[g][0] = (b0 - a01 * v[g][1]) / a00;
                coupled[g] = true;
            }
        }
        if (coupled[g]) {
            if (free_[ik]) {
                schur -= b0 * v[g][0] + (n[g] == 2 ? b1 * v[g][1] : 0.0);
                rhs -= b0 * y[g][0] + (n[g] == 2 ? b1 * y[g][1] : 0.0);
            }
            continue;
        }
        pure = false;
        for (int j = 0; j < n[g]; ++j) {
            const int i = idx[g][j];
            const double a = -e.h[i][i];
            d[i] = positive(a) ? e.g[i] / a : e.g[i] > 0 ? kFar : e.g[i] < 0 ? -kFar : 0.0;
        }
    }
    double dk = 0.0;
    if (free_[ik]) {
        if (schur > 1e-12 * (std::fabs(e.h[ik][ik]) + 1e-300)) {
            dk = rhs / schur;
        } else {
            pure = false;
            dk = positive(-e.h[ik][ik]) ? e.g[ik] / -e.h[ik][ik] : e.g[ik] > 0 ? kFar : e.g[ik] < 0 ? -kFar : 0.0;
            for (int g = 0; g < G; ++g)  // kappa goes its own way: no coupling this step
                if (coupled[g])
                    for (int j = 0; j < n[g]; ++j) v[g][j] = 0.0;
        }
    }
    d[ik] = dk;
    for (int g = 0; g < G; ++g)
        if (coupled[g])
            for (int j = 0; j < n[g]; ++j) d[idx[g][j]] = y[g][j] - v[g][j] * dk;
}

// What maximize works on: a set of blocks of one participant, a box, and the
// coordinates that are held fixed (groups with no responses in those blocks).
struct Problem {
    const Workspace* w;
    const unsigned char* use_block;
    double lo[kDim], hi[kDim];
    bool fixed[kDim];
    int only_group = -1;  // if not -1: only this group's responses count (the rest must be fixed)
};

// Newton ascent from x within the box. Leaves the maximizer in x and returns its value.
//
// Each step is a Newton step on the coordinates that are free to move, damped if the Hessian is
// not negative definite, capped in length, and clipped to the box. A coordinate on a bound is
// held there while the gradient, or the step itself, pushes it outward. With one group this is
// response_detail::maximize step for step. With several, the direction comes from
// block_direction, each coordinate is capped on its own, and creeping sigma_resp steps are
// replaced by a direct try of the bound they head for.
//
// initial: the sums at x if the caller already has them, else null.
// finish_gain: if positive, a full Newton step that promises less than this is taken without
//   evaluating where it lands, and the value returned is the quadratic model's.
// pieces: null, or two buffers of n_blocks sums; on return *final_pieces points at the one holding
//   the per-block pieces at x (null if the last step was not evaluated, or initial was used as is).
inline double maximize(const Problem& pr, double* x, const Sums* initial, double finish_gain,
                       Sums* pieces, const Sums** final_pieces) {
#ifdef EM_RESPONSE_TRACE
    std::printf("  maximize (initial %d, finish %g)\n", initial != nullptr, finish_gain);
#endif
    const Workspace& w = *pr.w;
    const int G = w.G, P = 2 * G + 1;
    const bool several = G > 1;
    Sums* buffer[2] = {pieces, pieces ? pieces + w.n_blocks : nullptr};
    int current = 0;
    Derivs e, trial;
    Sums total, trial_total;
    bool have_pieces = false;
    if (initial) {
        total = *initial;
    } else {
        eval_blocks(w, x, true, pr.use_block, buffer[current], total, pr.only_group);
        have_pieces = pieces != nullptr;
    }
    assemble(total, G, std::exp(x[2 * G]), e);
    double value = e.f;
    int probes[kG] = {0, 0, 0, 0};
    auto max_step = [G](int i) { return i < 2 * G && (i & 1) ? 0.2 : 1.0; };
#ifdef EM_RESPONSE_PROFILE
    ++n_maximize_calls;
#endif
    for (int iter = 0; iter < 200; ++iter) {
        if (!std::isfinite(e.f)) break;
#ifdef EM_RESPONSE_PROFILE
        ++n_maximize_iters;
#endif
        bool inward[kDim], free_[kDim];  // inward: on a bound, or inside, with room to follow the gradient
        for (int i = 0; i < P; ++i) {
            inward[i] = !pr.fixed[i] &&
                        !((x[i] <= pr.lo[i] && e.g[i] <= 0) || (x[i] >= pr.hi[i] && e.g[i] >= 0));
            free_[i] = inward[i];
        }

        // Newton direction on the free coordinates. Drop any coordinate the step would push
        // out of the box and solve again, so that a short enough step never needs clipping.
        double d[kDim], mu = 0.0, predicted = 0.0;
        for (int i = 0; i < P; ++i) d[i] = 0;
        bool failed = false, pure = true;
        for (;;) {
            int n_free = 0;
            double scale = 0.0;
            for (int i = 0; i < P; ++i)
                if (free_[i]) {
                    ++n_free;
                    scale = std::fmax(scale, std::fabs(e.h[i][i]));
                }
            if (n_free == 0) break;
            if (several) {
                block_direction(e, G, free_, d, pure);
                for (int i = 0; i < P; ++i)
                    if (!(d[i] == d[i])) failed = true;  // not a number: the derivatives are not finite
            } else {
                mu = 0.0;
                while (!newton_direction(e, P, free_, mu, d)) {
                    mu = mu == 0.0 ? 1e-3 * scale + 1e-12 : 10.0 * mu;
                    if (!(mu < 1e200)) {
                        failed = true;
                        break;
                    }
                }
                pure = mu == 0.0;
            }
            if (failed) break;
            bool dropped = false;
            for (int i = 0; i < P; ++i)
                if (free_[i] && ((x[i] <= pr.lo[i] && d[i] < 0) || (x[i] >= pr.hi[i] && d[i] > 0))) {
                    free_[i] = false;
                    dropped = true;
                }
            if (!dropped) break;
        }
        if (failed) break;  // derivatives are not finite: give up here
#ifdef EM_RESPONSE_TRACE
        std::printf("   it %2d f %.9f pure %d x:", iter, e.f, (int)pure);
        for (int i = 0; i < P; ++i) std::printf(" %.4f", x[i]);
        std::printf(" | g:");
        for (int i = 0; i < P; ++i) std::printf(" %.1e", e.g[i]);
        std::printf(" | d:");
        for (int i = 0; i < P; ++i) std::printf(" %.1e", d[i]);
        std::printf(" | free:");
        for (int i = 0; i < P; ++i) std::printf("%d", (int)free_[i]);
        std::printf("\n");
#endif

        if (several) {
            // A creeping sigma_resp: walk it in the direction it is heading, doubling the
            // stride while its group's likelihood keeps rising, so it reaches the top of a
            // long gentle slope (or the bound) in a few cheap evaluations of that group
            // alone, and never steps across a drop.
            bool moved = false;
            for (int g = 0; g < G && !moved; ++g) {
                const int iu = 2 * g;
                const double step = std::fmin(std::fabs(d[iu]), max_step(iu)), own = std::fabs(e.g[iu]) * step;
                if (probes[g] >= kProbes || !free_[iu] || !(step > kCreepStep) || !(e.g[iu] * d[iu] > 0) ||
                    !(own < kCreepGain))
                    continue;
                ++probes[g];
#ifdef EM_RESPONSE_PROFILE
                ++n_probes;
#endif
                const double origin = x[iu];
                double at = origin, value_at = total.fg[g], stride = d[iu] > 0 ? step : -step;
                for (int hop = 0; hop < 40; ++hop) {
                    stride *= 2.0;
                    const double next = std::fmin(pr.hi[iu], std::fmax(pr.lo[iu], at + stride));
                    if (next == at) break;
                    x[iu] = next;
                    const double value_next = eval_group_value(w, x, g, pr.use_block);
                    if (!(value_next > value_at)) break;
                    at = next;
                    value_at = value_next;
                }
                x[iu] = at;
                moved = at != origin;
            }
            if (moved) {
                eval_blocks(w, x, true, pr.use_block, buffer[current], total, pr.only_group);
                assemble(total, G, std::exp(x[2 * G]), e);
                value = e.f;
                have_pieces = pieces != nullptr;
                continue;
            }
        }

        // Cap the step: as a whole with one group, coordinate by coordinate with several.
        double shrink = 1.0;
        bool capped = false;
        for (int i = 0; i < P; ++i) {
            if (!free_[i]) d[i] = 0.0;
            if (several) {
                if (std::fabs(d[i]) > max_step(i)) {
                    d[i] = d[i] > 0 ? max_step(i) : -max_step(i);
                    capped = true;
                }
            } else {
                shrink = std::fmax(shrink, std::fabs(d[i]) / max_step(i));
            }
        }
        for (int i = 0; i < P; ++i) {
            d[i] /= shrink;
            predicted += e.g[i] * d[i];
        }
        if (shrink != 1.0) capped = true;
        if (predicted < 1e-11) {
            // Stationary on the free coordinates. A coordinate that was dropped above may still
            // have room to follow its own gradient; if so, move along those alone.
            predicted = 0.0;
            for (int i = 0; i < P; ++i) {
                d[i] = 0.0;
                if (inward[i] && !free_[i]) {
                    const double step = e.g[i] / std::fmax(std::fabs(e.h[i][i]), 1e-12);
                    d[i] = std::fmin(max_step(i), std::fmax(-max_step(i), step));
                    predicted += e.g[i] * d[i];
                }
            }
            if (predicted < 1e-11) break;  // converged
            pure = false;                  // not a pure Newton step
        }

        if (finish_gain > 0 && pure && !capped && predicted < finish_gain) {
            bool inside = true;  // and short: a long step in a weakly curved direction is not final
            for (int i = 0; i < P; ++i)
                if (!(x[i] + d[i] >= pr.lo[i] && x[i] + d[i] <= pr.hi[i]) || std::fabs(d[i]) > kFinishStep) inside = false;
            if (inside) {
                for (int i = 0; i < P; ++i) x[i] += d[i];
                value = e.f + 0.5 * predicted;  // g.d + d.H.d / 2 with H d = -g on the free coordinates
                have_pieces = false;
                break;
            }
        }

        // Backtrack along the clipped path until the value improves enough.
        double t = 1.0, xn[kDim], gain = 0.0;
        bool accepted = false;
        for (int ls = 0; ls < 50; ++ls, t *= 0.5) {
            gain = 0.0;
            for (int i = 0; i < P; ++i) {
                xn[i] = std::fmin(pr.hi[i], std::fmax(pr.lo[i], x[i] + t * d[i]));
                gain += e.g[i] * (xn[i] - x[i]);
            }
            if (gain <= 0) continue;  // clipping reversed the direction: shorten the step
            eval_blocks(w, xn, true, pr.use_block, buffer[1 - current], trial_total, pr.only_group);
            assemble(trial_total, G, std::exp(xn[2 * G]), trial);
            if (trial.f >= e.f + 1e-4 * gain) {
                accepted = true;
                break;
            }
        }
        if (!accepted) break;
        for (int i = 0; i < P; ++i) x[i] = xn[i];
        e = trial;
        total = trial_total;
        value = e.f;
        current = 1 - current;
        have_pieces = pieces != nullptr;
        // Newton converges quadratically, so after a full undamped step this small the rest is
        // noise. (With finish_gain the loop goes round once more instead: the derivatives at
        // the new point are already in hand, and the last step they give costs nothing.)
        if (gain < 1e-7 && pure && t == 1.0 && !capped && !(finish_gain > 0)) break;
    }
    if (final_pieces) *final_pieces = have_pieces ? buffer[current] : nullptr;
    return value;
}

struct Maximum {
    double x[kDim];
    double f;
};

// One group's two parameters at a local maximum of its own share of the likelihood.
struct Candidate {
    double u, l, f;  // log sigma_resp, p_stay_lapse, the group's log likelihood
};

inline bool same_candidate(const Candidate& a, const Candidate& b) {
    return std::fabs(a.u - b.u) < 1e-3 && std::fabs(a.l - b.l) < 1e-4;
}

// The hills of one group's coarse map over the blocks in use: local maxima along
// sigma_resp of the map maximized over p_stay_lapse, highest first, leaving out any
// that is more than `margin` below the highest. f is the map's value, not a likelihood.
inline constexpr int kMaxPeaks = 4;

// The coarse map itself: grid[k][j] for sigma_resp k and p_stay_lapse j, up to a constant.
// kappa comes from x.
inline void scan_grid(const Workspace& w, const unsigned char* use_block, int g, const double* x,
                      double grid[ScanTable::kU][ScanTable::kKeep]) {
    using T = ScanTable;
    const T& t = scan_table();
    const double kappa = std::exp(x[2 * w.G]);
    const double log_norm = kLog360 + bessel(kappa).log_i0e;
    double moved[T::kBins] = {0}, rest[T::kR][T::kBins] = {{0}}, n_moved = 0;
    bool any_rest[T::kR] = {false, false, false, false, false};
    for (int b = 0; b < w.n_blocks; ++b) {
        if (!use_block[b]) continue;
        const float* h = &w.hist[((size_t)b * w.G + g) * T::kBins];
        for (int i = 0; i < T::kBins; ++i) moved[i] += h[i];
        const int* s = &w.seg[((size_t)b * w.G + g) * 3];
        for (int i = s[1]; i < s[2]; ++i) {
            if (!(w.miss[i] > 0)) continue;
            const double r = std::exp(kappa * w.cm1[i] - log_norm) / w.stay[i];
            if (r >= T::kMoved) {
                moved[T::bin(w.miss[i])] += 1.0;
            } else {
                rest[T::r_bin(r)][T::bin(w.miss[i])] += 1.0;
                any_rest[T::r_bin(r)] = true;
            }
        }
    }
    for (int i = 0; i < T::kBins; ++i) n_moved += moved[i];
    for (int k = 0; k < T::kU; ++k) {
        double a = 0;
        for (int i = 0; i < T::kBins; ++i) a += moved[i] * t.log_q[k][i];
        for (int j = 0; j < T::kKeep; ++j) {
            double v = a + n_moved * t.log_keep[j];
            for (int r = 0; r < T::kR; ++r) {
                if (!any_rest[r]) continue;
                const double* table = t.log_rest[k][j][r];
                for (int i = 0; i < T::kBins; ++i) v += rest[r][i] * table[i];
            }
            grid[k][j] = v;
        }
    }
}

// profile: the map maximized over p_stay_lapse at each of the kU values of sigma_resp.
inline int scan_group(const Workspace& w, const unsigned char* use_block, int g, const double* x, double margin,
                      Candidate* peaks, double* profile) {
    using T = ScanTable;
    const T& t = scan_table();
    double grid[T::kU][T::kKeep];
    scan_grid(w, use_block, g, x, grid);
    int best_keep[T::kU];
    for (int k = 0; k < T::kU; ++k) {
        profile[k] = -INFINITY;
        best_keep[k] = 0;
        for (int j = 0; j < T::kKeep; ++j)
            if (grid[k][j] > profile[k]) {
                profile[k] = grid[k][j];
                best_keep[k] = j;
            }
    }
    double top = -INFINITY;
    for (int k = 0; k < T::kU; ++k) top = std::fmax(top, profile[k]);
    Candidate found[T::kU];
    int n = 0;
    for (int k = 0; k < T::kU; ++k) {
        // A local maximum; on a level stretch, its lowest sigma_resp.
        const bool above_left = k == 0 || profile[k] > profile[k - 1];
        const bool above_right = k == T::kU - 1 || profile[k] >= profile[k + 1];
        if (!above_left || !above_right || !(profile[k] >= top - margin)) continue;
        int at = n++;
        while (at > 0 && found[at - 1].f < profile[k]) {
            found[at] = found[at - 1];
            --at;
        }
        found[at] = {t.u[k], t.lapse[best_keep[k]], profile[k]};
    }
    if (n > kMaxPeaks) n = kMaxPeaks;
    for (int i = 0; i < n; ++i) peaks[i] = found[i];
    return n;
}

}  // namespace grouped_detail

// Cross-validation over blocks, as fit_folds above, for the grouped model.
// group: n_blocks * m codes, block after block (ignored with one group).
// params: response_param_count(n_groups) numbers per fold. May be called from
// many threads at once (its working memory is per thread, and is allocated only
// when a thread first needs it or needs more).
// With one group this finds the same maxima as fit_folds, about three times
// faster; the parameters agree to fit_folds's own stopping tolerance (about 1e-5
// in sigma_resp and move_sd_deg, 2e-7 in p_stay_lapse).
inline void fit_folds_grouped(const double* miss, const double* log_stay, const double* cos_err,
                              const unsigned char* group, int n_blocks, int m, int n_folds, int n_groups,
                              double* train_ll, double* heldout_ll, double* params) {
    using namespace grouped_detail;
    const int G = n_groups, P = 2 * G + 1;
    const KappaBounds& kb = kappa_bounds();

    // Per-block pieces: two scratch buffers for maximize, and the all-blocks solution's.
    thread_local Workspace w;
    w.prepare(miss, log_stay, cos_err, group, n_blocks, m, G, 3);
    Sums* scratch = w.pieces.data();
    Sums* kept = scratch + 2 * (size_t)n_blocks;

    Problem pr;
    pr.w = &w;
    for (int g = 0; g < G; ++g) {
        pr.lo[2 * g] = std::log(kSigmaLo);
        pr.hi[2 * g] = std::log(kSigmaHi);
        pr.lo[2 * g + 1] = kLapseLo;
        pr.hi[2 * g + 1] = kLapseHi;
    }
    pr.lo[2 * G] = std::log(kb.lo);
    pr.hi[2 * G] = std::log(kb.hi);
    pr.fixed[2 * G] = false;
    const double lo_u = std::log(kSigmaLo);
    const double start_u = std::log(kSigmaStart), start_k = std::log(kb.start);
    const double from_above = std::log(kFromAbove), near_bound = std::log(kNearBound);
    unsigned char* use = w.mask.data();
    pr.use_block = use;

    // Responses per group and their smallest positive miss, over the blocks in use.
    int count[kG];
    double flat_below[kG];  // log of the sigma_resp below which the group's likelihood is exactly flat
    auto survey = [&]() {
        for (int g = 0; g < G; ++g) {
            count[g] = 0;
            double smallest = std::numeric_limits<double>::infinity();
            for (int b = 0; b < n_blocks; ++b) {
                if (!use[b]) continue;
                count[g] += w.count[(size_t)b * G + g];
                smallest = std::fmin(smallest, w.min_miss[(size_t)b * G + g]);
            }
            flat_below[g] = std::log(smallest / kSaturation);
            pr.fixed[2 * g] = pr.fixed[2 * g + 1] = count[g] == 0;
        }
    };

    // One group's own ascent: its two parameters from (u0, l0), everything else as in base.
    // Only that group's responses are evaluated. A sigma_resp that ends on the stretch
    // where the group's likelihood is exactly flat is reported as the lower bound.
    auto group_ascent = [&](const double* base, int g, double u0, double l0) {
        Problem own = pr;
        for (int i = 0; i < P; ++i) own.fixed[i] = true;
        own.fixed[2 * g] = own.fixed[2 * g + 1] = false;
        own.only_group = g;
        double x[kDim];
        for (int i = 0; i < P; ++i) x[i] = base[i];
        x[2 * g] = u0;
        x[2 * g + 1] = l0;
        Candidate c;
        c.f = maximize(own, x, nullptr, kFinishGain, scratch, nullptr);
        c.u = x[2 * g] <= flat_below[g] ? lo_u : x[2 * g];
        c.l = x[2 * g + 1];
        return c;
    };

    // The second-maximum retries of the one-group fit (see 3 in the notes above grouped_detail).
    auto retry = [&](Maximum& best) {
        const int iu = 0;
        if (count[0] == 0 || flat_below[0] >= from_above) return;
        double start;
        if (best.x[iu] <= pr.lo[iu]) {
            start = from_above;
        } else if (best.x[iu] < near_bound) {
            start = pr.lo[iu];
        } else {
            return;
        }
#ifdef EM_RESPONSE_PROFILE
        ++n_retries;
#endif
        Maximum c = best;
        c.x[iu] = start;
        EM_STAGE(2);
        c.f = maximize(pr, c.x, nullptr, kFinishGain, scratch, nullptr);
        if (c.f > best.f || !std::isfinite(best.f)) best = c;
    };

    // ---- All blocks together, from the standard start. A starting point for the folds.
    for (int b = 0; b < n_blocks; ++b) use[b] = 1;
    survey();
    Maximum all;
    for (int g = 0; g < G; ++g) {
        all.x[2 * g] = start_u;
        all.x[2 * g + 1] = kLapseStart;
    }
    all.x[2 * G] = start_k;
    const Sums* final_pieces = nullptr;
    EM_STAGE(0);
    all.f = maximize(pr, all.x, nullptr, 0.0, scratch, &final_pieces);
    bool have_kept = final_pieces != nullptr;
    auto keep_pieces = [&]() {  // before the scratch buffers are used again
        have_kept = final_pieces != nullptr;
        if (have_kept)
            for (int b = 0; b < n_blocks; ++b) kept[b] = final_pieces[b];
    };
    keep_pieces();

    // Several groups: each group's likelihood, given kappa, depends on its own two
    // parameters only, and it often has more than one local maximum (the stays a
    // group shows can be put down to lapses, with sigma_resp small, or to a larger
    // sigma_resp, with few lapses). So after a joint ascent, each group's coarse map
    // is consulted for hills other than the one it is on, and each of those is climbed
    // on the exact likelihood, evaluating that group's responses only; so are the two
    // near-bound retries of the one-group fit. Whatever beats the group's current
    // maximum replaces it. True if anything changed (the caller then polishes jointly).
    auto improve = [&](Maximum& best) {
        static constexpr double kMapStep = 4.0943445622221 / (ScanTable::kU - 1);  // log(60) / 20
        bool changed = false;
        for (int g = 0; g < G; ++g) {
            if (count[g] == 0) continue;
            if (best.x[2 * g] <= flat_below[g]) best.x[2 * g] = lo_u;
            const Candidate current = {best.x[2 * g], best.x[2 * g + 1], eval_group_value(w, best.x, g, use)};
            Candidate top = current;
            auto consider = [&](double u0, double l0) {
#ifdef EM_RESPONSE_PROFILE
                ++n_retries;
#endif
                const Candidate c = group_ascent(best.x, g, u0, l0);
                if (c.f > top.f + 1e-9) top = c;
            };
            Candidate peaks[kMaxPeaks];
            double profile[ScanTable::kU];
            const int n_peaks = scan_group(w, use, g, best.x, kMapMargin, peaks, profile);
            for (int j = 0; j < n_peaks; ++j) {
                // On the current hill already? (On the flat stretch every sigma_resp is the same.)
                const double peak_u = peaks[j].u <= flat_below[g] ? lo_u : peaks[j].u;
                if (std::fabs(peak_u - current.u) <= 1.5 * kMapStep) continue;
                consider(peak_u, peaks[j].l);
            }
            // Where the map is nearly level it cannot tell a small rise from none (it is good
            // to a few tenths of a nat). There the exact likelihood is sampled instead, at the
            // map's values of sigma_resp, with the current lapse and with the smallest one;
            // a climb starts wherever a sample tops its neighbours. This is done for the
            // smaller groups only: they are the ones with nearly level likelihoods, and
            // sampling them is cheap.
            double map_top = -INFINITY;
            for (int k = 0; k < ScanTable::kU; ++k) map_top = std::fmax(map_top, profile[k]);
            int in_use = 0;
            for (int q = 0; q < G; ++q) in_use += count[q];
            for (int which = 0; which < 2 && count[g] <= kSmallGroup * in_use; ++which) {
                if (which == 1 && current.l <= 2 * kLapseLo) break;
                double x2[kDim];
                for (int i = 0; i < P; ++i) x2[i] = best.x[i];
                x2[2 * g + 1] = which == 0 ? current.l : kLapseLo;
                double sample[ScanTable::kU];
                double on_flat = NAN;  // every sigma_resp on the flat stretch gives the same value
                for (int k = 0; k < ScanTable::kU; ++k) {
                    sample[k] = -INFINITY;
                    if (!(profile[k] >= map_top - kMapLevel)) continue;
                    const double u = scan_table().u[k];
                    if (u <= flat_below[g]) {
                        if (on_flat != on_flat) {
                            x2[2 * g] = lo_u;
                            on_flat = which == 0 && current.u <= lo_u ? current.f : eval_group_value(w, x2, g, use);
                        }
                        sample[k] = on_flat;
                    } else {
                        x2[2 * g] = u;
                        sample[k] = eval_group_value(w, x2, g, use);
                    }
                }
                for (int k = 0; k < ScanTable::kU; ++k) {
                    if (sample[k] == -INFINITY) continue;
                    const double u = scan_table().u[k];
                    if (u <= flat_below[g]) continue;  // the flat stretch is a hill of the map already
                    const double left = k > 0 ? sample[k - 1] : -INFINITY;
                    const double right = k + 1 < ScanTable::kU ? sample[k + 1] : -INFINITY;
                    if (!(sample[k] > left && sample[k] >= right)) continue;
                    if (std::fabs(u - current.u) <= 1.5 * kMapStep) continue;
                    consider(u, x2[2 * g + 1]);
                }
            }
            if (flat_below[g] < from_above) {
                if (current.u <= lo_u) {
                    consider(from_above, current.l);
                } else if (current.u < near_bound) {
                    consider(lo_u, current.l);
                }
            }
            if (!same_candidate(top, current)) {
                best.x[2 * g] = top.u;
                best.x[2 * g + 1] = top.l;
                changed = true;
            }
        }
        return changed;
    };
    if (G > 1) {
        EM_STAGE(2);
        if (improve(all)) {
            EM_STAGE(0);
            all.f = maximize(pr, all.x, nullptr, 0.0, scratch, &final_pieces);
            keep_pieces();
        }
    }

    // ---- Each fold, starting from the all-blocks solution.
    const int n_params = response_param_count(G);
    for (int f = 0; f < n_folds; ++f) {
        for (int b = 0; b < n_blocks; ++b) use[b] = (b % n_folds) != f;
        survey();

        Maximum best = all;
        for (int g = 0; g < G; ++g)
            if (count[g] == 0) {  // nothing to estimate them from: the starting values
                best.x[2 * g] = start_u;
                best.x[2 * g + 1] = kLapseStart;
            }
        EM_STAGE(1);
        if (have_kept) {
            Sums total;
            total.clear(G);
            for (int b = 0; b < n_blocks; ++b)
                if (use[b]) total.add(kept[b], G);
            best.f = maximize(pr, best.x, &total, kFinishGain, scratch, nullptr);
        } else {
            best.f = maximize(pr, best.x, nullptr, kFinishGain, scratch, nullptr);
        }
        if (G == 1) {
            retry(best);
        } else {
            EM_STAGE(2);
            if (improve(best)) {
                EM_STAGE(1);
                best.f = maximize(pr, best.x, nullptr, kFinishGain, scratch, nullptr);
            }
        }

        train_ll[f] = best.f;
        bool empty[kG];
        for (int g = 0; g < G; ++g) empty[g] = count[g] == 0;
        for (int b = 0; b < n_blocks; ++b) use[b] = !use[b];
        Sums held;
        EM_STAGE(3);
        eval_blocks(w, best.x, false, use, nullptr, held);
        heldout_ll[f] = held.f;
        double* out = params + (size_t)f * n_params;
        for (int g = 0; g < G; ++g) {
            const double u = best.x[2 * g];
            out[2 * g] = empty[g] ? kSigmaStart : u <= pr.lo[2 * g] ? kSigmaLo : u >= pr.hi[2 * g] ? kSigmaHi : std::exp(u);
            out[2 * g + 1] = empty[g] ? kLapseStart : best.x[2 * g + 1];
        }
        const double uk = best.x[2 * G];
        out[2 * G] = uk <= pr.lo[2 * G] ? kMoveSdHi
                     : uk >= pr.hi[2 * G] ? kMoveSdLo
                     : move_sd_from_kappa(std::exp(uk));
    }
}

}  // namespace em
