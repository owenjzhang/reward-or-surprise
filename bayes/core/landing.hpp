// Response model with a fitted landing rule: where a move is aimed and how it scatters.
//
// Whether the paddle moves is the column model of columns.hpp, unchanged:
//     log odds = sum over k of weight[k] * column[k]
//     chance of moving = kMoveFloor + (1 - 2 kMoveFloor) / (1 + exp(-log odds)).
// What is new is what happens when it does move.
//
// The aim. In the paper's model a move is aimed at the learner's ideal location.
// Here the aim is the ideal location shifted toward other locations ("anchors",
// such as the beam that just landed or the paddle's old location):
//     aim = ideal + sum over j of aim_weight[j] * aim_column[j] * (anchor[j] - ideal)
// with one fitted weight per term. Each term has an anchor and a column, so two
// terms on the same anchor, one with a column of ones and one with a column that
// follows the size of the error, make that anchor's pull depend on the error.
// (anchor - ideal) is the signed circular difference, so an aim weight of 1 on a
// single anchor puts the aim on the anchor, and 0 leaves it on the ideal location.
// The caller passes the products u[j] = aim_column[j] * (anchor[j] - ideal).
//
// The scatter around the aim is one of a small family, built from two options:
//     two widths:   a share of landings (wide_share) comes from a second, wider
//                   von Mises around the same aim;
//     by distance:  the width grows with the distance the move has to go, from the
//                   paddle's old location to the aim. Both concentrations are
//                   divided by (1 + distance / 15)^(2 distance_power), which
//                   multiplies the scatter's SD by about (1 + distance / 15)^distance_power.
// With neither it is the paper's single von Mises. Concentrations are kept between
// kKappaMin (flat) and kKappaMax whatever the parameters say. kKappaMax is the
// concentration of a paddle that stayed: if a landing could be tighter than that,
// a fit could call every stay a very exact move to the old location and gain
// likelihood from nothing but the narrower peak. The readable parameters are
//     move_sd_deg      circular SD of the (narrow) scatter for a move with nowhere to go
//     wide_share       share of landings from the wide component
//     wide_sd_deg      the wide component's circular SD, again at distance 0
//     distance_power   as above
// and the fit works with log kappa, the log odds of wide_share, the log of the
// ratio of the two concentrations, and distance_power.
// reference.py:location_log_likelihood_landing is the plain definition.
//
// Fitting. Maximum likelihood within bounds by Newton's method with the exact
// gradient and Hessian, as in columns.hpp. The likelihood (a mixture inside a
// mixture) has more than one peak, so each fold is fitted from every start the
// caller gives and the best is kept; see fit_folds_landing. The principle for
// things the data cannot determine is the same as in columns.hpp: a move weight
// whose column, or an aim weight whose term, is zero on every training response
// stays exactly at its start.
//
// Header-only, and every function may be called from many threads: the only
// shared mutable state is a count of evaluations kept for timing reports.
// Scratch memory is thread_local and allocated on a thread's first call.
#pragma once

#include <atomic>
#include <cmath>
#include <cstring>
#include <vector>

#include "columns.hpp"

namespace em {

inline constexpr int kMaxAim = 8;                 // aim terms a model may use
// Scatter families: bit 0 = two widths, bit 1 = width grows with distance.
inline constexpr int kScatterOneWidth = 0, kScatterTwoWidths = 1, kScatterByDistance = 2,
                     kScatterTwoWidthsByDistance = 3;
inline constexpr double kKappaMin = 1e-3, kKappaMax = response_detail::kKappaNoMove;   // see the top of the file
inline constexpr double kDistanceScale = 15.0;                 // degrees; see the top of the file
// Bounds of the scatter's fitted numbers, in the fit's own coordinates.
inline constexpr double kShareLogitLo = -8.0, kShareLogitHi = 3.0;      // wide_share from 0.0003 to 0.95
inline constexpr double kLogRatioLo = 0.2, kLogRatioHi = 9.0;           // log(kappa narrow / kappa wide)
inline constexpr double kDistancePowerLo = -0.5, kDistancePowerHi = 2.5;

inline int scatter_param_count(int scatter) { return 1 + ((scatter & 1) ? 2 : 0) + ((scatter & 2) ? 1 : 0); }
inline int landing_param_count(int n_columns, int n_aim, int scatter) {
    return n_columns + n_aim + scatter_param_count(scatter);
}

namespace landing_detail {

using columns_detail::kRidge;
using response_detail::bessel;
using response_detail::kLog360;
using response_detail::kPi;

inline constexpr int kP = kMaxColumns + kMaxAim + 4;   // move weights, aim weights, 4 scatter coordinates
inline constexpr double kDeg = kPi / 180.0;
inline constexpr double kStopGain = 1e-9;       // as in columns.hpp
inline constexpr double kLastStepGain = 1e-5;
inline constexpr double kLastStepSize = 2e-3;
inline constexpr int kMaxIter = 80;
inline constexpr double kRunFrom = 4.0, kRunStep = 0.5;
// Defaults for scatter numbers a start does not give (the test harness's).
inline constexpr double kDefaultShareLogit = -2.5, kDefaultLogRatio = 2.5, kDefaultMoveSd = 8.0;

// I1(kappa) / I0(kappa), accurate for small kappa too.
inline double bessel_ratio(double kappa) {
    if (kappa < 30.0) {
        const double q = 0.25 * kappa * kappa;
        double t0 = 1.0, s0 = 1.0, t1 = 1.0, s1 = 1.0;
        for (int k = 1; k < 400; ++k) {
            t0 *= q / (double(k) * k);
            t1 *= q / (double(k) * (k + 1));
            s0 += t0;
            s1 += t1;
            if (t0 < 1e-18 * s0) break;
        }
        return 0.5 * kappa * s1 / s0;
    }
    return 1.0 - bessel(kappa).one_minus_ratio;
}

// Circular SD in degrees of a von Mises with concentration kappa, and the inverse,
// for any kappa (response.hpp's versions are for the paper's range of move_sd_deg).
inline double sd_from_kappa(double kappa) {
    return std::sqrt(-2.0 * std::log(bessel_ratio(kappa))) / kDeg;
}
inline double log_kappa_from_sd(double sd_deg) {
    const double sd_rad = sd_deg * kDeg;
    const double target = std::exp(-0.5 * sd_rad * sd_rad);   // I1 / I0, which rises with kappa
    double lo = std::log(1e-300), hi = std::log(1e8);
    for (int it = 0; it < 200 && hi - lo > 1e-15 * (1.0 + std::fabs(lo)); ++it) {
        const double mid = 0.5 * (lo + hi);
        if (bessel_ratio(std::exp(mid)) < target) lo = mid; else hi = mid;
    }
    return 0.5 * (lo + hi);
}

// Likelihood evaluations made so far, by all threads (each is one pass over a
// participant's responses). Only for timing reports: nothing reads it back.
inline std::atomic<long long> g_evaluations{0};

inline double wrap(double d) {   // into [-180, 180), like Python's (d + 180) % 360 - 180
    return d - 360.0 * std::floor((d + 180.0) * (1.0 / 360.0));
}

// Sums over one block's responses: log likelihood, gradient and the upper
// triangle of the Hessian, in the fit's coordinates
// (move weights, aim weights, log kappa, share logit, log ratio, distance power).
struct Sums {
    double f;
    double g[kP];
    double h[kP][kP];
};

struct Workspace {
    const double* x = nullptr;         // [n][K] move columns
    const double* u = nullptr;         // [n][A] aim terms: column * (anchor - ideal), degrees
    const double* d0 = nullptr;        // [n] next paddle location minus ideal, degrees
    const double* e0 = nullptr;        // [n] ideal minus old paddle location, degrees
    const double* log_stay = nullptr;  // [n]
    int n = 0, K = 0, A = 0, n_blocks = 0, m = 0;
    bool wide = false, distance = false;
    std::vector<Sums> pieces;

    void prepare(const double* x_, const double* u_, const double* d0_, const double* e0_, const double* log_stay_,
                 int n_blocks_, int m_, int K_, int A_, int scatter, int n_sets) {
        x = x_; u = u_; d0 = d0_; e0 = e0_; log_stay = log_stay_;
        n_blocks = n_blocks_; m = m_; K = K_; A = A_;
        n = n_blocks * m;
        wide = (scatter & 1) != 0;
        distance = (scatter & 2) != 0;
        if ((int)pieces.size() < n_sets * n_blocks) pieces.resize((size_t)n_sets * n_blocks);
    }
};

// One von Mises component: its log density per degree at delta degrees from the
// aim, and derivatives with respect to delta (degrees) and to log kappa. The
// concentration is exp(log kappa) kept within [kKappaMin, kKappaMax]; outside
// that range the derivatives with respect to log kappa are zero.
struct Component {
    double v, d, l, dd, dl, ll;
};

struct KappaTerms {      // everything about one concentration that does not depend on the response
    double kappa, c0, omr, curve;
    bool inside;
};

// log(I0(kappa) exp(-kappa)) and 1 - I1(kappa)/I0(kappa) as functions of log kappa
// over the allowed range, by cubic Hermite interpolation between exact values and
// exact slopes at kNodes points (error below 1e-12). With the distance rule the
// concentration differs from response to response, and the series in bessel()
// would be most of the cost of an evaluation.
struct BesselTable {
    static constexpr int kNodes = 4097;
    double lo, hi, step, inv_step;
    std::vector<double> rows;      // per node: log_i0e, its slope, 1 - ratio, its slope (per unit of log kappa)
    BesselTable() : lo(std::log(kKappaMin)), hi(std::log(kKappaMax)), rows((size_t)kNodes * 4) {
        step = (hi - lo) / (kNodes - 1);
        inv_step = 1.0 / step;
        for (int i = 0; i < kNodes; ++i) {
            const double kappa = std::exp(lo + i * step);
            const response_detail::Bessel b = bessel(kappa);
            const double ratio = 1.0 - b.one_minus_ratio;
            double* r = rows.data() + (size_t)i * 4;
            r[0] = b.log_i0e;
            r[1] = -kappa * b.one_minus_ratio;                              // d log_i0e / d log kappa
            r[2] = b.one_minus_ratio;
            r[3] = -kappa * (1.0 - ratio / kappa - ratio * ratio);          // d (1 - ratio) / d log kappa
        }
    }
};
inline const BesselTable& bessel_table() {
    static const BesselTable table;
    return table;
}

// known_kappa: exp(log_kappa) if the caller already has it (0 if not); used when within the limits.
inline KappaTerms kappa_terms(double log_kappa, double known_kappa = 0.0) {
    const BesselTable& tb = bessel_table();
    KappaTerms k;
    k.inside = log_kappa >= tb.lo && log_kappa <= tb.hi;
    const double lk = log_kappa < tb.lo ? tb.lo : log_kappa > tb.hi ? tb.hi : log_kappa;
    k.kappa = k.inside && known_kappa > 0 ? known_kappa : std::exp(lk);
    double pos = (lk - tb.lo) * tb.inv_step;
    int i = (int)pos;
    if (i > BesselTable::kNodes - 2) i = BesselTable::kNodes - 2;
    const double t = pos - i, t2 = t * t, t3 = t2 * t;
    const double h00 = 2.0 * t3 - 3.0 * t2 + 1.0, h10 = (t3 - 2.0 * t2 + t) * tb.step;
    const double h01 = 3.0 * t2 - 2.0 * t3, h11 = (t3 - t2) * tb.step;
    const double* r = tb.rows.data() + (size_t)i * 4;
    k.c0 = -(h00 * r[0] + h10 * r[1] + h01 * r[4] + h11 * r[5]) - kLog360;
    k.omr = h00 * r[2] + h10 * r[3] + h01 * r[6] + h11 * r[7];   // 1 - I1/I0
    const double ratio = 1.0 - k.omr;
    k.curve = k.kappa * k.kappa * (1.0 - ratio / k.kappa - ratio * ratio);   // kappa^2 d(I1/I0)/d kappa
    return k;
}
inline Component component(const KappaTerms& k, double cm1, double sn, double cs) {
    Component c;
    c.v = k.kappa * cm1 + k.c0;
    c.d = -k.kappa * sn * kDeg;
    c.dd = -k.kappa * cs * kDeg * kDeg;
    if (k.inside) {
        c.l = k.kappa * (cm1 + k.omr);
        c.ll = c.l - k.curve;
        c.dl = c.d;
    } else {
        c.l = c.ll = c.dl = 0.0;
    }
    return c;
}

// The log likelihood at v, summed per block into out[0..n_blocks), with the
// gradient and Hessian too when derivatives is true. With no_wide the wide
// component is left out whatever the share says (a single width). Blocks whose
// entry in `only` is 0 are skipped and their sums left as they were (null: every block).
inline void evaluate(const Workspace& w, const double* v, Sums* out, bool derivatives, bool no_wide = false,
                     double* per_response = nullptr, const unsigned char* only = nullptr) {
    const int K = w.K, A = w.A, m = w.m, P = K + A + 4;
    g_evaluations.fetch_add(1, std::memory_order_relaxed);
    const double* weights = v;
    const double* theta = v + K;
    const double lk0 = v[K + A], share_logit = v[K + A + 1], log_ratio = v[K + A + 2];
    const double power = w.distance ? v[K + A + 3] : 0.0;
    const bool wide = w.wide && !no_wide;
    const double span = 1.0 - 2.0 * kMoveFloor;
    // Share of wide landings and the logs of it and of its complement.
    double q = 0.0, log_q = 0.0, log_1mq = 0.0;
    if (wide) {
        const double e = std::exp(-std::fabs(share_logit));
        const double big = 1.0 / (1.0 + e), small = e * big;
        q = share_logit >= 0 ? big : small;
        log_q = share_logit >= 0 ? -std::log1p(e) : share_logit - std::log1p(e);
        log_1mq = share_logit >= 0 ? -share_logit - std::log1p(e) : -std::log1p(e);
    }
    // Without the distance rule both concentrations are the same for every response.
    KappaTerms kn_fixed = kappa_terms(lk0), kw_fixed = kn_fixed;
    if (wide) kw_fixed = kappa_terms(lk0 - log_ratio);
    const double shrink = wide ? std::exp(-log_ratio) : 1.0;    // kappa wide / kappa narrow

    for (int blk = 0; blk < w.n_blocks; ++blk) {
        if (only && !only[blk]) continue;
        Sums& s = out[blk];
        double f = 0.0;
        double g[kP];
        double h[kP][kP];
        if (derivatives) {
            for (int j = 0; j < P; ++j) {
                g[j] = 0.0;
                for (int l = j; l < P; ++l) h[j][l] = 0.0;
            }
        }
        for (int i = blk * m; i < (blk + 1) * m; ++i) {
            const double* xi = w.x + (size_t)i * K;
            const double* ui = w.u + (size_t)i * A;
            double z = 0.0, t = 0.0;
            for (int k = 0; k < K; ++k) z += weights[k] * xi[k];
            for (int j = 0; j < A; ++j) t += theta[j] * ui[j];
            // Chance of moving p, of staying qs, and dp/dz.
            const double ez = std::exp(-std::fabs(z));
            const double big = 1.0 / (1.0 + ez), small = ez * big;
            const double p = kMoveFloor + span * (z >= 0 ? big : small);
            const double qs = kMoveFloor + span * (z >= 0 ? small : big);
            const double dp = span * big * small;
            // Where the landing is relative to the aim, and how far the move has to go.
            const double delta = wrap(w.d0[i] - t);
            const double cs = std::cos(delta * kDeg), sn = std::sin(delta * kDeg);
            const double cm1 = cs - 1.0;
            double ell = 0.0, ell_t = 0.0, reach = kDistanceScale;
            KappaTerms kn = kn_fixed, kw = kw_fixed;
            if (w.distance) {
                const double gap = wrap(w.e0[i] + t);
                const double dist = std::fabs(gap);
                reach = kDistanceScale + dist;
                ell = std::log(reach * (1.0 / kDistanceScale));    // log(1 + dist / scale)
                ell_t = gap > 0 ? 1.0 / reach : gap < 0 ? -1.0 / reach : 0.0;
                const double lk = lk0 - 2.0 * power * ell;
                kn = kappa_terms(lk);
                if (wide) kw = kappa_terms(lk - log_ratio, kn.inside ? kn.kappa * shrink : 0.0);
            }
            const Component cn = component(kn, cm1, sn, cs);
            // H = log density of the landing; its gradient and Hessian in (delta, log kappa, share logit, log ratio).
            double H, Hg[4] = {0, 0, 0, 0}, Hh[4][4] = {{0}};
            if (wide) {
                const Component cw = component(kw, cm1, sn, cs);
                const double n1 = log_1mq + cn.v, w1 = log_q + cw.v;
                const double top = n1 > w1 ? n1 : w1, e = std::exp(-std::fabs(n1 - w1));
                H = top + std::log(1.0 + e);
                const double om = w1 >= n1 ? 1.0 / (1.0 + e) : e / (1.0 + e);   // chance the landing was a wide one
                if (derivatives) {
                    const double gn[4] = {cn.d, cn.l, -q, 0.0};
                    const double gw[4] = {cw.d, cw.l, 1.0 - q, -cw.l};
                    double dd[4];
                    for (int a = 0; a < 4; ++a) {
                        dd[a] = gw[a] - gn[a];
                        Hg[a] = gn[a] + om * dd[a];
                    }
                    const double mix = om * (1.0 - om);
                    for (int a = 0; a < 4; ++a)
                        for (int b = a; b < 4; ++b) Hh[a][b] = mix * dd[a] * dd[b];
                    Hh[0][0] += (1.0 - om) * cn.dd + om * cw.dd;
                    Hh[0][1] += (1.0 - om) * cn.dl + om * cw.dl;
                    Hh[1][1] += (1.0 - om) * cn.ll + om * cw.ll;
                    Hh[2][2] += -q * (1.0 - q);
                    Hh[0][3] += -om * cw.dl;
                    Hh[1][3] += -om * cw.ll;
                    Hh[3][3] += om * cw.ll;
                }
            } else {
                H = cn.v;
                if (derivatives) {
                    Hg[0] = cn.d;
                    Hg[1] = cn.l;
                    Hh[0][0] = cn.dd;
                    Hh[0][1] = cn.dl;
                    Hh[1][1] = cn.ll;
                }
            }
            // The response: a move (chance p, landing density exp(H)) or a stay.
            const double a_ = std::log(p) + H, b_ = std::log(qs) + w.log_stay[i];
            const double top = a_ > b_ ? a_ : b_, e2 = std::exp(-std::fabs(a_ - b_));
            const double ll = top + std::log(1.0 + e2);
            f += ll;
            if (per_response) per_response[i] = ll;
            if (!derivatives) continue;
            const double rm = a_ >= b_ ? 1.0 / (1.0 + e2) : e2 / (1.0 + e2);   // chance the response was a move
            const double rr = rm * (1.0 - rm);
            // Local variables: 0 z, 1 t, 2 log kappa, 3 share logit, 4 log ratio, 5 distance power.
            // First the landing density's derivatives in (t, log kappa, share logit, log ratio, power):
            // delta = d0 - t;  log kappa(response) = lk0 - 2 power ell(t).
            const double lk_t = -2.0 * power * ell_t, lk_s = -2.0 * ell;
            // From (delta, lk, share, ratio) to (t, lk0, share, ratio, power): d delta/dt = -1,
            // d lk/dt = lk_t, d lk/d lk0 = 1, d lk/d power = lk_s; the rest is the identity.
            const double hdl = Hh[0][1], hll = Hh[1][1], hls = Hh[1][2], hlr = Hh[1][3];
            double Gg[5], Gh[5][5];
            Gg[0] = lk_t * Hg[1] - Hg[0];
            Gg[1] = Hg[1];
            Gg[2] = Hg[2];
            Gg[3] = Hg[3];
            Gg[4] = lk_s * Hg[1];
            Gh[0][1] = lk_t * hll - hdl;
            Gh[0][0] = Hh[0][0] - lk_t * hdl + lk_t * Gh[0][1];
            Gh[0][2] = lk_t * hls - Hh[0][2];
            Gh[0][3] = lk_t * hlr - Hh[0][3];
            Gh[0][4] = lk_s * Gh[0][1];
            Gh[1][1] = hll;
            Gh[1][2] = hls;
            Gh[1][3] = hlr;
            Gh[1][4] = lk_s * hll;
            Gh[2][2] = Hh[2][2];
            Gh[2][3] = Hh[2][3];
            Gh[2][4] = lk_s * hls;
            Gh[3][3] = Hh[3][3];
            Gh[3][4] = lk_s * hlr;
            Gh[4][4] = lk_s * lk_s * hll;
            // Second derivatives of lk itself: d2/dt2 = 2 power / reach^2, d2/dt dpower = -2 ell_t.
            if (w.distance) {
                Gh[0][0] += Hg[1] * (ell_t != 0.0 ? 2.0 * power / (reach * reach) : 0.0);
                Gh[0][4] += Hg[1] * (-2.0 * ell_t);
            }
            // Now the response's own derivatives in the six local variables.
            double lg[6], lh[6][6];
            const double lift = rm / p - (1.0 - rm) / qs;
            lg[0] = dp * lift;
            for (int c = 0; c < 5; ++c) lg[1 + c] = rm * Gg[c];
            const double p2 = dp * (qs - p) / span;                     // d2p/dz2
            const double az = dp / p, bz = -dp / qs, diffz = az - bz;
            lh[0][0] = rm * (p2 / p - az * az) + (1.0 - rm) * (-p2 / qs - bz * bz) + rr * diffz * diffz;
            for (int c = 0; c < 5; ++c) lh[0][1 + c] = rr * diffz * Gg[c];
            for (int c = 0; c < 5; ++c)
                for (int e = c; e < 5; ++e) lh[1 + c][1 + e] = rm * Gh[c][e] + rr * Gg[c] * Gg[e];
            // Into the fit's coordinates.
            for (int j = 0; j < K; ++j) {
                const double xj = xi[j];
                if (xj == 0.0) continue;
                g[j] += lg[0] * xj;
                const double hx = lh[0][0] * xj;
                for (int l = j; l < K; ++l) h[j][l] += hx * xi[l];
                const double hu = lh[0][1] * xj;
                for (int l = 0; l < A; ++l) h[j][K + l] += hu * ui[l];
                for (int c = 0; c < 4; ++c) h[j][K + A + c] += lh[0][2 + c] * xj;
            }
            for (int j = 0; j < A; ++j) {
                const double uj = ui[j];
                if (uj == 0.0) continue;
                g[K + j] += lg[1] * uj;
                const double hu = lh[1][1] * uj;
                for (int l = j; l < A; ++l) h[K + j][K + l] += hu * ui[l];
                for (int c = 0; c < 4; ++c) h[K + j][K + A + c] += lh[1][2 + c] * uj;
            }
            for (int c = 0; c < 4; ++c) {
                g[K + A + c] += lg[2 + c];
                for (int e = c; e < 4; ++e) h[K + A + c][K + A + e] += lh[2 + c][2 + e];
            }
        }
        s.f = f;
        if (derivatives) {
            for (int j = 0; j < P; ++j) {
                s.g[j] = g[j];
                for (int l = j; l < P; ++l) s.h[j][l] = h[j][l];
            }
        }
    }
}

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
    const Workspace* w;
    const unsigned char* use;      // [n_blocks] blocks whose responses are fitted
    int P, K;                      // all coordinates; move weights come first
    double lo[kP], hi[kP];
    bool frozen[kP];               // left where they are
    double center[kP];             // the penalty pulls move weights toward these
    double max_step[kP];           // longest Newton step in each coordinate
    bool no_wide = false;
};

inline double penalty(const Problem& pr, const double* x) {
    double s = 0.0;
    for (int j = 0; j < pr.K; ++j) s += (x[j] - pr.center[j]) * (x[j] - pr.center[j]);
    return kRidge * s;
}

// Newton step within the box, as in columns.hpp (see the comments there).
inline double newton_step(const Problem& pr, const Sums& s, const double* x, double* step) {
    const int P = pr.P;
    double g[kP];
    bool movable[kP];
    int n_movable = 0;
    for (int j = 0; j < P; ++j) {
        g[j] = s.g[j];
        if (j < pr.K) g[j] -= 2.0 * kRidge * (x[j] - pr.center[j]);
        step[j] = 0.0;
        movable[j] = !pr.frozen[j] && !(x[j] <= pr.lo[j] && g[j] < 0) && !(x[j] >= pr.hi[j] && g[j] > 0);
        n_movable += movable[j];
    }
    if (n_movable == 0) return 0.0;
    auto hess = [&](int j, int l) {
        double v = j <= l ? s.h[j][l] : s.h[l][j];
        if (j == l && j < pr.K) v -= 2.0 * kRidge;
        return v;
    };
    // The coordinates have very different scales (an aim weight multiplies tens of
    // degrees), so the damping is applied relative to each one's own curvature.
    double scale[kP];
    double largest = 0.0;
    for (int j = 0; j < P; ++j) {
        scale[j] = std::fabs(hess(j, j));
        if (movable[j] && scale[j] > largest) largest = scale[j];
    }
    if (!(largest > 0)) largest = 1.0;
    for (int j = 0; j < P; ++j)
        if (!(scale[j] > 1e-12 * largest)) scale[j] = 1e-12 * largest;
    double mu = 0.0;
    double L[kP][kP];
    double sol[kP], delta[kP];
    bool pinned[kP];
    int idx[kP];
    for (int attempt = 0; attempt < 80; ++attempt, mu = mu == 0.0 ? 1e-6 : mu * 4.0) {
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
                    if (q == r) v += mu * scale[idx[q]];
                    for (int c = 0; c < r; ++c) v -= L[q][c] * L[r][c];
                    if (q == r) {
                        if (!(v > 1e-13 * scale[idx[q]])) { ok = false; break; }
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
            if (std::fabs(delta[j]) > pr.max_step[j]) too_long = true;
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

// Climb from x; see columns.hpp's maximize. Only the blocks in pr.use are
// evaluated. `pieces` must hold their evaluation at x with derivatives when
// have_pieces is true; on return it holds their evaluation at the final x (the
// derivatives too unless the last step was a small one).
inline double maximize(const Problem& pr, double* x, Sums* pieces, Sums* trial, bool have_pieces,
                       int max_iter = kMaxIter, bool* cut_short = nullptr) {
    const Workspace& w = *pr.w;
    const int P = pr.P, K = pr.K;
    Sums total;
    if (!have_pieces) evaluate(w, x, pieces, true, pr.no_wide, nullptr, pr.use);
    gather(pieces, pr.use, w.n_blocks, P, total, true);
    double f = total.f - penalty(pr, x);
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
        for (int j = 0; j < P; ++j) longest = std::fmax(longest, std::fabs(step[j]) / pr.max_step[j]);
        const bool last = !runners && gain < kLastStepGain && longest < kLastStepSize;
        bool accepted = false;
        double t = 1.0;
        for (int attempt = 0; attempt < 12 && !accepted; ++attempt) {
            const bool jumping = runners && attempt == 0;
            if (!jumping)
                for (int j = 0; j < P; ++j) cand[j] = x[j] + t * step[j];
            evaluate(w, cand, trial, !last, pr.no_wide, nullptr, pr.use);
            Sums trial_total;
            gather(trial, pr.use, w.n_blocks, P, trial_total, !last);
            const double f_cand = trial_total.f - penalty(pr, cand);
            bool good = f_cand > f || (last && f_cand >= f - 1e-12 * std::fabs(f));
            if (jumping) {
                for (int j = 0; j < K; ++j) {
                    if (!runner[j]) continue;
                    const double slope = trial_total.g[j] - 2.0 * kRidge * (cand[j] - pr.center[j]);
                    if (slope * cand[j] < 0) good = false;
                    no_jump[j] = true;
                }
            }
            if (good) {
                for (int j = 0; j < P; ++j) x[j] = cand[j];
                for (int blk = 0; blk < w.n_blocks; ++blk)
                    if (pr.use[blk]) std::memcpy(pieces + blk, trial + blk, sizeof(Sums));
                total = trial_total;
                f = f_cand;
                accepted = true;
            } else if (!jumping) {
                t *= 0.5;
            }
        }
        if (!accepted || last) break;
    }
    return f;
}

// Bounds, step caps and the scatter's frozen coordinates for a problem.
// aim_bounds: [A][2] lower and upper bound of each aim weight.
inline void set_box(Problem& pr, int K, int A, int scatter, const double* aim_bounds) {
    pr.K = K;
    pr.P = K + A + 4;
    for (int k = 0; k < K; ++k) {
        pr.lo[k] = -kWeightBound;
        pr.hi[k] = kWeightBound;
        pr.max_step[k] = 5.0;
        pr.frozen[k] = false;
        pr.center[k] = 0.0;
    }
    for (int j = 0; j < A; ++j) {
        pr.lo[K + j] = aim_bounds[2 * j];
        pr.hi[K + j] = aim_bounds[2 * j + 1];
        pr.max_step[K + j] = 0.5;
        pr.frozen[K + j] = false;
        pr.center[K + j] = 0.0;
    }
    const int c = K + A;
    pr.lo[c] = std::log(kKappaMin);        pr.hi[c] = std::log(kKappaMax);       pr.max_step[c] = 1.5;
    pr.lo[c + 1] = kShareLogitLo;          pr.hi[c + 1] = kShareLogitHi;         pr.max_step[c + 1] = 2.0;
    pr.lo[c + 2] = kLogRatioLo;            pr.hi[c + 2] = kLogRatioHi;           pr.max_step[c + 2] = 1.5;
    pr.lo[c + 3] = kDistancePowerLo;       pr.hi[c + 3] = kDistancePowerHi;      pr.max_step[c + 3] = 0.5;
    pr.frozen[c] = false;
    pr.frozen[c + 1] = pr.frozen[c + 2] = (scatter & 1) == 0;
    pr.frozen[c + 3] = (scatter & 2) == 0;
    for (int j = c; j < c + 4; ++j) pr.center[j] = 0.0;
    pr.no_wide = false;
}

// Readable parameters (move weights, aim weights, then the scatter's:
// move_sd_deg, [wide_share, wide_sd_deg], [distance_power]) to the fit's
// coordinates. A move_sd_deg, wide_share or wide_sd_deg of 0 or less means
// "not given" and takes the default.
inline void to_coordinates(const double* params, int K, int A, int scatter, double* v) {
    for (int j = 0; j < K + A; ++j) v[j] = params[j];
    const double* sc = params + K + A;
    const int c = K + A;
    v[c] = log_kappa_from_sd(sc[0] > 0 ? sc[0] : kDefaultMoveSd);
    v[c + 1] = kDefaultShareLogit;
    v[c + 2] = kDefaultLogRatio;
    v[c + 3] = 0.0;
    int at = 1;
    if (scatter & 1) {
        if (sc[at] > 0 && sc[at] < 1) v[c + 1] = std::log(sc[at] / (1.0 - sc[at]));
        if (sc[at + 1] > 0) v[c + 2] = v[c] - log_kappa_from_sd(sc[at + 1]);
        at += 2;
    }
    if (scatter & 2) v[c + 3] = sc[at];
}

inline void from_coordinates(const double* v, int K, int A, int scatter, bool no_wide, double* params) {
    for (int j = 0; j < K + A; ++j) params[j] = v[j];
    for (int k = 0; k < K; ++k) params[k] = columns_detail::weight_out(v[k]);
    double* sc = params + K + A;
    const int c = K + A;
    sc[0] = sd_from_kappa(std::exp(v[c]));
    int at = 1;
    if (scatter & 1) {
        sc[at] = no_wide ? 0.0 : 1.0 / (1.0 + std::exp(-v[c + 1]));
        sc[at + 1] = no_wide ? sc[0] : sd_from_kappa(std::exp(v[c] - v[c + 2]));
        at += 2;
    }
    if (scatter & 2) sc[at] = v[c + 3];
}

inline void clip_to_box(const Problem& pr, double* v) {
    for (int j = 0; j < pr.P; ++j) v[j] = v[j] < pr.lo[j] ? pr.lo[j] : v[j] > pr.hi[j] ? pr.hi[j] : v[j];
}

}  // namespace landing_detail

// Summed log density of n responses under readable parameters (see the top of
// the file). x: [n][K] move columns; u: [n][A] aim terms; d0: next paddle
// location minus ideal; e0: ideal minus old paddle location; all in degrees.
// A wide_share of exactly 0 means no wide component.
inline double location_loglik_landing(const double* x, const double* u, const double* d0, const double* e0,
                                      const double* log_stay, int n, int n_columns, int n_aim, int scatter,
                                      const double* params, double* per_response = nullptr) {
    using namespace landing_detail;
    thread_local Workspace w;
    w.prepare(x, u, d0, e0, log_stay, 1, n, n_columns, n_aim, scatter, 1);
    double v[kP];
    to_coordinates(params, n_columns, n_aim, scatter, v);
    const bool no_wide = (scatter & 1) && params[n_columns + n_aim + 1] == 0.0;
    evaluate(w, v, w.pieces.data(), false, no_wide, per_response);
    return w.pieces[0].f;
}

// One fit of the given responses from one starting point, for tests and checks.
// start and out_params are readable parameters; aim_bounds is [n_aim][2].
// Returns the log likelihood.
inline double fit_landing(const double* x, const double* u, const double* d0, const double* e0,
                          const double* log_stay, int n, int n_columns, int n_aim, int scatter,
                          const double* aim_bounds, const double* start, double* out_params) {
    using namespace landing_detail;
    thread_local Workspace w;
    w.prepare(x, u, d0, e0, log_stay, 1, n, n_columns, n_aim, scatter, 2);
    const unsigned char use = 1;
    Problem pr;
    pr.w = &w;
    pr.use = &use;
    set_box(pr, n_columns, n_aim, scatter, aim_bounds);
    double v[kP];
    to_coordinates(start, n_columns, n_aim, scatter, v);
    for (int k = 0; k < n_columns; ++k) {
        pr.center[k] = start[k];
        bool any = false;
        for (int i = 0; i < n && !any; ++i) any = x[(size_t)i * n_columns + k] != 0.0;
        pr.frozen[k] = !any;
    }
    for (int j = 0; j < n_aim; ++j) {
        bool any = false;
        for (int i = 0; i < n && !any; ++i) any = u[(size_t)i * n_aim + j] != 0.0;
        pr.frozen[n_columns + j] = !any;
    }
    clip_to_box(pr, v);
    Sums* pieces = w.pieces.data();
    const double f = maximize(pr, v, pieces, pieces + 1, false);
    from_coordinates(v, n_columns, n_aim, scatter, false, out_params);
    return f + penalty(pr, v);
}

// Cross-validation over blocks for one participant and one learner setting.
//
// x, u, d0, e0, log_stay: n_blocks * m rows, block after block (see
// location_loglik_landing). Fold f holds out the blocks with block % n_folds == f.
//
// starts: [n_folds][n_starts][Q] readable parameters, Q = landing_param_count.
// Each fold is fitted from every one of its starts and the best fit is kept: the
// likelihood has more than one peak (the two widths can trade places, and the aim
// can settle in more than one way), and which peak is highest differs by fold.
//
// floors: nullptr, or [n_folds][Q]: a point each fold's fit must not end below
// (skipped for a fold whose floor has move_sd_deg <= 0). A floor whose wide_share
// is 0 has a single width, so one with all aim weights 0 and distance_power 0
// besides is exactly the column model with the same weights and move_sd_deg.
// If no start ends above the floor, the fold is fitted from the floor instead
// (with a single width if the floor has one; wide_share is then reported as 0).
//
// A move weight whose column is zero on every training response, and an aim
// weight whose term is, stays at its value in the fold's first start.
// Outputs per fold: train_ll, heldout_ll, and Q readable parameters.
inline void fit_folds_landing(const double* x, const double* u, const double* d0, const double* e0,
                              const double* log_stay, int n_blocks, int m, int n_folds,
                              int n_columns, int n_aim, int scatter, const double* aim_bounds,
                              const double* starts, int n_starts, const double* floors,
                              double* train_ll, double* heldout_ll, double* params) {
    using namespace landing_detail;
    const int K = n_columns, A = n_aim, P = K + A + 4, Q = landing_param_count(K, A, scatter);
    thread_local Workspace w;
    w.prepare(x, u, d0, e0, log_stay, n_blocks, m, K, A, scatter, 3);
    Sums* best_pieces = w.pieces.data();
    Sums* cur = best_pieces + n_blocks;
    Sums* trial = cur + n_blocks;

    // Which move columns and aim terms are switched on anywhere in each block.
    thread_local std::vector<unsigned char> flags;
    const int per_block = kMaxColumns + kMaxAim + 2;
    if ((int)flags.size() < n_blocks * per_block) flags.resize((size_t)n_blocks * per_block);
    unsigned char* on = flags.data();                       // [n_blocks][kMaxColumns + kMaxAim]
    unsigned char* use_block = on + (size_t)n_blocks * (kMaxColumns + kMaxAim);
    unsigned char* held_block = use_block + n_blocks;
    for (int blk = 0; blk < n_blocks; ++blk) {
        unsigned char* row = on + (size_t)blk * (kMaxColumns + kMaxAim);
        for (int k = 0; k < K; ++k) {
            bool any = false;
            for (int i = blk * m; i < (blk + 1) * m && !any; ++i) any = x[(size_t)i * K + k] != 0.0;
            row[k] = any;
        }
        for (int j = 0; j < A; ++j) {
            bool any = false;
            for (int i = blk * m; i < (blk + 1) * m && !any; ++i) any = u[(size_t)i * A + j] != 0.0;
            row[kMaxColumns + j] = any;
        }
    }

    Problem pr;
    pr.w = &w;
    pr.use = use_block;
    set_box(pr, K, A, scatter, aim_bounds);
    const bool scatter_frozen[4] = {pr.frozen[K + A], pr.frozen[K + A + 1], pr.frozen[K + A + 2], pr.frozen[K + A + 3]};

    for (int f = 0; f < n_folds; ++f) {
        const double* fold_starts = starts + (size_t)f * n_starts * Q;
        for (int blk = 0; blk < n_blocks; ++blk) use_block[blk] = (blk % n_folds) != f;
        for (int j = 0; j < K + A; ++j) {
            const int col = j < K ? j : kMaxColumns + (j - K);
            bool any = false;
            for (int blk = 0; blk < n_blocks && !any; ++blk)
                any = use_block[blk] && on[(size_t)blk * (kMaxColumns + kMaxAim) + col];
            pr.frozen[j] = !any;
            pr.center[j] = fold_starts[j];
        }
        double first[kP];
        to_coordinates(fold_starts, K, A, scatter, first);
        clip_to_box(pr, first);

        double best = 0.0, v[kP];
        bool have = false, no_wide = false;
        for (int i = 0; i < n_starts; ++i) {
            double s[kP];
            to_coordinates(fold_starts + (size_t)i * Q, K, A, scatter, s);
            clip_to_box(pr, s);
            for (int j = 0; j < K + A; ++j)
                if (pr.frozen[j]) s[j] = first[j];
            const double value = maximize(pr, s, cur, trial, false);
            if (!have || value > best) {
                have = true;
                best = value;
                for (int j = 0; j < P; ++j) v[j] = s[j];
                Sums* t = best_pieces; best_pieces = cur; cur = t;
            }
        }
        const double* floor = floors ? floors + (size_t)f * Q : nullptr;
        if (floor && floor[K + A] > 0) {
            double s[kP];
            to_coordinates(floor, K, A, scatter, s);
            clip_to_box(pr, s);
            const bool single = (scatter & 1) && !(floor[K + A + 1] > 0);
            evaluate(w, s, cur, false, single, nullptr, use_block);
            Sums at_floor;
            gather(cur, use_block, n_blocks, P, at_floor, false);
            if (!have || at_floor.f - penalty(pr, s) > best + 1e-9) {
                if (single) pr.no_wide = pr.frozen[K + A + 1] = pr.frozen[K + A + 2] = true;
                best = maximize(pr, s, cur, trial, false);
                pr.no_wide = false;
                pr.frozen[K + A + 1] = scatter_frozen[1];
                pr.frozen[K + A + 2] = scatter_frozen[2];
                have = true;
                no_wide = single;
                for (int j = 0; j < P; ++j) v[j] = s[j];
                Sums* t = best_pieces; best_pieces = cur; cur = t;
            }
        }
        for (int blk = 0; blk < n_blocks; ++blk) held_block[blk] = !use_block[blk];
        evaluate(w, v, best_pieces, false, no_wide, nullptr, held_block);
        double train = 0.0, heldout = 0.0;
        for (int blk = 0; blk < n_blocks; ++blk) (use_block[blk] ? train : heldout) += best_pieces[blk].f;
        train_ll[f] = train;
        heldout_ll[f] = heldout;
        from_coordinates(v, K, A, scatter, no_wide, params + (size_t)f * Q);
    }
}

inline long long landing_evaluations(bool reset) {
    return reset ? landing_detail::g_evaluations.exchange(0) : landing_detail::g_evaluations.load();
}

}  // namespace em
