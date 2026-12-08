// Fast learner shared by the models. Must match reference.ideal_paddle.
//
// The belief over (mean, SD, volatility) is kept on the same grid as the
// reference: 360 means x 2 SDs x 2 volatilities. The two SD levels and the two
// volatility levels are set with set_model(); the default is the paper's main
// random-walk model (10 and 30 for both). Giving both SD levels the same value
// and both volatility levels the same value gives a model with one fixed noise
// SD and one fixed drift SD, such as the paper's constant-noise model. Per trial:
//   1. Multiply the prior by the beam's likelihood raised to beta and normalize.
//      Each trial carries a condition code (for example 0 = missed, 1 = caught),
//      and beta is that condition's evidence multiplier.
//      With the beam at x = whole + frac degrees and a mean k whole degrees
//      away, exp(c (k + frac)^2) = exp(c k^2) * exp(c frac^2) * exp(2 c frac)^k:
//      a table per beta, two exps, and a running product, instead of 720 exps.
//   2. Predict: switch SD and volatility, then step the mean. The mean step is
//      a circular convolution, done as a product in the Fourier domain.
//   3. Pick the reward-maximizing paddle. Expected reward U at whole degrees is
//      one more circular convolution per width (same Fourier pass). It rules
//      out almost every 0.1-degree location; the few that remain are evaluated
//      exactly by direct sums, as the reference does.
//
// Step 3's pruning is rigorous. Each belief channel's prior is its previous
// posterior smoothed by that channel's mean-step kernel, so U is a sum, over
// channels, of the previous posterior convolved with a fixed smooth function
// (kernel * reward). |U''| is therefore at most the channels' probability
// masses times the largest second derivative of each of those functions, which
// Tables works out once (ubound). Inside a 1-degree cell, U at a fraction d of
// the way through is at most the straight line between the two ends plus that
// bound * d * (1 - d) / 2. A location whose bound is below a reward that some
// other location is known to reach cannot be the maximum.
// Define EM_LEARNER_EXHAUSTIVE to evaluate every location instead (for testing).
//
// Single-level learners. When both SD levels are equal and both volatility
// levels are equal, the four belief channels are identical copies, so one
// channel over the 360 means is kept instead (the *1 methods). There,
// expected reward is only transformed back at every other whole degree, both
// widths in one complex transform that shares a SIMD pass with the prior's
// (fft360's irfft_with_icfft180); the odd degrees that matter are evaluated
// exactly, and the same bound prunes the 2-degree cells and then their halves.
//
// The Fourier predict step is accurate to about 1e-17 of the total probability,
// not to a relative precision. That is fine unless a beam lands where the prior
// is nearly zero (a huge surprise for a learner that believes noise is small).
// update() detects this from the size of the normalizing sum and redoes that
// trial's prior by direct summation, which keeps full relative precision.
// Known limit: the redone prior is built from the previous posterior, whose
// own far tails carry the same 1e-17 noise wherever that trial's likelihood
// did not crush them. With drift SDs of about 12 degrees or more (every model
// so far uses 15, or 10 together with 30) this has never changed an ideal
// location in tests against the reference; with narrower drift a few trials
// in ten thousand come out up to some degrees off.
//
// Confidence powers. A trial's condition can also carry a power: after the
// belief has been updated on the beam it is raised to that power and
// renormalized, before the predict step (reference.py's `powers`). A power
// above 1 sharpens the belief, below 1 flattens it. With every power equal to
// 1 the code above runs unchanged. Otherwise:
//   - Sharpening only (all powers >= 1) keeps the Fourier predict step. Raising
//     to a power of at least 1 can only shrink the 1e-17 noise in the tails
//     relative to the peak.
//   - Flattening does the opposite: a tail value t becomes t^power relative to
//     the peak, so with power 1/8 a true tail of 1e-40 becomes 1e-5 and Fourier
//     noise of 1e-17 would become 7e-3. So from the first trial up to the last
//     trial whose power is below 1, every prior value below POWER_TAU is
//     recomputed by direct summation of positive terms (exact_tails), which is
//     accurate to rounding in relative terms. Values of at least POWER_TAU
//     (1e-8) keep their Fourier value, whose absolute error of about 1e-17 is
//     then a relative error of about 1e-9. (Measured on 4 million trials: with
//     the threshold anywhere from 1e-10 up, no ideal location differs from
//     recomputing everything; at 1e-12 one does, and with no recomputation
//     at all 0.7% do, by up to 48 degrees.) By induction every prior value, and so
//     every posterior value, is relatively accurate on every such trial, which
//     is what any later flattening needs. This must start at the first trial,
//     not at the first flattening trial, because tail errors are carried from
//     one trial's posterior into the next trial's prior.
//
// Link with -framework Accelerate (vvexp, vvlog), or define EM_NO_ACCELERATE.
#pragma once

#include <cmath>
#include <cstdint>
#include <array>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>

#include "fft360.hpp"

#if defined(__aarch64__)
#include <arm_neon.h>
#define EM_HAVE_NEON 1
#endif

#if defined(__APPLE__) && !defined(EM_NO_ACCELERATE)
extern "C" void vvexp(double*, const double*, const int*);
extern "C" void vvlog(double*, const double*, const int*);
#define EM_HAVE_VVEXP 1
#endif

namespace em {
namespace detail {

constexpr int M = 360;                 // mean grid, 1 degree
constexpr int SPEC = 2 * fft360::NC;   // doubles per spectrum (re, im interleaved)
constexpr int FINE = 10;               // paddle locations per degree
constexpr int MAX_CONDITIONS = 8;      // distinct evidence multipliers a model may use
constexpr double WIDTH[2] = {60.0, 120.0};
constexpr double CATCH_REWARD[2] = {10.0, 5.0};
constexpr double MISS_REWARD = -10.0;
constexpr double P_CHANGE = 1.0 / 16.0;
// The likelihood tables are used while beta / SD^2 is at most this; above it the
// running product could overflow, and plain exps are used instead.
constexpr double MAX_TABLE_RATE = 0.64;
constexpr double PDF_MAX_THIRD = 0.55059;  // max |phi'''(z)|, at z^2 = 3 - sqrt(6), rounded up
constexpr double SLACK = 1e-9;             // covers rounding in the screening values
// If prior x likelihood sums to less than this, redo the prior exactly (see above).
constexpr double REPAIR_BELOW = 1e-5;
// Confidence powers: while flattening lies ahead, prior values below this are
// recomputed exactly (see the top of the file).
#ifndef EM_POWER_TAU
#define EM_POWER_TAU 1e-8
#endif
constexpr double POWER_TAU = EM_POWER_TAU;

// Python's (a - b + 180) % 360 - 180.
inline double circ_diff(double a, double b) {
    double r = std::fmod(a - b + 180.0, 360.0);
    if (r < 0) r += 360.0;
    return r - 180.0;
}

inline double normal_cdf(double x) { return 0.5 * std::erfc(-x * 0.70710678118654752440); }

// Expected reward of a paddle whose center is `rel` degrees from the mean.
// Same wrap-around cases as baseline_paper's _expected_reward_table.
inline double expected_reward(double rel, double sd, int w) {
    const double low = rel - WIDTH[w] / 2, high = rel + WIDTH[w] / 2;
    auto cdf = [sd](double x) { return normal_cdf(x / sd); };
    double p;
    if (low >= -180 && high <= 180) {
        p = cdf(high) - cdf(low);
    } else if (low < -180 && high <= 180) {
        p = (cdf(high) - cdf(-180)) + (cdf(180) - cdf(low + 360));
    } else {
        p = (cdf(high - 360) - cdf(-180)) + (cdf(180) - cdf(low));
    }
    return CATCH_REWARD[w] * p + MISS_REWARD * (1 - p);
}

// Second derivative of expected_reward with respect to rel.
inline double reward_curvature(double rel, double sd, int w) {
    double low = rel - WIDTH[w] / 2, high = rel + WIDTH[w] / 2;
    if (low < -180 && high <= 180) {
        low += 360;
    } else if (!(low >= -180 && high <= 180)) {
        high -= 360;
    }
    // Slope of the normal pdf with this SD.
    auto pdf_slope = [sd](double x) {
        const double z = x / sd;
        return -z * std::exp(-0.5 * z * z) / (sd * sd * 2.5066282746310002);
    };
    return (CATCH_REWARD[w] - MISS_REWARD) * (pdf_slope(high) - pdf_slope(low));
}

// Everything that depends on the SD and volatility levels but not on the data.
struct Tables {
    double sd[2], vol[2];
    // Added to the bound on |U''|. U'' jumps where a paddle edge passes the point
    // opposite a mean, by twice the pdf's slope there per edge; this covers it.
    double curve_slack;
    // Spectrum of the mean-step kernel for each volatility. Real, stored twice
    // per bin so it lines up with interleaved (re, im) data.
    alignas(64) double kernel_hat[2][SPEC];
    // The same kernels in space, reversed and repeated (like `fine` below), so
    // that the prior at mean n is the dot product post[0..359] . kernel_space[v][360 - n ...].
    // Three periods long, so exact_small() can start up to 374 entries in.
    alignas(64) double kernel_space[2][3 * M];
    // The kernel's smallest value (at 180 degrees): every prior is at least this everywhere.
    double kernel_floor[2];
    // Spectrum of the reward at whole-degree offsets, [sd][width], same layout.
    alignas(64) double reward_hat[2][2][SPEC];
    // Reward at location j + r/10 given mean m, [sd][width][r], stored reversed
    // and twice over so that the sum over m is the contiguous dot product
    // q[0..359] . fine[sd][width][r][360 - j ...].
    alignas(64) double fine[2][2][FINE][2 * M];
    // True when both SD levels are equal and both volatility levels are equal.
    bool single;
    // band[v]: spectrum bins 0 .. band[v] - 1 of the volatility-v kernel are kept.
    // When the kernel is a Gaussian that has died out long before +-180 degrees,
    // its spectrum is a Gaussian too, and bins where that is below 1e-20 of the
    // total (far under rounding) are set to exactly zero. A wider kernel is cut
    // off at +-180 degrees, which spreads its spectrum over every bin, so all
    // bins are kept.
    int band[2];
    // kernel_hat[0] * reward_hat[0][width]: the single-level path's reward spectra.
    alignas(64) double kernel_reward_hat[2][SPEC];
    // ubound[sd][vol][width]: an upper bound on |U''| per unit of probability
    // mass in that belief channel. U is that channel's previous posterior
    // convolved with (mean-step kernel * reward function); this is the largest
    // second derivative of that smoothed reward function, see smooth_bound().
    double ubound[2][2][2];

    Tables(double sd0, double sd1, double vol0, double vol1) : sd{sd0, sd1}, vol{vol0, vol1} {
        curve_slack = 1e-8;
        for (int a = 0; a < 2; ++a) {
            const double z = 180.0 / sd[a];
            const double slope = z * std::exp(-0.5 * z * z) / (sd[a] * sd[a] * 2.5066282746310002);
            const double jump = 4 * (CATCH_REWARD[0] - MISS_REWARD) * slope;
            curve_slack = curve_slack > 1e-8 + jump ? curve_slack : 1e-8 + jump;
        }
        const double two_pi = 6.283185307179586476925286766559;
        double cosine[M];
        for (int j = 0; j < M; ++j) cosine[j] = std::cos(two_pi * j / M);
        // Real DFT of the symmetric part of a length-360 sequence, by direct summation.
        auto real_spectrum = [&cosine](const double* x, double* out) {
            for (int k = 0; k < fft360::NC; ++k) {
                double acc = 0;
                for (int j = 0; j < M; ++j) acc += 0.5 * (x[j] + x[(M - j) % M]) * cosine[(k * j) % M];
                out[2 * k] = out[2 * k + 1] = acc;
            }
        };

        for (int v = 0; v < 2; ++v) {
            double kernel[M], total = 0;
            for (int j = 0; j < M; ++j) {
                const double z = circ_diff(j, 0) / vol[v];
                kernel[j] = std::exp(-0.5 * z * z) / (vol[v] * std::sqrt(two_pi));
                total += kernel[j];
            }
            for (int j = 0; j < M; ++j) kernel[j] /= total;
            real_spectrum(kernel, kernel_hat[v]);
            // exp(-(k * vol in radians)^2 / 2) < 1e-20 from k = 9.597 / (vol in radians) on.
            // The kernel's value at 180 degrees is below 1e-22 of its peak when vol < 17.8.
            const double cut = 9.597 / (vol[v] * two_pi / M);
            band[v] = (vol[v] < 17.5 && cut < fft360::NC - 1) ? (int)cut + 1 : fft360::NC;
            for (int i = 2 * band[v]; i < SPEC; ++i) kernel_hat[v][i] = 0.0;
            for (int u = 0; u < 3 * M; ++u) kernel_space[v][u] = kernel[(3 * M - u) % M];
            kernel_floor[v] = kernel[0];
            for (int j = 1; j < M; ++j) kernel_floor[v] = kernel[j] < kernel_floor[v] ? kernel[j] : kernel_floor[v];
        }

        for (int a = 0; a < 2; ++a) {
            for (int w = 0; w < 2; ++w) {
                // Offset e = (j - m) mod 360 between the paddle's whole degree and the mean.
                double by_offset[FINE][M];
                for (int r = 0; r < FINE; ++r)
                    for (int e = 0; e < M; ++e)
                        by_offset[r][e] = expected_reward(circ_diff((e * FINE + r) * 0.1, 0.0), sd[a], w);
                for (int r = 0; r < FINE; ++r)
                    for (int u = 0; u < 2 * M; ++u)
                        fine[a][w][r][u] = by_offset[r][(2 * M - u) % M];
                // The whole-degree kernel is symmetric up to rounding, so its spectrum
                // is real. It is only used to rule locations out.
                real_spectrum(by_offset[0], reward_hat[a][w]);
            }
        }

        single = sd[0] == sd[1] && vol[0] == vol[1];
        for (int w = 0; w < 2; ++w)
            for (int i = 0; i < SPEC; ++i) kernel_reward_hat[w][i] = kernel_hat[0][i] * reward_hat[0][w][i];
        for (int a = 0; a < 2; ++a)
            for (int v = 0; v < 2; ++v)
                for (int w = 0; w < 2; ++w)
                    ubound[a][v][w] = (single && (a || v)) ? ubound[0][0][w] : smooth_bound(a, v, w);
    }

    // Upper bound on the second derivative, over all real offsets, of
    //     h(offset) = sum_j kernel_v[j] * reward_{a,w}(offset - j).
    // h'' is sampled every 0.1 degree (one circular convolution per tenth of a
    // degree). Between samples it is within step^2 / 8 * sup|h''''| of the
    // straight line through them, and sup|h''''| <= sup|reward''''|, which follows
    // from the largest third derivative of a normal pdf.
    // Twice curve_slack covers the tiny jumps of reward'' (at an interval's ends
    // and inside it) and rounding.
    double smooth_bound(int a, int v, int w) const {
        double largest = 0;
        alignas(64) double curve[M], spectrum[SPEC], smooth[M];
        for (int r = 0; r < FINE; ++r) {
            for (int e = 0; e < M; ++e) curve[e] = reward_curvature(circ_diff((e * FINE + r) * 0.1, 0.0), sd[a], w);
            fft360::rfft(curve, spectrum);
            for (int i = 0; i < SPEC; ++i) spectrum[i] *= kernel_hat[v][i];
            fft360::irfft(spectrum, smooth);
            for (int e = 0; e < M; ++e) largest = std::fabs(smooth[e]) > largest ? std::fabs(smooth[e]) : largest;
        }
        const double fourth = (CATCH_REWARD[w] - MISS_REWARD) * 2 * PDF_MAX_THIRD / (sd[a] * sd[a] * sd[a] * sd[a]);
        return (largest + 0.1 * 0.1 / 8 * fourth) * (1 + 1e-9) + 2 * curve_slack;
    }
};

// Tables for the given levels, built on first request and then shared by all threads.
inline const Tables& tables(double sd0, double sd1, double vol0, double vol1) {
    static std::mutex mutex;
    static std::map<std::array<double, 4>, std::unique_ptr<Tables>> cache;
    std::lock_guard<std::mutex> lock(mutex);
    std::unique_ptr<Tables>& slot = cache[{sd0, sd1, vol0, vol1}];
    if (!slot) slot.reset(new Tables(sd0, sd1, vol0, vol1));
    return *slot;
}

// x0 . y0 + x1 . y1 over 360 elements each.
inline double dot2x360(const double* x0, const double* y0, const double* x1, const double* y1) {
#ifdef EM_HAVE_NEON
    // Twelve independent sums per product keep the multiply-add units busy.
    float64x2_t a[12], b[12];
    for (int c = 0; c < 12; ++c) a[c] = b[c] = vdupq_n_f64(0);
    for (int i = 0; i < M; i += 24)
        for (int c = 0; c < 12; ++c) {
            a[c] = vfmaq_f64(a[c], vld1q_f64(x0 + i + 2 * c), vld1q_f64(y0 + i + 2 * c));
            b[c] = vfmaq_f64(b[c], vld1q_f64(x1 + i + 2 * c), vld1q_f64(y1 + i + 2 * c));
        }
    for (int c = 0; c < 12; ++c) a[c] = vaddq_f64(a[c], b[c]);
    for (int c = 6; c < 12; ++c) a[c - 6] = vaddq_f64(a[c - 6], a[c]);
    return vaddvq_f64(vaddq_f64(vaddq_f64(a[0], a[1]), vaddq_f64(vaddq_f64(a[2], a[3]), vaddq_f64(a[4], a[5]))));
#else
#pragma clang fp reassociate(on)
    double acc0 = 0, acc1 = 0;
    for (int i = 0; i < M; ++i) {
        acc0 += x0[i] * y0[i];
        acc1 += x1[i] * y1[i];
    }
    return acc0 + acc1;
#endif
}

// x . y over 360 elements.
inline double dot360(const double* x, const double* y) {
#ifdef EM_HAVE_NEON
    // Twelve independent sums keep the multiply-add units busy.
    float64x2_t a[12];
    for (int c = 0; c < 12; ++c) a[c] = vdupq_n_f64(0);
    for (int i = 0; i < M; i += 24)
        for (int c = 0; c < 12; ++c) a[c] = vfmaq_f64(a[c], vld1q_f64(x + i + 2 * c), vld1q_f64(y + i + 2 * c));
    for (int c = 6; c < 12; ++c) a[c - 6] = vaddq_f64(a[c - 6], a[c]);
    return vaddvq_f64(vaddq_f64(vaddq_f64(a[0], a[1]), vaddq_f64(vaddq_f64(a[2], a[3]), vaddq_f64(a[4], a[5]))));
#else
#pragma clang fp reassociate(on)
    double acc = 0;
    for (int i = 0; i < M; ++i) acc += x[i] * y[i];
    return acc;
#endif
}

// Eight dot products against one kernel at once, for eight means two degrees
// apart. padded holds the window with 14 zeros before it and 18 after
// (padded[14 + j] = window[j]); kernel points at kernel_space[C - 14], where C
// is the first mean's offset into kernel_space; length is a multiple of 2.
//     out[k] = sum_j window[j] * kernel_space[C - 2 k + j],   k = 0..7.
// Stepping along the kernel two entries at a time, mean k needs the window two
// entries further on than mean k - 1 does, so each kernel pair and each window
// pair is loaded once and shared. Two running sums per mean (16 chains) keep
// the multiply-add units full.
inline void dot8_sliding(const double* padded, const double* kernel, int length, double* out) {
#ifdef EM_HAVE_NEON
    const int steps = (length + 14) / 2;
    const float64x2_t zero = vdupq_n_f64(0);
    float64x2_t a0 = zero, a1 = zero, a2 = zero, a3 = zero, a4 = zero, a5 = zero, a6 = zero, a7 = zero;
    float64x2_t b0 = zero, b1 = zero, b2 = zero, b3 = zero, b4 = zero, b5 = zero, b6 = zero, b7 = zero;
    // The nine window pairs in use move along by two each time round, so only two
    // are loaded per round; the rest stay in registers.
    float64x2_t w0 = vld1q_f64(padded), w1 = vld1q_f64(padded + 2), w2 = vld1q_f64(padded + 4),
                w3 = vld1q_f64(padded + 6), w4 = vld1q_f64(padded + 8), w5 = vld1q_f64(padded + 10),
                w6 = vld1q_f64(padded + 12), w7 = vld1q_f64(padded + 14), w8 = vld1q_f64(padded + 16);
    int s = 0;
    for (; s + 1 < steps; s += 2) {
        const float64x2_t k0 = vld1q_f64(kernel + 2 * s), k1 = vld1q_f64(kernel + 2 * s + 2);
        a0 = vfmaq_f64(a0, w0, k0);
        a1 = vfmaq_f64(a1, w1, k0);
        a2 = vfmaq_f64(a2, w2, k0);
        a3 = vfmaq_f64(a3, w3, k0);
        a4 = vfmaq_f64(a4, w4, k0);
        a5 = vfmaq_f64(a5, w5, k0);
        a6 = vfmaq_f64(a6, w6, k0);
        a7 = vfmaq_f64(a7, w7, k0);
        b0 = vfmaq_f64(b0, w1, k1);
        b1 = vfmaq_f64(b1, w2, k1);
        b2 = vfmaq_f64(b2, w3, k1);
        b3 = vfmaq_f64(b3, w4, k1);
        b4 = vfmaq_f64(b4, w5, k1);
        b5 = vfmaq_f64(b5, w6, k1);
        b6 = vfmaq_f64(b6, w7, k1);
        b7 = vfmaq_f64(b7, w8, k1);
        w0 = w2;
        w1 = w3;
        w2 = w4;
        w3 = w5;
        w4 = w6;
        w5 = w7;
        w6 = w8;
        w7 = vld1q_f64(padded + 2 * (s + 9));
        w8 = vld1q_f64(padded + 2 * (s + 10));
    }
    if (s < steps) {
        const float64x2_t k0 = vld1q_f64(kernel + 2 * s);
        a0 = vfmaq_f64(a0, w0, k0);
        a1 = vfmaq_f64(a1, w1, k0);
        a2 = vfmaq_f64(a2, w2, k0);
        a3 = vfmaq_f64(a3, w3, k0);
        a4 = vfmaq_f64(a4, w4, k0);
        a5 = vfmaq_f64(a5, w5, k0);
        a6 = vfmaq_f64(a6, w6, k0);
        a7 = vfmaq_f64(a7, w7, k0);
    }
    out[0] = vaddvq_f64(vaddq_f64(a0, b0));
    out[1] = vaddvq_f64(vaddq_f64(a1, b1));
    out[2] = vaddvq_f64(vaddq_f64(a2, b2));
    out[3] = vaddvq_f64(vaddq_f64(a3, b3));
    out[4] = vaddvq_f64(vaddq_f64(a4, b4));
    out[5] = vaddvq_f64(vaddq_f64(a5, b5));
    out[6] = vaddvq_f64(vaddq_f64(a6, b6));
    out[7] = vaddvq_f64(vaddq_f64(a7, b7));
#else
#pragma clang fp reassociate(on)
    for (int k = 0; k < 8; ++k) {
        double acc = 0;
        // kernel[i] is kernel_space[C - 14 + i]; window[j] pairs with kernel_space[C - 2 k + j].
        for (int j = 0; j < length; ++j) acc += padded[14 + j] * kernel[14 - 2 * k + j];
        out[k] = acc;
    }
#endif
}

// Replace every prior value below `below` by its exact value: for mean m,
//     prior[m] = sum_j window[j] * kernel[(m - start - j) mod 360],
// where window[0 .. length) is the previous posterior's entries start, start + 1, ...
// (mod 360) and kernel_space is the reversed, repeated kernel (Tables::kernel_space).
// padded must hold the window as dot8_sliding wants it (length + 32 doubles).
// Returns how many were replaced.
inline int exact_small(double* prior, double below, const double* padded, int start, int length,
                       const double* kernel_space) {
    // Runs of consecutive small values (circular), each handled as two lattices
    // of every other mean, eight means at a time.
    int first_big = -1;
    for (int m = 0; m < M; ++m)
        if (prior[m] >= below) {
            first_big = m;
            break;
        }
    int replaced = 0;
    auto arc = [&](int from, int count) {  // means from, from + 1, ..., from + count - 1 (mod 360)
        replaced += count;
        for (int g = 0; g < count && g < 2; ++g) {           // the two lattices
            for (int i = g; i < count; i += 16) {              // eight means: i, i + 2, ..., i + 14
                int offset = (2 * M - from - i + start) % M;   // the first mean's offset into kernel_space
                if (offset < 14) offset += M;
                double out[8];
                dot8_sliding(padded, kernel_space + offset - 14, length, out);
                for (int k = 0; k < 8 && i + 2 * k < count; ++k) {
                    const int m = (from + i + 2 * k) % M;
                    prior[m] = out[k];
                }
            }
        }
    };
    if (first_big < 0) {
        arc(0, M);
        return replaced;
    }
    int m = first_big;  // walk once around the circle from a value that stays
    for (int walked = 0; walked < M;) {
        if (prior[m] >= below) {
            m = m + 1 == M ? 0 : m + 1;
            ++walked;
            continue;
        }
        int count = 0, probe = m;
        while (walked + count < M && prior[probe] < below) {
            probe = probe + 1 == M ? 0 : probe + 1;
            ++count;
        }
        arc(m, count);
        m = probe;
        walked += count;
    }
    return replaced;
}

// Largest of n values; n must be a multiple of 8.
inline double max_of(const double* x, int n) {
#ifdef EM_HAVE_NEON
    float64x2_t a = vld1q_f64(x), b = vld1q_f64(x + 2), c = vld1q_f64(x + 4), d = vld1q_f64(x + 6);
    for (int i = 8; i < n; i += 8) {
        a = vmaxq_f64(a, vld1q_f64(x + i));
        b = vmaxq_f64(b, vld1q_f64(x + i + 2));
        c = vmaxq_f64(c, vld1q_f64(x + i + 4));
        d = vmaxq_f64(d, vld1q_f64(x + i + 6));
    }
    return vmaxvq_f64(vmaxq_f64(vmaxq_f64(a, b), vmaxq_f64(c, d)));
#else
    double top = x[0];
    for (int i = 1; i < n; ++i) top = x[i] > top ? x[i] : top;
    return top;
#endif
}

// Index of the first element of x[0..n) equal to value, which must be present;
// n must be a multiple of 8.
inline int first_equal(const double* x, int n, double value) {
    int i = 0;
#ifdef EM_HAVE_NEON
    const float64x2_t v = vdupq_n_f64(value);
    for (; i < n; i += 8) {
        const uint64x2_t hit = vorrq_u64(vorrq_u64(vceqq_f64(vld1q_f64(x + i), v), vceqq_f64(vld1q_f64(x + i + 2), v)),
                                         vorrq_u64(vceqq_f64(vld1q_f64(x + i + 4), v), vceqq_f64(vld1q_f64(x + i + 6), v)));
        if (vmaxvq_u32(vreinterpretq_u32_u64(hit))) break;
    }
#endif
    while (x[i] != value) ++i;
    return i;
}

}  // namespace detail

class Learner {
   public:
    Learner() { set_model(10.0, 30.0, 10.0, 30.0); }

    // Choose the two noise SD levels and the two volatility (drift SD) levels.
    void set_model(double sd0, double sd1, double vol0, double vol1) {
        const detail::Tables* tab = &detail::tables(sd0, sd1, vol0, vol1);
        if (tab == tab_) return;
        tab_ = tab;
        single_ = tab->single;
        for (double& beta : beta_) beta = NAN;  // the per-beta tables depend on the SDs
    }

    // obs[n]: beam locations in degrees.
    // cond[n]: condition code of each trial, below n_betas (at most MAX_CONDITIONS).
    // betas[n_betas]: evidence multiplier of each condition.
    // ideal[n]: ideal[t] is the reward-maximizing paddle location for trial t + 1
    //           after seeing obs[0..t], a multiple of 0.1 in [0, 360).
    // ideal_width: optional; the reward-maximizing width, 60 or 120.
    //
    // The second form also takes powers[n_conditions], each condition's confidence
    // power (positive; see the top of the file). With every power that occurs
    // equal to 1 it is the first form.
    void ideal_locations(const double* obs, const unsigned char* cond, int n,
                         const double* betas, const double* powers, int n_conditions,
                         double* ideal, double* ideal_width = nullptr) {
        int last_flat = -1;  // last trial whose power is below 1
        bool plain = true;
        if (powers)
            for (int t = 0; t < n; ++t) {
                const double power = powers[cond[t]];
                if (power != 1.0) plain = false;
                if (power < 1.0) last_flat = t;
            }
        if (plain) return ideal_locations(obs, cond, n, betas, n_conditions, ideal, ideal_width);
        run_powered(obs, cond, n, betas, powers, last_flat, ideal, ideal_width);
    }

    void ideal_locations(const double* obs, const unsigned char* cond, int n,
                         const double* betas, int n_betas,
                         double* ideal, double* ideal_width = nullptr) {
        using namespace detail;
        (void)n_betas;
        double* prior = space_;  // [sd][vol][mean], rewritten by each inverse FFT
        if (single_) {
            for (int i = 0; i < M; ++i) prior[i] = 1.0 / M;
            // predict1 writes the kept bins only.
            std::memset(yhat_, 0, SPEC * sizeof(double));
            std::memset(chat_, 0, sizeof chat_);
            for (int t = 0; t < n; ++t) {
                const int slot = cond[t];
                if (beta_[slot] != betas[slot]) prepare(slot, betas[slot]);
                const double sum = update1(obs[t], slot, t > 0);
                if (!(sum > 0 && sum < INFINITY)) return undefined_from(t, n, ideal, ideal_width);
                scale_ = 1.0 / sum;
                predict1(scale_);
                choose1(ideal + t, ideal_width ? ideal_width + t : nullptr);
            }
            return;
        }
        for (int i = 0; i < 4 * M; ++i) prior[i] = 1.0 / (4 * M);
        for (int t = 0; t < n; ++t) {
            const int slot = cond[t];
            if (beta_[slot] != betas[slot]) prepare(slot, betas[slot]);
            const double sum = update(obs[t], slot, t > 0);
            if (!(sum > 0 && sum < INFINITY)) return undefined_from(t, n, ideal, ideal_width);
            scale_ = 1.0 / sum;
            predict(scale_);
            choose(ideal + t, ideal_width ? ideal_width + t : nullptr);
        }
    }

    // The belief has no probability left anywhere: every mean's likelihood
    // underflowed to zero (a beam impossibly far from where the learner was
    // sure the mean is). The reference's belief turns into NaNs from here on
    // and numpy's argmax then returns the first paddle, so do the same.
    void undefined_from(int t, int n, double* ideal, double* ideal_width) {
        for (; t < n; ++t) {
            ideal[t] = 0.0;
            if (ideal_width) ideal_width[t] = detail::WIDTH[0];
        }
    }

    // Diagnostics: 0.1-degree locations evaluated exactly, trials processed, and
    // trials whose prior had to be redone by direct summation.
    // stat_exact: prior values recomputed exactly because of confidence powers.
    long stat_points = 0, stat_trials = 0, stat_repairs = 0, stat_exact = 0;

   private:
    // ideal_locations when some trial's confidence power is not 1.
    // last_flat: the last trial whose power is below 1 (-1: none). Up to that
    // trial the prior's small values are made exact instead of repaired on demand.
    void run_powered(const double* obs, const unsigned char* cond, int n, const double* betas,
                     const double* powers, int last_flat, double* ideal, double* ideal_width) {
        using namespace detail;
        double* prior = space_;
        if (single_) {
            for (int i = 0; i < M; ++i) prior[i] = 1.0 / M;
            std::memset(yhat_, 0, SPEC * sizeof(double));
            std::memset(chat_, 0, sizeof chat_);
            for (int t = 0; t < n; ++t) {
                const int slot = cond[t];
                const double power = powers[slot];
                if (beta_[slot] != betas[slot]) prepare(slot, betas[slot]);
                const int whole = likelihood1(obs[t], slot);
                double sum;
                if (t <= last_flat) {
                    if (t > 0) exact_tails1();
                    sum = multiply1(whole);
                } else {
                    sum = multiply1(whole);
                    if (!(sum >= REPAIR_BELOW) && t > 0) {
                        exact_prior1(whole);
                        sum = multiply1(whole);
                        ++stat_repairs;
                    }
                }
                if (!(sum > 0 && sum < INFINITY)) return undefined_from(t, n, ideal, ideal_width);
                if (power != 1.0) sum = temper(next_, M, sum, power);
                if (!(sum > 0 && sum < INFINITY)) return undefined_from(t, n, ideal, ideal_width);
                double* swap = post_;
                post_ = next_;
                next_ = swap;
                scale_ = 1.0 / sum;
                predict1(scale_);
                choose1(ideal + t, ideal_width ? ideal_width + t : nullptr);
            }
            return;
        }
        for (int i = 0; i < 4 * M; ++i) prior[i] = 1.0 / (4 * M);
        for (int t = 0; t < n; ++t) {
            const int slot = cond[t];
            const double power = powers[slot];
            if (beta_[slot] != betas[slot]) prepare(slot, betas[slot]);
            double sum = update(obs[t], slot, t > 0, t <= last_flat);
            if (!(sum > 0 && sum < INFINITY)) return undefined_from(t, n, ideal, ideal_width);
            if (power != 1.0) sum = temper(post_, 4 * M, sum, power);  // update() has made post_ the new posterior
            if (!(sum > 0 && sum < INFINITY)) return undefined_from(t, n, ideal, ideal_width);
            scale_ = 1.0 / sum;
            predict(scale_);
            choose(ideal + t, ideal_width ? ideal_width + t : nullptr);
        }
    }

    // x[0 .. count) := (x / sum)^power: the normalized belief raised to a power,
    // as the reference does it. Returns the new sum.
    double temper(double* x, int count, double sum, double power) {
#pragma clang fp reassociate(on)
        const double scale = 1.0 / sum;
        double total = 0;
        int squarings = power == 2.0 ? 1 : power == 4.0 ? 2 : power == 8.0 ? 3 : 0;
        int roots = power == 0.5 ? 1 : power == 0.25 ? 2 : power == 0.125 ? 3 : 0;
        if (squarings) {
            for (int i = 0; i < count; ++i) {
                double v = x[i] * scale;
                for (int k = 0; k < squarings; ++k) v *= v;
                x[i] = v;
                total += v;
            }
        } else if (roots) {
            for (int i = 0; i < count; ++i) {
                double v = x[i] * scale;
                for (int k = 0; k < roots; ++k) v = std::sqrt(v);
                x[i] = v;
                total += v;
            }
        } else if (power == 0.0) {
            for (int i = 0; i < count; ++i) x[i] = 1.0;
            total = count;
        } else {
            double* work = temper_;
            const double log_sum = std::log(sum);
#ifdef EM_HAVE_VVEXP
            vvlog(work, x, &count);
            for (int i = 0; i < count; ++i) work[i] = power * (work[i] - log_sum);
            vvexp(x, work, &count);
#else
            for (int i = 0; i < count; ++i) x[i] = std::exp(power * (std::log(x[i]) - log_sum));
#endif
            for (int i = 0; i < count; ++i) total += x[i];
        }
        return total;
    }

    // Single-level: give every prior value below POWER_TAU its exact value, the
    // previous posterior (post_ * scale_) summed against the mean-step kernel.
    // Posterior entries below 1e-11 of the kernel's smallest value are left out of
    // the sums: every prior value is at least that smallest value, so together
    // they cannot change one by more than 1e-11 of itself.
    void exact_tails1() {
        using namespace detail;
        alignas(64) double previous[2 * M];
        alignas(64) double padded[M + 32];
        const double scale = scale_;
        const double theta = 1e-11 * tab_->kernel_floor[0];
        double smallest = INFINITY;
        for (int m = 0; m < M; ++m) {
            const double p = post_[m] * scale;
            previous[m] = p;
            smallest = p < smallest ? p : smallest;
        }
        int start = 0, length = M;
        if (smallest < theta) {
            // The longest circular run of entries below theta is left out.
            std::memcpy(previous + M, previous, M * sizeof(double));
            int best_start = 0, best_len = 0, run_len = 0;
            for (int i = 0; i < 2 * M && best_len < M; ++i) {
                if (previous[i] < theta) {
                    ++run_len;
                    if (run_len > best_len) {
                        best_len = run_len;
                        best_start = i - run_len + 1;
                    }
                } else {
                    run_len = 0;
                }
            }
            if (best_len < M) {
                start = (best_start + best_len) % M;
                length = M - best_len + ((M - best_len) & 1);  // even
            }
        }
        std::memset(padded, 0, 14 * sizeof(double));
        if (start + length <= M) {
            std::memcpy(padded + 14, previous + start, length * sizeof(double));
        } else {
            const int head = M - start;
            std::memcpy(padded + 14, previous + start, head * sizeof(double));
            std::memcpy(padded + 14 + head, previous, (length - head) * sizeof(double));
        }
        std::memset(padded + 14 + length, 0, 18 * sizeof(double));
        stat_exact += exact_small(space_, POWER_TAU, padded, start, length, tab_->kernel_space[0]);
    }

    // Two-level: the same, for the four belief channels.
    void exact_tails() {
        using namespace detail;
        const double sd_stay = 1 - P_CHANGE, sd_move = P_CHANGE;
        const double vol_stay = 1 - P_CHANGE / 2, vol_move = P_CHANGE / 2;
        // Each channel padded as dot8_sliding wants: 14 zeros, the 360 values, 18 zeros.
        alignas(64) double switched[4][M + 32];
        std::memset(switched, 0, sizeof switched);
        for (int m = 0; m < M; ++m) {
            const double x00 = post_[m] * scale_, x01 = post_[M + m] * scale_;
            const double x10 = post_[2 * M + m] * scale_, x11 = post_[3 * M + m] * scale_;
            const double t00 = vol_stay * x00 + vol_move * x01, t01 = vol_move * x00 + vol_stay * x01;
            const double t10 = vol_stay * x10 + vol_move * x11, t11 = vol_move * x10 + vol_stay * x11;
            switched[0][14 + m] = sd_stay * t00 + sd_move * t10;
            switched[1][14 + m] = sd_stay * t01 + sd_move * t11;
            switched[2][14 + m] = sd_move * t00 + sd_stay * t10;
            switched[3][14 + m] = sd_move * t01 + sd_stay * t11;
        }
        for (int channel = 0; channel < 4; ++channel)
            stat_exact += exact_small(space_ + channel * M, POWER_TAU, switched[channel], 0, M,
                                      tab_->kernel_space[channel % 2]);
    }

    // Per-beta table exp(c k^2) for each SD, indexed by e = (mean - whole) mod 360,
    // where k is e or e - 360, whichever is nearer zero. slot: the condition code.
    void prepare(int slot, double beta) {
        using namespace detail;
        if (beta == beta_[slot]) return;
        beta_[slot] = beta;
        const double* SD = tab_->sd;
        const double min_sd = SD[0] < SD[1] ? SD[0] : SD[1];
        tabled_[slot] = beta >= 0 && beta <= MAX_TABLE_RATE * min_sd * min_sd;
        if (!tabled_[slot]) return;
        for (int a = 0; a < (single_ ? 1 : 2); ++a) {
            const double c = -beta / (2 * SD[a] * SD[a]);
            for (int e = 0; e < M; ++e) {
                const int k = e <= M / 2 ? e : M - e;
                gauss_[slot][a][e] = std::exp(c * k * k);
            }
        }
    }

    // post = prior * likelihood^beta (unnormalized). Returns its sum.
    // can_repair: post_ and scale_ still hold the previous trial's posterior.
    // exact (confidence powers): make the prior's small values exact beforehand
    // instead of repairing on demand.
    double update(double x, int slot, bool can_repair, bool exact = false) {
#pragma clang fp reassociate(on)
        using namespace detail;
        const double beta = beta_[slot];
        const double* SD = tab_->sd;
        x -= 360.0 * std::floor(x / 360.0);
        if (!(x < 360.0)) x = 0.0;
        // The second SD's likelihood carries the extra factor (SD0/SD1)^beta; constants
        // common to both SDs cancel in the normalization.
        const double shift[2] = {0.0, beta * std::log(SD[0] / SD[1])};
        const double* lik[2];
        if (tabled_[slot]) {
            const int whole = (int)x;
            const double frac = x - whole;
            for (int a = 0; a < 2; ++a) {
                const double c = -beta / (2 * SD[a] * SD[a]);
                const double at_zero = std::exp(c * frac * frac + shift[a]);
                // k = -e for e = 1..180 (means above the beam), k = 360 - e for e = 181..359.
                const double up = std::exp(-2 * c * frac), down = std::exp(2 * c * frac);
                const double up2 = up * up, down2 = down * down;
                double u_odd = at_zero * up, u_even = at_zero * up2;
                double d_odd = at_zero * down, d_even = at_zero * down2;
                double* run = run_;
                run[0] = at_zero;
                for (int i = 1; i < M / 2; i += 2) {
                    // The downward product is written first: at e = 180 the upward one wins.
                    run[M - i] = d_odd;
                    run[M - i - 1] = d_even;
                    run[i] = u_odd;
                    run[i + 1] = u_even;
                    u_odd *= up2;
                    u_even *= up2;
                    d_odd *= down2;
                    d_even *= down2;
                }
                const double* gauss = gauss_[slot][a];
                double* out = lik_[a];
                for (int e = 0; e < M; ++e) {
                    const double value = gauss[e] * run[e];
                    out[e] = value;
                    out[e + M] = value;
                }
                lik[a] = out + (M - whole);  // lik[a][m] is entry (m - whole) mod 360
            }
        } else {
            for (int a = 0; a < 2; ++a) {
                const double c = -beta / (2 * SD[a] * SD[a]);
                for (int m = 0; m < M; ++m) {
                    double d = x - m;
                    d = d >= 180.0 ? d - 360.0 : (d < -180.0 ? d + 360.0 : d);
                    arg_[m] = c * d * d + shift[a];
                }
#ifdef EM_HAVE_VVEXP
                const int count = M;
                vvexp(lik_[a], arg_, &count);
#else
                for (int m = 0; m < M; ++m) lik_[a][m] = std::exp(arg_[m]);
#endif
                lik[a] = lik_[a];
            }
        }
        auto multiply = [&]() {
            double sum = 0;
            for (int a = 0; a < 2; ++a) {
                const double* l = lik[a];
                for (int v = 0; v < 2; ++v) {
                    const double* in = space_ + (2 * a + v) * M;
                    double* out = next_ + (2 * a + v) * M;
                    for (int m = 0; m < M; ++m) {
                        const double p = in[m] * l[m];
                        out[m] = p;
                        sum += p;
                    }
                }
            }
            return sum;
        };
        if (exact && can_repair) exact_tails();
        double sum = multiply();
        if (!exact && !(sum >= REPAIR_BELOW) && can_repair) {
            exact_prior();
            sum = multiply();
            ++stat_repairs;
        }
        double* swap = post_;
        post_ = next_;
        next_ = swap;
        return sum;
    }

    // Recompute this trial's prior from the previous posterior (post_ * scale_) by
    // direct summation: the same switches and mean step as predict(), in space.
    void exact_prior() {
#pragma clang fp reassociate(on)
        using namespace detail;
        const double sd_stay = 1 - P_CHANGE, sd_move = P_CHANGE;
        const double vol_stay = 1 - P_CHANGE / 2, vol_move = P_CHANGE / 2;
        alignas(64) double switched[4][M];
        for (int m = 0; m < M; ++m) {
            const double x00 = post_[m] * scale_, x01 = post_[M + m] * scale_;
            const double x10 = post_[2 * M + m] * scale_, x11 = post_[3 * M + m] * scale_;
            const double t00 = vol_stay * x00 + vol_move * x01, t01 = vol_move * x00 + vol_stay * x01;
            const double t10 = vol_stay * x10 + vol_move * x11, t11 = vol_move * x10 + vol_stay * x11;
            switched[0][m] = sd_stay * t00 + sd_move * t10;
            switched[1][m] = sd_stay * t01 + sd_move * t11;
            switched[2][m] = sd_move * t00 + sd_stay * t10;
            switched[3][m] = sd_move * t01 + sd_stay * t11;
        }
        for (int channel = 0; channel < 4; ++channel) {
            const double* in = switched[channel];
            const double* kernel = tab_->kernel_space[channel % 2];
            double* out = space_ + channel * M;
            for (int n = 0; n < M; ++n) {
                const double* k = kernel + (M - n);
                double acc = 0;
                for (int m = 0; m < M; ++m) acc += in[m] * k[m];
                out[n] = acc;
            }
        }
    }

    // From post * scale: the next trial's prior, and expected reward at whole
    // degrees for both widths.
    void predict(double scale) {
        using namespace detail;
        fft360::rfft_many(post_, xhat_, 4);
        const double sd_stay = 1 - P_CHANGE, sd_move = P_CHANGE;
        const double vol_stay = 1 - P_CHANGE / 2, vol_move = P_CHANGE / 2;
        const double* x00 = xhat_;             // [sd 0][vol 0]
        const double* x01 = xhat_ + SPEC;      // [sd 0][vol 1]
        const double* x10 = xhat_ + 2 * SPEC;
        const double* x11 = xhat_ + 3 * SPEC;
        double* y = yhat_;
        const double* k0 = tab_->kernel_hat[0];
        const double* k1 = tab_->kernel_hat[1];
        const double* g00 = tab_->reward_hat[0][0];  // [sd][width]
        const double* g01 = tab_->reward_hat[0][1];
        const double* g10 = tab_->reward_hat[1][0];
        const double* g11 = tab_->reward_hat[1][1];
        for (int i = 0; i < SPEC; ++i) {
            // Volatility switch, then SD switch, then the mean step for the new volatility.
            const double t00 = vol_stay * x00[i] + vol_move * x01[i];
            const double t01 = vol_move * x00[i] + vol_stay * x01[i];
            const double t10 = vol_stay * x10[i] + vol_move * x11[i];
            const double t11 = vol_move * x10[i] + vol_stay * x11[i];
            const double s0 = k0[i] * scale, s1 = k1[i] * scale;
            const double y00 = s0 * (sd_stay * t00 + sd_move * t10);
            const double y01 = s1 * (sd_stay * t01 + sd_move * t11);
            const double y10 = s0 * (sd_move * t00 + sd_stay * t10);
            const double y11 = s1 * (sd_move * t01 + sd_stay * t11);
            y[i] = y00;
            y[SPEC + i] = y01;
            y[2 * SPEC + i] = y10;
            y[3 * SPEC + i] = y11;
            const double q0 = y00 + y01, q1 = y10 + y11;
            y[4 * SPEC + i] = q0 * g00[i] + q1 * g10[i];
            y[5 * SPEC + i] = q0 * g01[i] + q1 * g11[i];
        }
        // Bin 0 is the sum over the mean grid: the probability mass of each channel.
        for (int channel = 0; channel < 4; ++channel) mass_[channel] = y[channel * SPEC];
        fft360::irfft_many(yhat_, space_, 6);
        // Rounding can leave tiny negative probabilities far from the mass.
        for (int a = 0; a < 2; ++a) {
            double* p0 = space_ + (2 * a) * M;
            double* p1 = p0 + M;
            double* q = q_ + a * M;
            for (int m = 0; m < M; ++m) {
                p0[m] = p0[m] > 0 ? p0[m] : 0.0;
                p1[m] = p1[m] > 0 ? p1[m] : 0.0;
                q[m] = p0[m] + p1[m];
            }
        }
    }

    // Exact expected reward of the paddle at location index / 10 with width w.
    double reward_at(int index, int w) {
        using namespace detail;
        const int j = index / FINE, r = index % FINE;
        ++stat_points;
        return dot2x360(q_, tab_->fine[0][w][r] + (M - j), q_ + M, tab_->fine[1][w][r] + (M - j));
    }

    // First maximum of expected reward over (location ascending, width 60 then 120).
    void choose(double* ideal, double* ideal_width) {
        using namespace detail;
        double best = -INFINITY;
        int best_index = 0, best_width = 0;
#ifdef EM_LEARNER_EXHAUSTIVE
        for (int index = 0; index < M * FINE; ++index)
            for (int w = 0; w < 2; ++w) {
                const double value = reward_at(index, w);
                if (value > best) {
                    best = value;
                    best_index = index;
                    best_width = w;
                }
            }
#else
        const double* reward[2] = {space_ + 4 * M, space_ + 5 * M};

        // A reward the maximum must reach: the exact value at the vertex of the
        // parabola through the best whole-degree value and its two neighbours.
        const double top = max_of(reward[0], 2 * M);
        const int top_at = first_equal(reward[0], 2 * M, top);
        const int seed_w = top_at / M, top_j = top_at % M;
        const double* u = reward[seed_w];
        const double left = u[top_j ? top_j - 1 : M - 1], right = u[top_j == M - 1 ? 0 : top_j + 1];
        const double bend = left - 2 * top + right;
        int shift = bend < 0 ? (int)std::lround(5.0 * (left - right) / bend) : 0;
        shift = shift < -5 ? -5 : (shift > 5 ? 5 : shift);
        const int seed = (top_j * FINE + shift + M * FINE) % (M * FINE);
        const double seed_value = reward_at(seed, seed_w);
        const double floor_value = seed_value - SLACK;

        // Flag the cells [j, j + 1] whose bound at mid-cell reaches floor_value.
        double bound[2];  // on |U''|: each channel's mass times its ubound
        for (int w = 0; w < 2; ++w) {
            bound[w] = 0;
            for (int channel = 0; channel < 4; ++channel)
                bound[w] += mass_[channel] * tab_->ubound[channel / 2][channel % 2][w];
            bound[w] *= 1 + 1e-9;
            const double* v = reward[w];
            unsigned char* flag = flag_[w];
            const double need = floor_value - 0.125 * bound[w];
            for (int j = 0; j < M - 1; ++j) flag[j] = (v[j] > v[j + 1] ? v[j] : v[j + 1]) >= need;
            flag[M - 1] = (v[M - 1] > v[0] ? v[M - 1] : v[0]) >= need;
        }

        for (int j = 0; j < M; ++j) {
            if (j % 8 == 0) {
                // Skip eight unflagged cells at a time.
                std::uint64_t a, b;
                std::memcpy(&a, flag_[0] + j, 8);
                std::memcpy(&b, flag_[1] + j, 8);
                if (!(a | b)) {
                    j += 7;
                    continue;
                }
            }
            if (!(flag_[0][j] | flag_[1][j])) continue;
            const int next = j == M - 1 ? 0 : j + 1;
            const double half_curve[2] = {0.5 * bound[0], 0.5 * bound[1]};
            for (int r = 0; r < FINE; ++r) {
                const double d = r * 0.1;
                for (int w = 0; w < 2; ++w) {
                    if (!flag_[w][j]) continue;
                    const double a = reward[w][j], b = reward[w][next];
                    if (a + d * (b - a) + half_curve[w] * d * (1 - d) < floor_value) continue;
                    const int index = j * FINE + r;
                    const double value = (index == seed && w == seed_w) ? seed_value : reward_at(index, w);
                    if (value > best) {
                        best = value;
                        best_index = index;
                        best_width = w;
                    }
                }
            }
        }
#endif
        ++stat_trials;
        *ideal = best_index * 0.1;
        if (ideal_width) *ideal_width = WIDTH[best_width];
    }

    // ------------------------------------------------------------------
    // Single-level path: one belief channel, kept in the first 360 entries
    // of post_, next_ and space_.
    // ------------------------------------------------------------------

    // The likelihood^beta of every mean, as lik_[0][e] for e = (mean - whole) mod 360.
    // Returns whole, the beam's whole degree.
    int likelihood1(double x, int slot) {
#pragma clang fp reassociate(on)
        using namespace detail;
        const double beta = beta_[slot];
        const double sd = tab_->sd[0];
        const double c = -beta / (2 * sd * sd);
        x -= 360.0 * std::floor(x / 360.0);
        if (!(x < 360.0)) x = 0.0;
        const int whole = (int)x;
        double* out = lik_[0];
        if (tabled_[slot]) {
            const double frac = x - whole;
            const double at_zero = std::exp(c * frac * frac);
            // k = -e for e = 1..180 (means above the beam), k = 360 - e for e = 181..359.
            const double up = std::exp(-2 * c * frac), down = std::exp(2 * c * frac);
            // run_[k] = at_zero * up^k and arg_[k] = at_zero * down^k for k = 1..180,
            // by doubling: entries len+1 .. 2 len are entries 1 .. len times ratio^len.
            double* above = run_;
            double* below = arg_;
            above[1] = at_zero * up;
            below[1] = at_zero * down;
            double up_len = up, down_len = down;
            for (int len = 1; len < M / 2; len *= 2) {
                const int count = 2 * len <= M / 2 ? len : M / 2 - len;
                for (int i = 1; i <= count; ++i) {
                    above[len + i] = above[i] * up_len;
                    below[len + i] = below[i] * down_len;
                }
                up_len *= up_len;
                down_len *= down_len;
            }
            const double* gauss = gauss_[slot][0];
            out[0] = gauss[0] * at_zero;
            for (int e = 1; e <= M / 2; ++e) out[e] = gauss[e] * above[e];
            for (int k = 1; k < M / 2; ++k) out[M - k] = gauss[M - k] * below[k];
        } else {
            for (int e = 0; e < M; ++e) {
                // The mean is whole + e (mod 360); d is the beam minus the mean.
                double d = x - (whole + e);
                d = d < -180.0 ? d + 360.0 : d;
                arg_[e] = c * d * d;
            }
#ifdef EM_HAVE_VVEXP
            const int count = M;
            vvexp(out, arg_, &count);
#else
            for (int e = 0; e < M; ++e) out[e] = std::exp(arg_[e]);
#endif
        }
        return whole;
    }

    // next_ = prior * likelihood (unnormalized). Returns its sum.
    double multiply1(int whole) {
#pragma clang fp reassociate(on)
        using namespace detail;
        const double* lik = lik_[0];
        const double* in = space_;
        double* out = next_;
        double sum = 0;
        const int head = M - whole;  // means whole .. 359 are entries 0 .. head - 1
        for (int e = 0; e < head; ++e) {
            const double p = in[whole + e] * lik[e];
            out[whole + e] = p;
            sum += p;
        }
        for (int e = head; e < M; ++e) {
            const double p = in[e - head] * lik[e];
            out[e - head] = p;
            sum += p;
        }
        return sum;
    }

    double update1(double x, int slot, bool can_repair) {
        const int whole = likelihood1(x, slot);
        double sum = multiply1(whole);
        if (!(sum >= detail::REPAIR_BELOW) && can_repair) {
            exact_prior1(whole);
            sum = multiply1(whole);
            ++stat_repairs;
        }
        double* swap = post_;
        post_ = next_;
        next_ = swap;
        return sum;
    }

    // Recompute this trial's prior from the previous posterior by direct
    // summation, for the means that matter: a window around the beam, widened
    // until what lies outside it cannot matter, now or on any later trial.
    // Outside the window the prior keeps its Fourier value, which is off by at
    // most about 1e-15, and the likelihood there is at most `edge`. With
    // `inside` the window's own exact sum (a lower bound on the posterior's
    // total), each posterior entry outside the window is then off by at most
    // 1e-15 * edge / inside of the total. Every later prior is at least the
    // kernel's smallest value everywhere, so once
    //     edge <= 1000 * kernel_floor * inside
    // those entries can never be more than 1e-12 of any later prior value,
    // whatever beams follow. (For a narrow kernel the floor is so small that
    // the window ends up covering everything.)
    void exact_prior1(int whole) {
        using namespace detail;
        alignas(64) double previous[M];
        for (int m = 0; m < M; ++m) previous[m] = post_[m] * scale_;
        const double* kernel = tab_->kernel_space[0];
        const double* lik = lik_[0];
        auto redo = [&](int e) {  // entry e is the mean (whole + e) mod 360
            const int m = whole + e < M ? whole + e : whole + e - M;
            space_[m] = dot360(previous, kernel + (M - m));
            return space_[m] * lik[e];
        };
        const double floor = 1e3 * tab_->kernel_floor[0];
        const double tolerance = floor < 2.0 ? floor : 2.0;
        double inside = redo(0);
        int reach = 0;  // entries -reach .. reach are done
        for (int next = 8;; next *= 2) {
            if (next > M / 2 - 1) next = M / 2 - 1;
            for (int k = reach + 1; k <= next; ++k) inside += redo(k) + redo(M - k);
            reach = next;
            if (reach == M / 2 - 1) {
                redo(M / 2);
                return;
            }
            // The likelihood falls with distance from the beam, so its largest
            // value outside the window is at one of the two entries just beyond it.
            const double a = lik[reach + 1], b = lik[M - reach - 1];
            if ((a > b ? a : b) <= tolerance * inside) return;
        }
    }

    // From post * scale: the next trial's prior (space_), and expected reward at
    // even degrees for both widths (coarse_: width 60 in [0, 180), width 120 after).
    void predict1(double scale) {
        using namespace detail;
        const int H = M / 2;
        const int band = tab_->band[0];
        const bool overlap = band > H / 2;  // bins k and 180 - k' can coincide: add up instead
        // Only the kept bins of the posterior's spectrum are ever used.
        if (overlap) fft360::rfft(post_, xhat_);
        else fft360::rfft_low(post_, xhat_, band);
        const double* k = tab_->kernel_hat[0];
        const double* g0 = tab_->kernel_reward_hat[0];
        const double* g1 = tab_->kernel_reward_hat[1];
        double* y = yhat_;
        double* c = chat_;
        // chat_ holds A + i B at bin k and conj(A) + i conj(B) at bin 180 - k,
        // where A and B are the spectra of the two widths' expected reward.
        if (overlap) std::memset(c, 0, sizeof chat_);
        {
            const double x = xhat_[0] * scale;
            y[0] = x * k[0];
            y[1] = 0.0;
            c[0] = x * g0[0];
            c[1] = x * g1[0];
        }
        for (int b = 1; b < band; ++b) {
            const double xr = xhat_[2 * b] * scale, xi = xhat_[2 * b + 1] * scale;
            y[2 * b] = xr * k[2 * b];
            y[2 * b + 1] = xi * k[2 * b];
            const double ar = xr * g0[2 * b], ai = xi * g0[2 * b];
            const double br = xr * g1[2 * b], bi = xi * g1[2 * b];
            if (!overlap) {
                c[2 * b] = ar - bi;
                c[2 * b + 1] = ai + br;
                c[2 * (H - b)] = ar + bi;
                c[2 * (H - b) + 1] = br - ai;
            } else if (b == H) {
                // Bin 180 has no mirror image: it lands on bin 0 once.
                c[0] += ar;
                c[1] += br;
            } else {
                const int up = b % H, down = H - b % H;
                c[2 * up] += ar - bi;
                c[2 * up + 1] += ai + br;
                c[2 * down] += ar + bi;
                c[2 * down + 1] += br - ai;
            }
        }
        fft360::irfft_with_icfft180(yhat_, chat_, space_, coarse_, coarse_ + H, overlap ? fft360::NC : band);
        // Rounding can leave tiny negative probabilities far from the mass.
        for (int m = 0; m < M; ++m) space_[m] = space_[m] > 0 ? space_[m] : 0.0;
    }

    // Exact expected reward of the paddle at location index / 10 with width w.
    double reward_at1(int index, int w) {
        using namespace detail;
        const int j = index / FINE, r = index % FINE;
        ++stat_points;
        return dot360(space_, tab_->fine[0][w][r] + (M - j));
    }

    // First maximum of expected reward over (location ascending, width 60 then 120).
    void choose1(double* ideal, double* ideal_width) {
        using namespace detail;
        double best = -INFINITY;
        int best_index = 0, best_width = 0;
#ifdef EM_LEARNER_EXHAUSTIVE
        for (int index = 0; index < M * FINE; ++index)
            for (int w = 0; w < 2; ++w) {
                const double value = reward_at1(index, w);
                if (value > best) {
                    best = value;
                    best_index = index;
                    best_width = w;
                }
            }
#else
        const int H = M / 2;  // coarse_ holds U at the even degrees: H values per width
        const int ALL = M * FINE;

        // A reward the maximum must reach: the exact value at the vertex of the
        // parabola through the best coarse value and its two neighbours.
        const double top = max_of(coarse_, 2 * H);
        const int top_at = first_equal(coarse_, 2 * H, top);
        const int seed_w = top_at / H, top_i = top_at % H;
        const double* u = coarse_ + seed_w * H;
        const double left = u[top_i ? top_i - 1 : H - 1], right = u[top_i == H - 1 ? 0 : top_i + 1];
        const double bend = left - 2 * top + right;
        int shift = bend < 0 ? (int)std::lround(FINE * (left - right) / bend) : 0;  // in tenths; the grid step is 2
        shift = shift < -FINE ? -FINE : (shift > FINE ? FINE : shift);
        const int seed = (top_i * 2 * FINE + shift + ALL) % ALL;
        const double seed_value = reward_at1(seed, seed_w);
        const double floor_value = seed_value - SLACK;

        // |U''| <= bound everywhere. So inside a cell of width h whose ends have
        // U = a and b, U at a fraction d of the way through is at most
        //     a + d (b - a) + bound h^2 d (1 - d) / 2.
        // First the 2-degree cells between coarse values; a cell that survives is
        // split at its middle (an odd degree, evaluated exactly) into two
        // 1-degree cells, whose tenths are then tested the same way.
        for (int w = 0; w < 2; ++w) {
            const double bound = tab_->ubound[0][0][w];
            const double* v = coarse_ + w * H;
            const double need = floor_value - 0.5 * bound;  // the bound's largest value, at mid-cell
            for (int i = 0; i < H; ++i) {
                if (i % 8 == 0 && i + 8 < H) {
                    // Skip eight cells at a time when none of their ends reaches `need`.
#ifdef EM_HAVE_NEON
                    const float64x2_t m = vmaxq_f64(vmaxq_f64(vld1q_f64(v + i), vld1q_f64(v + i + 2)),
                                                    vmaxq_f64(vld1q_f64(v + i + 4), vld1q_f64(v + i + 6)));
                    if (vmaxvq_f64(m) < need && v[i + 8] < need) {
                        i += 7;
                        continue;
                    }
#endif
                }
                const double a = v[i], b = v[i == H - 1 ? 0 : i + 1];
                if (a >= floor_value) consider1(i * 2 * FINE, w, seed, seed_w, seed_value, best, best_index, best_width);
                if ((a > b ? a : b) < need) continue;
                // The cell's bound, a + d (b - a) + 2 bound d (1 - d), is a downward
                // parabola in d with its top at d = 1/2 + (b - a) / (4 bound). If it
                // misses floor_value at the two twentieths around that top (kept
                // inside the cell), it misses at every twentieth.
                double peak = (0.5 + (b - a) / (4 * bound)) * (2 * FINE);
                peak = peak < 1 ? 1 : (peak > 2 * FINE - 1 ? 2 * FINE - 1 : peak);
                const double d0 = std::floor(peak) * (0.5 / FINE), d1 = std::ceil(peak) * (0.5 / FINE);
                if (a + d0 * (b - a) + 2 * bound * d0 * (1 - d0) < floor_value &&
                    a + d1 * (b - a) + 2 * bound * d1 * (1 - d1) < floor_value)
                    continue;
                const int base = i * 2 * FINE, mid = base + FINE;
                const double c = (mid == seed && w == seed_w) ? seed_value : reward_at1(mid, w);
                if (c >= floor_value) consider1(mid, w, seed, seed_w, c, best, best_index, best_width, true);
                for (int r = 1; r < FINE; ++r) {
                    const double d = r * 0.1;
                    const double curve = 0.5 * bound * d * (1 - d);
                    if (a + d * (c - a) + curve >= floor_value)
                        consider1(base + r, w, seed, seed_w, seed_value, best, best_index, best_width);
                    if (c + d * (b - c) + curve >= floor_value)
                        consider1(mid + r, w, seed, seed_w, seed_value, best, best_index, best_width);
                }
            }
        }
#endif
        ++stat_trials;
        *ideal = best_index * 0.1;
        if (ideal_width) *ideal_width = WIDTH[best_width];
    }

    // Evaluate one location exactly and keep it if it is the first maximum in
    // (location ascending, width 60 then 120) order.
    void consider1(int index, int w, int seed, int seed_w, double seed_value,
                   double& best, int& best_index, int& best_width, bool known = false) {
        // `known`: seed_value is this location's value, already computed.
        const double value = (known || (index == seed && w == seed_w)) ? seed_value : reward_at1(index, w);
        if (value > best || (value == best && (index < best_index || (index == best_index && w < best_width)))) {
            best = value;
            best_index = index;
            best_width = w;
        }
    }

    const detail::Tables* tab_ = nullptr;
    bool single_ = false;
    alignas(64) double post_a_[4 * detail::M];
    alignas(64) double post_b_[4 * detail::M];
    double* post_ = post_a_;  // latest posterior, unnormalized
    double* next_ = post_b_;  // scratch for the one being computed
    double scale_ = 1.0;      // 1 / sum of post_
    alignas(64) double xhat_[4 * detail::SPEC];
    alignas(64) double yhat_[6 * detail::SPEC];
    // 4 prior channels, then expected reward at whole degrees for each width.
    alignas(64) double space_[6 * detail::M];
    alignas(64) double q_[2 * detail::M];  // prior summed over volatility, [sd][mean]
    alignas(64) double chat_[2 * (detail::M / 2)];  // single-level: both widths' reward spectra, see predict1
    alignas(64) double coarse_[detail::M];           // single-level: U at even degrees, width 60 then width 120
    alignas(64) double lik_[2][2 * detail::M];       // per SD; twice over when tabled
    alignas(64) double gauss_[detail::MAX_CONDITIONS][2][detail::M];  // [slot][sd], see prepare()
    alignas(64) double run_[detail::M];
    alignas(64) double arg_[detail::M];
    alignas(64) double temper_[4 * detail::M];  // scratch for temper()
    double beta_[detail::MAX_CONDITIONS];            // betas the tables were built for (NAN: none)
    bool tabled_[detail::MAX_CONDITIONS] = {};
    double mass_[4];  // probability mass of each prior channel, [2 * sd + vol]
    unsigned char flag_[2][detail::M];
};

}  // namespace em
