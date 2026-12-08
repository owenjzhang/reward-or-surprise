// C interface of the shared engine, called from engine.py through ctypes.
//
// A model here is a Bayesian learner of a drifting mean (learner.hpp) followed
// by baseline_paper's location-only response model (response.hpp).
// reference.py is the slow, plain definition of the learner.
//
// A learner setting ("point") is kPointSize numbers (engine.py's POINT_SIZE):
//   [0..1]   the two noise SD levels
//   [2..3]   the two drift SD (volatility) levels
//   [4..11]  the evidence multiplier of each condition code 0..7
//   [12..19] the confidence power of each condition code 0..7
// Every trial carries a condition code chosen by the model (for example
// 0 = beam missed, 1 = beam caught). The likelihood of that trial's beam is
// raised to its condition's multiplier; then the updated belief is raised to its
// condition's confidence power and renormalized. (10, 30, 10, 30) followed by
// sixteen ones is baseline_paper. Equal noise levels and equal drift levels give
// a learner with one fixed noise SD and one fixed drift SD.

#include <atomic>
#include <chrono>
#include <cmath>
#include <memory>
#include <thread>
#include <vector>

#include "columns.hpp"
#include "landing.hpp"
#include "learner.hpp"
#include "response.hpp"

namespace {

const int kModelSize = 4;  // leading entries of a point that select the learner's tables
const int kConditions = em::detail::MAX_CONDITIONS;
const int kPointSize = kModelSize + 2 * kConditions;  // levels, multipliers, powers
const double kDegToRad = 3.14159265358979323846 / 180.0;

double circ_diff(double a, double b) {
    double y = std::fmod(a - b + 180.0, 360.0);
    if (y < 0) y += 360.0;
    return y - 180.0;
}

// The two functions below are the only places that know how a point is laid out.

// Select the learner's tables for a point. The tables of a setting are built by
// whichever thread first asks for them and are then shared.
void set_model_for_point(em::Learner& learner, const double* point) {
    learner.set_model(point[0], point[1], point[2], point[3]);
}

// Ideal locations for one block; set_model_for_point must have been called for this point.
void ideal_for_point(em::Learner& learner, const double* point, const double* obs,
                     const unsigned char* cond, int n, double* ideal) {
    learner.ideal_locations(obs, cond, n, point + kModelSize, point + kModelSize + kConditions,
                            kConditions, ideal);
}

// cos of the angle between each next paddle location and the ideal one: n - 1 values.
void cos_errors(const double* paddle, const double* ideal, int n, double* out) {
    for (int t = 0; t + 1 < n; ++t)
        out[t] = std::cos(kDegToRad * circ_diff(paddle[t + 1], ideal[t]));
}

// Running totals over em_eval calls, for bench.py: wall seconds inside em_eval,
// seconds its worker threads spent working (summed over threads), and tasks done.
std::atomic<long long> g_wall_ns{0}, g_busy_ns{0}, g_tasks{0};

long long now_ns() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
               std::chrono::steady_clock::now().time_since_epoch()).count();
}

// Per-response inputs of landing.hpp for whole blocks. obs, paddle, ideal: [n_blocks][n];
// columns: [n_blocks][n][K]; anchors and aim_columns: [n_blocks][n][A] (the anchor
// location and the column of each aim term, for trial t; they govern the response made
// after it). Outputs have n_blocks * (n - 1) rows.
struct LandingInputs {
    std::vector<double> x, u, d0, e0, log_stay;
    void resize(long rows, int K, int A) {
        x.resize(rows * K); u.resize(rows * (A > 0 ? A : 1)); d0.resize(rows); e0.resize(rows); log_stay.resize(rows);
    }
};

void landing_rows(const double* paddle, const double* ideal, const double* columns, const double* anchors,
                  const double* aim_columns, int n, int K, int A, long row0, LandingInputs& in,
                  bool fixed_parts) {
    const int m = n - 1;
    for (int t = 0; t < m; ++t) {
        const long r = row0 + t;
        if (fixed_parts) {
            in.log_stay[r] = em::log_stay_density(paddle[t + 1], paddle[t]);
            for (int k = 0; k < K; ++k) in.x[r * K + k] = columns[(long)t * K + k];
        }
        in.d0[r] = circ_diff(paddle[t + 1], ideal[t]);
        in.e0[r] = circ_diff(ideal[t], paddle[t]);
        for (int j = 0; j < A; ++j)
            in.u[r * A + j] = aim_columns[(long)t * A + j] * circ_diff(anchors[(long)t * A + j], ideal[t]);
    }
}

// What eval_tasks needs for the landing model (landing.hpp), besides the columns.
struct LandingSpec {
    const double* anchors;       // [n_subj][n_blocks][n_trials][n_aim] anchor locations, degrees
    const double* aim_columns;   // same shape: the column of each aim term
    int n_aim, scatter;
    const double* aim_bounds;    // [n_aim][2]
    const double* starts;        // [n_subj][n_folds][n_starts][Q] readable parameters
    int n_starts;
    const double* floors;        // [n_subj][n_folds][Q], or nullptr
};

// Cross-validated fit of a list of tasks. A task is one participant with one
// learner setting: the learner is run over all of that participant's blocks,
// then for each fold the response parameters are fitted on the training blocks
// and the held-out blocks are scored.
//
// Inputs
//   obs, paddle: [n_subj][n_blocks][n_trials] beam and paddle locations.
//   cond:        same shape; each trial's condition code (for the learner's evidence multipliers).
//   group:       same shape; each trial's response group, below n_groups. The group of trial t
//                governs the response made after it (the paddle on trial t + 1).
//   task_subject: [n_tasks] participant index of each task.
//   task_points:  [n_tasks][kPointSize] learner setting of each task (see the top of this file).
// Fold f holds out blocks f, f + n_folds, f + 2 n_folds, ...
// Outputs, indexed [n_tasks][n_folds]
//   train_ll:   log likelihood of the training blocks at the fitted response parameters.
//   heldout_ll: log likelihood of the held-out blocks at those same parameters.
//   params:     the fitted response parameters; one extra axis of size 2 * n_groups + 1.
//
// With n_columns > 0 the move probability is the column model of columns.hpp
// instead of the paper's formula with groups:
//   columns:       [n_subj][n_blocks][n_trials][n_columns]; the values of trial t govern the
//                  response made after it, like groups.
//   column_starts: [n_subj][n_folds][n_columns + 1] starting weights and starting move_sd_deg
//                  (0 or less: none) of each participant and fold.
//   params then has n_columns + 1 numbers per task and fold: the weights, then move_sd_deg.
void eval_tasks(const double* obs, const double* paddle, const unsigned char* cond,
                const unsigned char* group, int n_groups,
                const double* columns, int n_columns, const double* column_starts,
                const LandingSpec* landing,
                int n_subj, int n_blocks, int n_trials,
                const int* task_subject, const double* task_points, int n_tasks,
                int n_folds, int n_threads,
                double* train_ll, double* heldout_ll, double* params) {
    const long long call_start = now_ns();
    const int m = n_trials - 1;              // scored responses per block
    const long block = n_trials;
    const long subj = (long)n_blocks * n_trials;
    const long per_subj = (long)n_blocks * m;

    // The move probability and the "stayed" density do not depend on the learner.
    // They are worked out once per call, for the participants this call uses.
    std::vector<char> used(n_subj, 0);
    for (int i = 0; i < n_tasks; ++i) used[task_subject[i]] = 1;
    std::vector<double> miss((long)n_subj * per_subj), log_stay(miss.size());
    std::vector<unsigned char> packed_group(n_columns > 0 ? 0 : miss.size());
    std::vector<double> packed_columns(n_columns > 0 ? miss.size() * n_columns : 0);
    for (long sb = 0; sb < (long)n_subj * n_blocks; ++sb) {
        if (!used[sb / n_blocks]) continue;
        const double* o = obs + sb * block;
        const double* p = paddle + sb * block;
        for (int t = 0; t < m; ++t) {
            miss[sb * m + t] = std::fabs(circ_diff(o[t], p[t]));
            log_stay[sb * m + t] = em::log_stay_density(p[t + 1], p[t]);
            if (n_columns > 0) {
                for (int k = 0; k < n_columns; ++k)
                    packed_columns[(sb * m + t) * n_columns + k] = columns[(sb * block + t) * n_columns + k];
            } else {
                packed_group[sb * m + t] = group[sb * block + t];
            }
        }
    }
    const int n_aim = landing ? landing->n_aim : 0;
    const int n_params = landing ? em::landing_param_count(n_columns, n_aim, landing->scatter)
                         : n_columns > 0 ? em::column_param_count(n_columns) : em::response_param_count(n_groups);

    // Workers take tasks one at a time from a shared counter, in the order given
    // (callers pass a participant's tasks together, which keeps its data and
    // tables warm in the cache), so a slow task never holds up the others.
    std::atomic<long> next{0};
    auto worker = [&]() {
        const long long worker_start = now_ns();
        const auto learner = std::make_unique<em::Learner>();
        std::vector<double> ideal(n_trials), cos_err(landing ? 0 : per_subj);
        LandingInputs in;                        // the parts of the landing model's rows that follow the learner
        if (landing) {
            in.u.resize(per_subj * (n_aim > 0 ? n_aim : 1));
            in.d0.resize(per_subj);
            in.e0.resize(per_subj);
        }
        for (long task = next.fetch_add(1); task < n_tasks; task = next.fetch_add(1)) {
            const int s = task_subject[task];
            const double* point = task_points + (long)kPointSize * task;
            set_model_for_point(*learner, point);
            for (int b = 0; b < n_blocks; ++b) {
                const long off = s * subj + b * block;
                ideal_for_point(*learner, point, obs + off, cond + off, n_trials, ideal.data());
                if (landing)
                    landing_rows(paddle + off, ideal.data(), nullptr, landing->anchors + off * n_aim,
                                 landing->aim_columns + off * n_aim, n_trials, n_columns, n_aim, (long)b * m, in, false);
                else
                    cos_errors(paddle + off, ideal.data(), n_trials, cos_err.data() + (long)b * m);
            }
            if (landing) {
                em::fit_folds_landing(packed_columns.data() + s * per_subj * n_columns, in.u.data(), in.d0.data(),
                                      in.e0.data(), log_stay.data() + s * per_subj, n_blocks, m, n_folds,
                                      n_columns, n_aim, landing->scatter, landing->aim_bounds,
                                      landing->starts + (long)s * n_folds * landing->n_starts * n_params,
                                      landing->n_starts,
                                      landing->floors ? landing->floors + (long)s * n_folds * n_params : nullptr,
                                      train_ll + task * n_folds, heldout_ll + task * n_folds,
                                      params + task * n_folds * n_params);
            } else if (n_columns > 0) {
                em::fit_folds_columns(packed_columns.data() + s * per_subj * n_columns,
                                      log_stay.data() + s * per_subj, cos_err.data(),
                                      n_blocks, m, n_folds, n_columns,
                                      column_starts + (long)s * n_folds * n_params,
                                      train_ll + task * n_folds, heldout_ll + task * n_folds,
                                      params + task * n_folds * n_params);
            } else {
                em::fit_folds_grouped(miss.data() + s * per_subj, log_stay.data() + s * per_subj, cos_err.data(),
                                      packed_group.data() + s * per_subj, n_blocks, m, n_folds, n_groups,
                                      train_ll + task * n_folds, heldout_ll + task * n_folds,
                                      params + task * n_folds * n_params);
            }
        }
        g_busy_ns += now_ns() - worker_start;
    };

    if (n_threads < 1) n_threads = (int)std::thread::hardware_concurrency();
    if (n_threads > n_tasks) n_threads = n_tasks > 0 ? n_tasks : 1;  // no thread without a task
    std::vector<std::thread> pool;
    for (int i = 1; i < n_threads; ++i) pool.emplace_back(worker);
    worker();
    for (auto& th : pool) th.join();
    g_tasks += n_tasks;
    g_wall_ns += now_ns() - call_start;
}

}  // namespace

extern "C" {

int em_point_size() { return kPointSize; }

// out[0] = wall seconds spent inside em_eval so far, out[1] = worker-seconds of
// work in those calls, out[2] = tasks done. reset != 0 zeroes the totals.
// out[1] / (threads x out[0]) is how fully the threads were used.
void em_stats(double* out, int reset) {
    out[0] = g_wall_ns.load() * 1e-9;
    out[1] = g_busy_ns.load() * 1e-9;
    out[2] = (double)g_tasks.load();
    if (reset) g_wall_ns = g_busy_ns = g_tasks = 0;
}

// Ideal paddle location for trial t + 1 after each of the block's n observations.
void em_ideal_block(const double* obs, const unsigned char* cond, int n,
                    const double* point, double* ideal) {
    const auto learner = std::make_unique<em::Learner>();  // about 100 KB: keep it off the stack
    set_model_for_point(*learner, point);
    ideal_for_point(*learner, point, obs, cond, n, ideal);
}

// Log density of each next paddle location in one block (n - 1 values), given
// the block's ideal locations, each trial's response group, and the response
// parameters (see response.hpp: 2 * n_groups + 1 numbers). Returns their sum.
double em_block_loglik(const double* obs, const double* paddle, const double* ideal, int n,
                       const unsigned char* group, int n_groups,
                       const double* params, double* per_response) {
    const int m = n - 1;
    std::vector<double> miss(m), log_stay(m), cos_err(m);
    for (int t = 0; t < m; ++t) {
        miss[t] = std::fabs(circ_diff(obs[t], paddle[t]));
        log_stay[t] = em::log_stay_density(paddle[t + 1], paddle[t]);
    }
    cos_errors(paddle, ideal, n, cos_err.data());
    return em::location_loglik_grouped(miss.data(), log_stay.data(), cos_err.data(), group, m, n_groups,
                                       params, per_response);
}

// The paper's move probability, with response groups (see eval_tasks above).
void em_eval(const double* obs, const double* paddle, const unsigned char* cond,
             const unsigned char* group, int n_groups,
             int n_subj, int n_blocks, int n_trials,
             const int* task_subject, const double* task_points, int n_tasks,
             int n_folds, int n_threads,
             double* train_ll, double* heldout_ll, double* params) {
    eval_tasks(obs, paddle, cond, group, n_groups, nullptr, 0, nullptr, nullptr, n_subj, n_blocks, n_trials,
               task_subject, task_points, n_tasks, n_folds, n_threads, train_ll, heldout_ll, params);
}

// The column model of the move probability (see eval_tasks above and columns.hpp).
void em_eval_columns(const double* obs, const double* paddle, const unsigned char* cond,
                     const double* columns, int n_columns, const double* column_starts,
                     int n_subj, int n_blocks, int n_trials,
                     const int* task_subject, const double* task_points, int n_tasks,
                     int n_folds, int n_threads,
                     double* train_ll, double* heldout_ll, double* params) {
    eval_tasks(obs, paddle, cond, nullptr, 1, columns, n_columns, column_starts, nullptr, n_subj, n_blocks, n_trials,
               task_subject, task_points, n_tasks, n_folds, n_threads, train_ll, heldout_ll, params);
}

int em_max_columns() { return em::kMaxColumns; }
extern const double em_weight_bound_value = em::kWeightBound;

// The column model's log density of each next paddle location in one block
// (n - 1 values). columns: [n][n_columns]; params: the weights, then move_sd_deg.
double em_block_loglik_columns(const double* obs, const double* paddle, const double* ideal, int n,
                               const double* columns, int n_columns,
                               const double* params, double* per_response) {
    const int m = n - 1;
    std::vector<double> log_stay(m), cos_err(m);
    for (int t = 0; t < m; ++t) log_stay[t] = em::log_stay_density(paddle[t + 1], paddle[t]);
    cos_errors(paddle, ideal, n, cos_err.data());
    return em::location_loglik_columns(columns, log_stay.data(), cos_err.data(), m, n_columns, params,
                                       per_response);
}

// One fit of the column model to whole blocks from one starting point, for tests
// and checks. obs, paddle, ideal: [n_blocks][n]; columns: [n_blocks][n][n_columns];
// start: weights then move_sd_deg (0 or less: the default). Returns the log
// likelihood; out_params gets n_columns + 1 numbers.
double em_fit_columns(const double* obs, const double* paddle, const double* ideal, int n_blocks, int n,
                      const double* columns, int n_columns, const double* start, double* out_params) {
    const int m = n - 1;
    const long total = (long)n_blocks * m;
    std::vector<double> log_stay(total), cos_err(total), x(total * n_columns);
    for (int b = 0; b < n_blocks; ++b) {
        const double* p = paddle + (long)b * n;
        for (int t = 0; t < m; ++t) {
            log_stay[(long)b * m + t] = em::log_stay_density(p[t + 1], p[t]);
            for (int k = 0; k < n_columns; ++k)
                x[((long)b * m + t) * n_columns + k] = columns[((long)b * n + t) * n_columns + k];
        }
        cos_errors(p, ideal + (long)b * n, n, cos_err.data() + (long)b * m);
    }
    return em::fit_columns(x.data(), log_stay.data(), cos_err.data(), (int)total, n_columns, start, out_params);
}

// ---------------------------------------------------------------------------
// The landing model (landing.hpp): the column model of moving, plus a fitted aim
// and scatter for the moves.
// ---------------------------------------------------------------------------

// The landing model (see eval_tasks and landing.hpp): the column model of moving,
// with a fitted aim and scatter. anchors, aim_columns: [n_subj][n_blocks][n_trials][n_aim];
// aim_bounds: [n_aim][2]; starts: [n_subj][n_folds][n_starts][Q] readable parameters,
// Q = em_landing_param_count; floors: [n_subj][n_folds][Q] or null. params gets
// Q numbers per task and fold.
void em_eval_landing(const double* obs, const double* paddle, const unsigned char* cond,
                     const double* columns, int n_columns,
                     const double* anchors, const double* aim_columns, int n_aim, int scatter,
                     const double* aim_bounds, const double* starts, int n_starts, const double* floors,
                     int n_subj, int n_blocks, int n_trials,
                     const int* task_subject, const double* task_points, int n_tasks,
                     int n_folds, int n_threads,
                     double* train_ll, double* heldout_ll, double* params) {
    const LandingSpec spec{anchors, aim_columns, n_aim, scatter, aim_bounds, starts, n_starts, floors};
    eval_tasks(obs, paddle, cond, nullptr, 1, columns, n_columns, nullptr, &spec, n_subj, n_blocks, n_trials,
               task_subject, task_points, n_tasks, n_folds, n_threads, train_ll, heldout_ll, params);
}

int em_max_aim() { return em::kMaxAim; }
// Likelihood evaluations made by the landing fits so far; reset != 0 zeroes the count.
long long em_landing_evaluations(int reset) { return em::landing_evaluations(reset != 0); }
int em_landing_param_count(int n_columns, int n_aim, int scatter) {
    return em::landing_param_count(n_columns, n_aim, scatter);
}

// The landing model's log density of each next paddle location in one block (n - 1 values).
double em_block_loglik_landing(const double* paddle, const double* ideal, int n,
                               const double* columns, int n_columns,
                               const double* anchors, const double* aim_columns, int n_aim, int scatter,
                               const double* params, double* per_response) {
    LandingInputs in;
    in.resize(n - 1, n_columns, n_aim);
    landing_rows(paddle, ideal, columns, anchors, aim_columns, n, n_columns, n_aim, 0, in, true);
    return em::location_loglik_landing(in.x.data(), in.u.data(), in.d0.data(), in.e0.data(), in.log_stay.data(),
                                       n - 1, n_columns, n_aim, scatter, params, per_response);
}

// One fit of the landing model to whole blocks from one starting point, for tests
// and checks. Arrays as in landing_rows above; start and out_params are readable
// parameters; aim_bounds is [n_aim][2]. Returns the log likelihood.
double em_fit_landing(const double* paddle, const double* ideal, int n_blocks, int n,
                      const double* columns, int n_columns,
                      const double* anchors, const double* aim_columns, int n_aim, int scatter,
                      const double* aim_bounds, const double* start, double* out_params) {
    const int m = n - 1;
    LandingInputs in;
    in.resize((long)n_blocks * m, n_columns, n_aim);
    for (int b = 0; b < n_blocks; ++b)
        landing_rows(paddle + (long)b * n, ideal + (long)b * n, columns + (long)b * n * n_columns,
                     anchors + (long)b * n * n_aim, aim_columns + (long)b * n * n_aim, n, n_columns, n_aim,
                     (long)b * m, in, true);
    return em::fit_landing(in.x.data(), in.u.data(), in.d0.data(), in.e0.data(), in.log_stay.data(),
                           n_blocks * m, n_columns, n_aim, scatter, aim_bounds, start, out_params);
}

// For tests: value, gradient and Hessian of the log likelihood of whole blocks at a
// point given in the fit's own coordinates (n_columns + n_aim + 4 numbers).
double em_landing_derivatives(const double* paddle, const double* ideal, int n_blocks, int n,
                              const double* columns, int n_columns,
                              const double* anchors, const double* aim_columns, int n_aim, int scatter,
                              const double* v, double* gradient, double* hessian) {
    using namespace em::landing_detail;
    const int m = n - 1, P = n_columns + n_aim + 4;
    LandingInputs in;
    in.resize((long)n_blocks * m, n_columns, n_aim);
    for (int b = 0; b < n_blocks; ++b)
        landing_rows(paddle + (long)b * n, ideal + (long)b * n, columns + (long)b * n * n_columns,
                     anchors + (long)b * n * n_aim, aim_columns + (long)b * n * n_aim, n, n_columns, n_aim,
                     (long)b * m, in, true);
    Workspace w;
    w.prepare(in.x.data(), in.u.data(), in.d0.data(), in.e0.data(), in.log_stay.data(), 1, n_blocks * m,
              n_columns, n_aim, scatter, 1);
    evaluate(w, v, w.pieces.data(), true);
    const Sums& s = w.pieces[0];
    for (int j = 0; j < P; ++j) {
        gradient[j] = s.g[j];
        for (int l = 0; l < P; ++l) hessian[j * P + l] = j <= l ? s.h[j][l] : s.h[l][j];
    }
    return s.f;
}

}  // extern "C"
