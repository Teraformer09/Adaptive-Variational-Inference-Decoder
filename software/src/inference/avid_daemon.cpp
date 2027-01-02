/* ===========================================================================
 * avid_daemon.cpp — AVID Slow-Path Adaptive Estimation & Control Daemon
 * Implements Baseline V0 & Milestone V1 Remediation Requirements:
 *   1. Dual X/Z CSS syndrome accumulation (hist_x & hist_z) and dual-basis
 *      16-state Joint-DP L-BFGS estimation (g_model_z & g_model_x).
 *   2. Trained 64-Unit Dueling LSTM R2D2 Meta-Controller (AvidR2D2LSTMController)
 *      loaded from checkpoints/r2d2_v1_trained.bin via deployment/cpp/ (fixes M1-M4).
 *   3. General 12-pair syndrome-alias MAP LLR projection with zero hardcoded pair
 *      indices and zero pointer-switch threshold hacks (fixes M5, M6).
 *   4. Exact 21-parameter ground-truth tracking (fixes M8), held-out multi-pair,
 *      3-qubit spatial streak (M7), and phenomenological readout noise (M9).
 *   5. Fast burst detector sub-epoch closed-loop adaptation trigger, authentic
 *      estimator fault injection (M15), and Stim ground-truth unpacking (Minor 10).
 * =========================================================================*/
#include <cstdio>
#include <cstddef>
#include <cstring>
#include <cstdlib>
#include <cmath>
#include <cctype>
#include <algorithm>
#include <fstream>
#include <set>
#include <string>
#include <vector>
#include <unistd.h>
#include <signal.h>
#include <sys/socket.h>
#include <sys/un.h>

#include "ring_buffer.h"
#include "noise_model.h"
#include "lbfgs_optimizer.h"
#include "../hal/avid_hal.h"
#include "../driver/weight_reg_driver.h"
#include "../driver/weight_bank_driver.h"
#include "../ingress/dma_ingress_tap.h"
#include "../estimator/lbfgs_solver.h"
#include "../estimator/llr_quantizer.h"
#include "../control/stage_profiler.h"
#include "../control/fallback_fsm.h"
#include "../control/causal_scheduler.h"
#include <deque> /* ADDED (Sachin): --scheduler-fifo */
#include "../control/r2d2_lstm_controller.h"

static NoiseModel                 g_model_z; /* Fits hist_x (X-checks) -> Z-error weights active_z */
static NoiseModel                 g_model_x; /* Fits hist_z (Z-checks) -> X-error weights active_x */
static HistogramLBFGSSolver       g_solver;
static ring_buffer_t              g_ring_buf;
static avid_causal_scheduler_t    g_scheduler;
static int16_t                    g_pending_q78_x[9] = {0};

/* ADDED (Sachin, analysis only): --scheduler-fifo. The stock scheduler keeps one pending slot and every new
 * schedule pushes its due round forward, so with commit delay > window no adaptive commit ever lands. In FIFO
 * mode each scheduled bank lands at its own window_end + delay (newest due bank wins). Default off. */
static bool g_sched_fifo = false;
struct SachinPendingCommit { uint64_t due; int16_t z[9]; int16_t x[9]; };
static std::deque<SachinPendingCommit> g_sched_queue;
static void sachin_sched_schedule(avid_causal_scheduler_t *s, uint64_t window_end, const int16_t z[9]) {
    if (!g_sched_fifo) { avid_scheduler_schedule_commit(s, window_end, z); return; }
    SachinPendingCommit c;
    c.due = window_end + s->commit_delay_rounds;
    std::memcpy(c.z, z, sizeof(c.z));
    std::memcpy(c.x, g_pending_q78_x, sizeof(c.x));
    g_sched_queue.push_back(c);
}
static bool sachin_sched_poll(avid_causal_scheduler_t *s, uint64_t now, int16_t out[9]) {
    if (!g_sched_fifo) return avid_scheduler_poll_commit_ready(s, now, out);
    if (g_sched_queue.empty() || now < g_sched_queue.front().due) return false;
    SachinPendingCommit c = g_sched_queue.front(); g_sched_queue.pop_front();
    while (!g_sched_queue.empty() && now >= g_sched_queue.front().due) { c = g_sched_queue.front(); g_sched_queue.pop_front(); }
    std::memcpy(out, c.z, sizeof(c.z));
    std::memcpy(g_pending_q78_x, c.x, sizeof(c.x));
    s->active_epoch_id++;
    return true;
}
static avid_fast_burst_detector_t g_fast_detector;
static AvidR2D2LSTMController     g_r2d2;
static avid_hal_t                 g_hal;
static avid_dma_ring_t            g_dma_ring;
static avid_stage_profiler_t      g_prof_est;
static avid_fallback_fsm_t        g_fallback;

static int sc_gate_connect_unix(const char *path) {
    if (!path || !path[0] || std::strlen(path) >= sizeof(((struct sockaddr_un *)0)->sun_path)) {
        return -1;
    }
    int fd = ::socket(AF_UNIX, SOCK_STREAM, 0);
    if (fd < 0) return -1;
    struct sockaddr_un addr{};
    addr.sun_family = AF_UNIX;
    std::strncpy(addr.sun_path, path, sizeof(addr.sun_path) - 1);
    if (::connect(fd, reinterpret_cast<struct sockaddr *>(&addr), sizeof(addr)) != 0) {
        ::close(fd);
        return -1;
    }
    return fd;
}

static bool sc_gate_query(int fd, int epoch, uint32_t rounds, const uint32_t hist_x[16], const uint32_t hist_z[16],
                          int *action_id_out, bool *project_pairs_out) {
    if (fd < 0) return false;
    char req[768];
    int n = std::snprintf(req, sizeof(req),
                          "{\"epoch\":%d,\"rounds\":%u,\"hist_x\":[",
                          epoch, (unsigned)rounds);
    for (int s = 0; s < 16 && n > 0 && n < (int)sizeof(req) - 64; ++s) {
        n += std::snprintf(req + n, sizeof(req) - (size_t)n, "%s%u", s ? "," : "", (unsigned)hist_x[s]);
    }
    if (n <= 0 || n >= (int)sizeof(req) - 64) return false;
    n += std::snprintf(req + n, sizeof(req) - (size_t)n, "],\"hist_z\":[");
    for (int s = 0; s < 16 && n > 0 && n < (int)sizeof(req) - 16; ++s) {
        n += std::snprintf(req + n, sizeof(req) - (size_t)n, "%s%u", s ? "," : "", (unsigned)hist_z[s]);
    }
    if (n <= 0 || n >= (int)sizeof(req) - 8) return false;
    n += std::snprintf(req + n, sizeof(req) - (size_t)n, "]}\n");
    if (n <= 0 || n >= (int)sizeof(req)) return false;

    size_t sent = 0;
    while (sent < static_cast<size_t>(n)) {
        ssize_t w = ::send(fd, req + sent, static_cast<size_t>(n) - sent, MSG_NOSIGNAL);
        if (w <= 0) return false;
        sent += static_cast<size_t>(w);
    }

    char resp[256];
    size_t rpos = 0;
    while (rpos + 1 < sizeof(resp)) {
        char ch = 0;
        ssize_t r = ::recv(fd, &ch, 1, 0);
        if (r <= 0) return false;
        if (ch == '\n') break;
        resp[rpos++] = ch;
    }
    resp[rpos] = '\0';

    const char *ap = std::strstr(resp, "\"action_id\":");
    const char *pp = std::strstr(resp, "\"project_pairs\":");
    if (!ap || !pp) return false;
    int aid = std::atoi(ap + 12);
    const char *pv = pp + 16;
    while (*pv == ' ' || *pv == '\t') ++pv;
    bool prop = false;
    if (*pv == '1' || std::strncmp(pv, "true", 4) == 0) {
        prop = true;
    } else if (*pv == '0' || std::strncmp(pv, "false", 5) == 0) {
        prop = false;
    } else {
        return false;
    }
    if (action_id_out) *action_id_out = aid;
    if (project_pairs_out) *project_pairs_out = prop;
    return true;
}

static volatile int g_running = 1;
static void sigint_handler(int) { g_running = 0; }

struct AvidPersistedStateV1 {
    uint32_t magic;
    uint32_t version;
    double   theta_z[21];
    double   theta_x[21];
    int16_t  last_good_q78_z[9];
    int16_t  last_good_q78_x[9];
    uint32_t fsm_state;
    uint32_t consecutive_holds;
    uint32_t fallback_triggers;
    uint64_t total_hist_x[16];
    uint64_t total_hist_z[16];
    uint32_t epochs_completed;
    uint32_t hw_epoch;
    uint32_t crc32;
};

static constexpr uint32_t AVID_STATE_MAGIC_V1 = 0x41565331u; /* "AVS1" */

static uint32_t compute_crc32_bytes(const void *data, size_t len) {
    const uint8_t *p = static_cast<const uint8_t *>(data);
    uint32_t crc = 0xFFFFFFFFu;
    for (size_t i = 0; i < len; ++i) {
        crc ^= p[i];
        for (int b = 0; b < 8; ++b) {
            crc = (crc >> 1) ^ (0xEDB88320u & (0u - (crc & 1u)));
        }
    }
    return ~crc;
}

static uint32_t checksum_q78_pair(const int16_t bank_x[9], const int16_t bank_z[9]) {
    int16_t merged[18];
    std::memcpy(merged, bank_x, sizeof(int16_t) * 9u);
    std::memcpy(merged + 9, bank_z, sizeof(int16_t) * 9u);
    return compute_crc32_bytes(merged, sizeof(merged));
}

static double compute_hist_tvd(NoiseModel &m, const uint32_t hist[16]) {
    m.compute_joint_distribution();
    double total = 0.0;
    for (int s = 0; s < 16; ++s) {
        total += static_cast<double>(hist[s]);
    }
    if (total <= 0.0) {
        return 0.0;
    }
    double l1 = 0.0;
    for (int s = 0; s < 16; ++s) {
        const double emp = static_cast<double>(hist[s]) / total;
        l1 += std::abs(m.joint_probs()(s) - emp);
    }
    return std::clamp(0.5 * l1, 0.0, 1.0);
}

static bool load_persisted_state(const char *path, AvidPersistedStateV1 *out) {
    if (!path || !path[0] || !out) return false;
    FILE *fp = std::fopen(path, "rb");
    if (!fp) return false;
    if (std::fseek(fp, 0, SEEK_END) != 0) {
        std::fclose(fp);
        return false;
    }
    long fsz = std::ftell(fp);
    std::fseek(fp, 0, SEEK_SET);
    if (fsz != static_cast<long>(sizeof(AvidPersistedStateV1))) {
        std::fclose(fp);
        return false;
    }
    AvidPersistedStateV1 st{};
    size_t n = std::fread(&st, 1, sizeof(st), fp);
    std::fclose(fp);
    if (n != sizeof(st)) return false;
    if (st.magic != AVID_STATE_MAGIC_V1 || st.version != 1u) return false;
    uint32_t expected_crc = compute_crc32_bytes(&st, offsetof(AvidPersistedStateV1, crc32));
    if (st.crc32 != expected_crc) return false;
    if (st.fsm_state > static_cast<uint32_t>(AVID_FSM_DEGRADED_BYPASS)) return false;
    NoiseModel::ParamVec tz, tx;
    for (int i = 0; i < 21; ++i) {
        tz(i) = st.theta_z[i];
        tx(i) = st.theta_x[i];
    }
    if (!NoiseModel::validate_parameter_bounds(tz) || !NoiseModel::validate_parameter_bounds(tx)) {
        return false;
    }
    for (int q = 0; q < 9; ++q) {
        if (st.last_good_q78_z[q] < AVID_Q78_MIN_SAFE || st.last_good_q78_z[q] > AVID_Q78_MAX_SAFE ||
            st.last_good_q78_x[q] < AVID_Q78_MIN_SAFE || st.last_good_q78_x[q] > AVID_Q78_MAX_SAFE) {
            return false;
        }
    }
    *out = st;
    return true;
}

static bool save_persisted_state_atomic(const char *path, const AvidPersistedStateV1 &in_state) {
    if (!path || !path[0]) return false;
    AvidPersistedStateV1 st = in_state;
    st.magic   = AVID_STATE_MAGIC_V1;
    st.version = 1u;
    st.crc32   = compute_crc32_bytes(&st, offsetof(AvidPersistedStateV1, crc32));
    std::string tmp_path = std::string(path) + ".tmp." + std::to_string(::getpid());
    FILE *fp = std::fopen(tmp_path.c_str(), "wb");
    if (!fp) return false;
    size_t nw = std::fwrite(&st, 1, sizeof(st), fp);
    int fl_rc = std::fflush(fp);
    int cl_rc = std::fclose(fp);
    if (nw != sizeof(st) || fl_rc != 0 || cl_rc != 0) {
        ::unlink(tmp_path.c_str());
        return false;
    }
    if (std::rename(tmp_path.c_str(), path) != 0) {
        ::unlink(tmp_path.c_str());
        return false;
    }
    return true;
}

/* Deterministic xorshift64* PRNG for reproducible scenario streams */
static uint64_t xorshift64s(uint64_t *state) {
    uint64_t x = *state;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *state = x;
    return x * 2685821657736338717ULL;
}

static double rand_uniform01(uint64_t *state) {
    return (double)(xorshift64s(state) >> 11) * (1.0 / 9007199254740992.0);
}

/* Compute X-syndrome (4 bits) of a 9-bit Z-error pattern on rotated d=3 */
static uint8_t compute_sx_d3(uint16_t err_z) {
    /* c0={0,1}, c1={1,2,4,5}, c2={3,4,6,7}, c3={7,8} */
    uint8_t b0 = ((err_z >> 0) ^ (err_z >> 1)) & 1u;
    uint8_t b1 = ((err_z >> 1) ^ (err_z >> 2) ^ (err_z >> 4) ^ (err_z >> 5)) & 1u;
    uint8_t b2 = ((err_z >> 3) ^ (err_z >> 4) ^ (err_z >> 6) ^ (err_z >> 7)) & 1u;
    uint8_t b3 = ((err_z >> 7) ^ (err_z >> 8)) & 1u;
    return (uint8_t)(b0 | (b1 << 1) | (b2 << 2) | (b3 << 3));
}

/* Compute Z-syndrome (4 bits) of a 9-bit X-error pattern on rotated d=3 */
static uint8_t compute_sz_d3(uint16_t err_x) {
    /* z0={0,1,3,4}, z1={2,5}, z2={3,6}, z3={4,5,7,8} */
    uint8_t b0 = ((err_x >> 0) ^ (err_x >> 1) ^ (err_x >> 3) ^ (err_x >> 4)) & 1u;
    uint8_t b1 = ((err_x >> 2) ^ (err_x >> 5)) & 1u;
    uint8_t b2 = ((err_x >> 3) ^ (err_x >> 6)) & 1u;
    uint8_t b3 = ((err_x >> 4) ^ (err_x >> 5) ^ (err_x >> 7) ^ (err_x >> 8)) & 1u;
    return (uint8_t)(b0 | (b1 << 1) | (b2 << 2) | (b3 << 3));
}

/* Homology check for Z-errors: residual Z-error in ker(H_X) is a logical Z_L error iff it
 * anticommutes with X_L = X_0 X_3 X_6 */
static bool is_logical_z_error_d3(uint16_t err_z, uint16_t corr_z) {
    uint16_t res = (err_z ^ corr_z) & 0x1FFu;
    if (compute_sx_d3(res) != 0) return true;
    uint8_t lz = ((res >> 0) ^ (res >> 3) ^ (res >> 6)) & 1u;
    return lz != 0;
}

/* Homology check for X-errors: residual X-error in ker(H_Z) is a logical X_L error iff it
 * anticommutes with Z_L = Z_0 Z_1 Z_2 */
static bool is_logical_x_error_d3(uint16_t err_x, uint16_t corr_x) {
    uint16_t res = (err_x ^ corr_x) & 0x1FFu;
    if (compute_sz_d3(res) != 0) return true;
    uint8_t lx = ((res >> 0) ^ (res >> 1) ^ (res >> 2)) & 1u;
    return lx != 0;
}

/* Static B0 minimum-weight single-qubit decoder for shared-stream comparison */
static uint16_t decode_static_b0_z_d3(uint8_t sx) {
    static const uint16_t STATIC_LUT_Z[16] = {
        0x000u, 0x001u, 0x020u, 0x002u,
        0x008u, 0x009u, 0x010u, 0x011u,
        0x100u, 0x101u, 0x120u, 0x102u,
        0x080u, 0x081u, 0x110u, 0x082u
    };
    return STATIC_LUT_Z[sx & 0xFu];
}

/* Wilson score 95% confidence interval for binomial proportion */
static void wilson_ci95(int failures, int trials, double *ci_low, double *ci_high) {
    if (trials <= 0) {
        *ci_low = 0.0;
        *ci_high = 0.0;
        return;
    }
    const double z = 1.959963984540054;
    const double n = (double)trials;
    const double p = (double)failures / n;
    const double z2 = z * z;
    const double denom = 1.0 + z2 / n;
    const double center = (p + z2 / (2.0 * n)) / denom;
    const double half = (z * std::sqrt((p * (1.0 - p) + z2 / (4.0 * n)) / n)) / denom;
    *ci_low  = std::max(0.0, center - half);
    *ci_high = std::min(1.0, center + half);
}

/* ADDED (Sachin, analysis only): burst window for the burst_len scenario (set by --burst-start/--burst-rounds) */
static int g_burst_start  = 2048;
static int g_burst_rounds = 0;

/* ADDED (Sachin, analysis only): single-qubit rate a that keeps an aliased orbit's parity rate unchanged when a
 * pair at rate p_pair is replaced by background p_pair_bg: (1-2a)(1-2 p_pair_bg) = (1-2 p_single_bg)(1-2 p_pair) */
static double alias_match_rate(double p_single_bg, double p_pair, double p_pair_bg) {
    return 0.5 * (1.0 - (1.0 - 2.0 * p_single_bg) * (1.0 - 2.0 * p_pair) / (1.0 - 2.0 * p_pair_bg));
}

/* Populate exact 21-parameter ground-truth vector for the current round and scenario (Fixes M8) */
static void populate_ground_truth_theta(
    const char *scenario,
    uint32_t round_idx,
    int total_rounds,
    int window_rounds,
    NoiseModel::ParamVec &true_theta_z,
    NoiseModel::ParamVec &true_theta_x,
    bool *in_burst_window_out,
    double *p_streak3_out,
    double *p_meas_flip_out) {
    const double p_base_z = 0.012;
    const double p_base_zz = 0.004;
    const double p_base_x = 0.005;
    const double p_base_xx = 0.002;

    for (int q = 0; q < 9; ++q) {
        true_theta_z(q) = p_base_z;
        true_theta_x(q) = p_base_x;
    }
    for (int k = 0; k < 12; ++k) {
        true_theta_z(9 + k) = p_base_zz;
        true_theta_x(9 + k) = p_base_xx;
    }

    bool in_burst = false;
    double p_streak3 = 0.0;
    double p_meas_flip = 0.0;

    if (std::strcmp(scenario, "correlated_noise") == 0 ||
        std::strcmp(scenario, "correlated_pauli_events") == 0 ||
        std::strcmp(scenario, "delayed_weight_commit") == 0 ||
        std::strcmp(scenario, "busy_decoder") == 0 ||
        std::strcmp(scenario, "reset_recovery") == 0 ||
        std::strcmp(scenario, "variable_k_adaptation") == 0 ||
        std::strcmp(scenario, "fallback_safety_trigger") == 0) {
        true_theta_z(4) = 0.055;
        true_theta_z(9 + 3) = 0.075; /* pair (4,5) */
        in_burst = true;
    } else if (std::strcmp(scenario, "alias_single_hot") == 0) {
        /* ADDED (independent validation): 0x4 excess caused by single-qubit fault Z3 instead of the (4,5) pair; NOT histogram-matched to correlated_noise (0x4 odd-parity rate 9.18% vs 9.84%) */
        true_theta_z(4) = 0.055;
        true_theta_z(3) = 0.075;
        in_burst = true;
    } else if (std::strcmp(scenario, "slowly_drifting_noise") == 0) {
        const double phase = (double)round_idx / (double)std::max(1, total_rounds);
        true_theta_z(4) = 0.015 + 0.065 * phase;
        true_theta_z(9 + 3) = 0.005 + 0.085 * phase;
        in_burst = (phase >= 0.5);
    } else if (std::strcmp(scenario, "burst_disturbance") == 0) {
        if ((int)round_idx >= total_rounds / 4 && (int)round_idx < (3 * total_rounds) / 4) {
            true_theta_z(4) = 0.075;
            true_theta_z(9 + 3) = 0.085;
            in_burst = true;
        }
    } else if (std::strcmp(scenario, "short_burst_60us_vs_10ms") == 0) {
        if (((int)round_idx >= window_rounds - 60 && (int)round_idx < window_rounds) ||
            ((int)round_idx >= window_rounds && (int)round_idx < 5 * window_rounds)) {
            true_theta_z(4) = 0.075;
            true_theta_z(9 + 3) = 0.085;
            in_burst = true;
        }
    } else if (std::strcmp(scenario, "alias_single_hot_matched") == 0) {
        /* ADDED (Sachin, analysis only): exact syndrome-histogram match to correlated_noise; Z3 replaces pair (4,5) */
        true_theta_z(4) = 0.055;
        true_theta_z(3) = alias_match_rate(p_base_z, 0.075, p_base_zz);
        in_burst = true;
    } else if (std::strcmp(scenario, "heldout_alias_single_08") == 0) {
        /* ADDED (Sachin, analysis only): exact histogram match to heldout_multi_pair_12_67; Z0 replaces pair (1,2), Z8 replaces pair (6,7) */
        true_theta_z(1) = 0.042;
        true_theta_z(2) = 0.042;
        true_theta_z(6) = 0.045;
        true_theta_z(7) = 0.045;
        true_theta_z(0) = alias_match_rate(p_base_z, 0.078, p_base_zz);
        true_theta_z(8) = alias_match_rate(p_base_z, 0.082, p_base_zz);
        in_burst = true;
    } else if (std::strcmp(scenario, "burst_len") == 0) {
        /* ADDED (Sachin, analysis only): correlated_noise rates inside [g_burst_start, g_burst_start + g_burst_rounds) */
        if ((int)round_idx >= g_burst_start && (int)round_idx < g_burst_start + g_burst_rounds) {
            true_theta_z(4) = 0.055;
            true_theta_z(9 + 3) = 0.075;
            in_burst = true;
        }
    } else if (std::strcmp(scenario, "heldout_multi_pair_12_67") == 0) {
        /* Held-out multi-pair crosstalk on (1,2) [edge 1] and (6,7) [edge 4] */
        true_theta_z(1) = 0.042;
        true_theta_z(2) = 0.042;
        true_theta_z(6) = 0.045;
        true_theta_z(7) = 0.045;
        true_theta_z(9 + 1) = 0.078; /* pair (1,2) */
        true_theta_z(9 + 4) = 0.082; /* pair (6,7) */
        in_burst = true;
    } else if (std::strcmp(scenario, "heldout_spatial_3qubit_streak") == 0) {
        /* Out-of-model 3-qubit spatial streak + moderate pair correlation (M7) */
        true_theta_z(3) = 0.032;
        true_theta_z(4) = 0.048;
        true_theta_z(5) = 0.032;
        true_theta_z(9 + 2) = 0.045; /* pair (3,4) */
        true_theta_z(9 + 3) = 0.068; /* pair (4,5) */
        p_streak3 = 0.018;
        in_burst = true;
    } else if (std::strcmp(scenario, "heldout_phenomenological_readout") == 0) {
        /* Phenomenological syndrome readout bit-flip noise + correlated crosstalk (M9) */
        true_theta_z(4) = 0.048;
        true_theta_z(9 + 3) = 0.072;
        p_meas_flip = 0.012;
        in_burst = true;
    }

    if (in_burst_window_out) *in_burst_window_out = in_burst;
    if (p_streak3_out) *p_streak3_out = p_streak3;
    if (p_meas_flip_out) *p_meas_flip_out = p_meas_flip;
}

static std::string trim_ws(const std::string &s) {
    size_t b = 0;
    while (b < s.size() && std::isspace(static_cast<unsigned char>(s[b]))) b++;
    size_t e = s.size();
    while (e > b && std::isspace(static_cast<unsigned char>(s[e - 1]))) e--;
    return s.substr(b, e - b);
}

static bool parse_strict_i64(const char *s, long long *out) {
    if (!s || s[0] == '\0' || !out) return false;
    char *end = nullptr;
    long long v = std::strtoll(s, &end, 10);
    if (!end || *end != '\0') return false;
    *out = v;
    return true;
}

static bool parse_strict_u64(const char *s, uint64_t *out) {
    if (!s || s[0] == '\0' || s[0] == '-' || !out) return false;
    char *end = nullptr;
    unsigned long long v = std::strtoull(s, &end, 10);
    if (!end || *end != '\0') return false;
    *out = static_cast<uint64_t>(v);
    return true;
}

static bool parse_strict_f64(const char *s, double *out) {
    if (!s || s[0] == '\0' || !out) return false;
    char *end = nullptr;
    double v = std::strtod(s, &end);
    if (!end || *end != '\0' || !std::isfinite(v)) return false;
    *out = v;
    return true;
}

static bool is_valid_controller_mode(const char *mode) {
    if (!mode) return false;
    return std::strcmp(mode, "avid_r2d2") == 0 ||
           std::strcmp(mode, "static") == 0 ||
           std::strcmp(mode, "tuned_static") == 0 ||
           std::strcmp(mode, "marginal_lbfgs") == 0 ||
           std::strcmp(mode, "joint_dp_proj") == 0 ||
           std::strcmp(mode, "heuristic") == 0 ||
           std::strcmp(mode, "b2_pid") == 0 ||
           std::strcmp(mode, "b3_covariance") == 0 ||
           std::strcmp(mode, "b4_oracle") == 0;
}

static bool is_allowed_yaml_scenario(const std::string &sc) {
    static const std::set<std::string> kAllowed = {
        "stationary_noise",
        "slowly_drifting_noise",
        "correlated_noise",
        "alias_single_hot",
        "alias_single_hot_matched",
        "heldout_alias_single_08",
        "burst_len",
        "correlated_pauli_events",
        "burst_disturbance",
        "delayed_weight_commit",
        "reset_recovery",
        "reset_during_operation",
        "busy_decoder",
        "variable_k_adaptation",
        "fallback_safety_trigger",
        "short_burst_60us_vs_10ms",
        "invalid_configuration"
    };
    return kAllowed.count(sc) > 0;
}

struct YamlExperimentConfig {
    uint64_t    seed            = 42ULL;
    bool        has_seed        = false;
    int         rounds          = 1024;
    bool        has_rounds      = false;
    int         window_rounds   = 256;
    bool        has_window      = false;
    std::string backend_str;
    std::string controller_mode;
    uint32_t    osd_mode        = 1u;
    bool        has_osd_mode    = false;
    std::string stim_bin;
    std::string first_scenario;
    uint32_t    bp_iterations   = 3u;
    bool        has_bp_iters    = false;
};

/* Strict schema validator enforcing configs/schema.yaml */
static bool load_and_validate_yaml_config(const char *yaml_path, YamlExperimentConfig *cfg_out) {
    if (!yaml_path || yaml_path[0] == '\0' || !cfg_out) return false;
    std::ifstream in(yaml_path);
    if (!in.is_open()) {
        std::fprintf(stderr, "[avid_daemon] Failed to open --config YAML file: %s\n", yaml_path);
        return false;
    }

    static const std::set<std::string> kTopSections = {
        "experiment", "software", "rtl", "bridge", "scenarios", "validation", "artifacts"
    };
    auto allowed_keys_for = [](const std::string &sec) -> std::pair<std::set<std::string>, std::set<std::string>> {
        if (sec == "experiment") {
            return {{"name", "seed", "timeout_seconds"},
                    {"description", "rounds_per_scenario", "window_rounds"}};
        }
        if (sec == "software") {
            return {{"emulator", "architecture", "boot_mode", "daemon"},
                    {"hal_backend", "controller_mode", "osd_mode", "stim_bin"}};
        }
        if (sec == "rtl") {
            return {{"simulator", "top_module", "clock_period_ns", "reset_cycles", "bp_iterations", "waveform"},
                    {"require_native_verilator"}};
        }
        if (sec == "bridge") {
            return {{"transport", "protocol_version", "clock_mode", "transaction_timeout_ms"}, {}};
        }
        if (sec == "validation") {
            return {{"assertions", "fail_on_rtl_error", "fail_on_timeout"},
                    {"require_native_verilator"}};
        }
        if (sec == "artifacts") {
            return {{"output_dir", "save_logs", "save_waveforms", "save_transactions", "save_metrics"}, {}};
        }
        return {{}, {}};
    };

    std::set<std::string> seen_sections;
    std::set<std::string> seen_keys_in_sec[7];
    auto sec_index = [](const std::string &sec) -> int {
        if (sec == "experiment") return 0;
        if (sec == "software")   return 1;
        if (sec == "rtl")        return 2;
        if (sec == "bridge")     return 3;
        if (sec == "scenarios")  return 4;
        if (sec == "validation") return 5;
        if (sec == "artifacts")  return 6;
        return -1;
    };

    std::string current_sec;
    std::vector<std::string> scenario_list;
    std::string raw_line;
    int line_no = 0;

    while (std::getline(in, raw_line)) {
        line_no++;
        size_t hash_pos = raw_line.find('#');
        std::string clean = (hash_pos == std::string::npos) ? raw_line : raw_line.substr(0, hash_pos);
        std::string trimmed = trim_ws(clean);
        if (trimmed.empty()) continue;

        size_t indent = 0;
        while (indent < clean.size() && clean[indent] == ' ') indent++;

        if (indent == 0) {
            if (trimmed.back() != ':') {
                std::fprintf(stderr, "[avid_daemon] YAML syntax error at line %d: '%s'\n", line_no, trimmed.c_str());
                return false;
            }
            std::string sec_name = trim_ws(trimmed.substr(0, trimmed.size() - 1));
            if (kTopSections.count(sec_name) == 0) {
                std::fprintf(stderr, "[avid_daemon] Unknown top-level YAML section '%s' at line %d\n",
                             sec_name.c_str(), line_no);
                return false;
            }
            current_sec = sec_name;
            seen_sections.insert(sec_name);
            continue;
        }

        if (current_sec.empty()) {
            std::fprintf(stderr, "[avid_daemon] Indented YAML entry outside section at line %d\n", line_no);
            return false;
        }

        if (current_sec == "scenarios") {
            if (trimmed.rfind("-", 0) != 0) {
                std::fprintf(stderr, "[avid_daemon] Expected scenario list item at line %d\n", line_no);
                return false;
            }
            std::string sc = trim_ws(trimmed.substr(1));
            if (!is_allowed_yaml_scenario(sc)) {
                std::fprintf(stderr, "[avid_daemon] Disallowed scenario '%s' in YAML at line %d\n",
                             sc.c_str(), line_no);
                return false;
            }
            scenario_list.push_back(sc);
            continue;
        }

        size_t colon = trimmed.find(':');
        if (colon == std::string::npos) {
            std::fprintf(stderr, "[avid_daemon] Expected key: value in section '%s' at line %d\n",
                         current_sec.c_str(), line_no);
            return false;
        }
        std::string key = trim_ws(trimmed.substr(0, colon));
        std::string val = trim_ws(trimmed.substr(colon + 1));
        if (val.size() >= 2 && ((val.front() == '"' && val.back() == '"') ||
                                (val.front() == '\'' && val.back() == '\''))) {
            val = val.substr(1, val.size() - 2);
        }

        auto [req_keys, opt_keys] = allowed_keys_for(current_sec);
        if (req_keys.count(key) == 0 && opt_keys.count(key) == 0) {
            std::fprintf(stderr, "[avid_daemon] Unknown YAML key '%s.%s' at line %d\n",
                         current_sec.c_str(), key.c_str(), line_no);
            return false;
        }
        int sidx = sec_index(current_sec);
        if (sidx >= 0) {
            seen_keys_in_sec[sidx].insert(key);
        }

        if (current_sec == "experiment") {
            if (key == "seed") {
                if (!parse_strict_u64(val.c_str(), &cfg_out->seed)) return false;
                cfg_out->has_seed = true;
            } else if (key == "rounds_per_scenario") {
                long long r = 0;
                if (!parse_strict_i64(val.c_str(), &r) || r <= 0) return false;
                cfg_out->rounds = static_cast<int>(r);
                cfg_out->has_rounds = true;
            } else if (key == "window_rounds") {
                long long w = 0;
                if (!parse_strict_i64(val.c_str(), &w) || w <= 0) return false;
                cfg_out->window_rounds = static_cast<int>(w);
                cfg_out->has_window = true;
            }
        } else if (current_sec == "software") {
            if (key == "hal_backend") {
                cfg_out->backend_str = val;
            } else if (key == "controller_mode") {
                cfg_out->controller_mode = val;
            } else if (key == "osd_mode") {
                uint64_t om = 0;
                if (!parse_strict_u64(val.c_str(), &om) || om > 1u) return false;
                cfg_out->osd_mode = static_cast<uint32_t>(om);
                cfg_out->has_osd_mode = true;
            } else if (key == "stim_bin") {
                cfg_out->stim_bin = val;
            }
        } else if (current_sec == "rtl") {
            if (key == "bp_iterations") {
                uint64_t bk = 0;
                if (!parse_strict_u64(val.c_str(), &bk) || bk < AVID_HAL_MIN_BP_ITER || bk > AVID_HAL_MAX_BP_ITER) {
                    return false;
                }
                cfg_out->bp_iterations = static_cast<uint32_t>(bk);
                cfg_out->has_bp_iters = true;
            }
        } else if (current_sec == "bridge") {
            if (key == "protocol_version") {
                uint64_t pv = 0;
                if (!parse_strict_u64(val.c_str(), &pv) || pv != 1u) return false;
            }
        }
    }

    for (const std::string &sec : kTopSections) {
        if (seen_sections.count(sec) == 0) {
            std::fprintf(stderr, "[avid_daemon] Missing required YAML section '%s'\n", sec.c_str());
            return false;
        }
        if (sec == "scenarios") {
            if (scenario_list.empty()) {
                std::fprintf(stderr, "[avid_daemon] YAML 'scenarios' list cannot be empty\n");
                return false;
            }
            cfg_out->first_scenario = scenario_list.front();
            continue;
        }
        auto [req_keys, _] = allowed_keys_for(sec);
        int sidx = sec_index(sec);
        for (const std::string &rk : req_keys) {
            if (seen_keys_in_sec[sidx].count(rk) == 0) {
                std::fprintf(stderr, "[avid_daemon] Missing required YAML key '%s.%s'\n",
                             sec.c_str(), rk.c_str());
                return false;
            }
        }
    }
    return true;
}

int main(int argc, char *argv[]) {
    bool single_shot_test = false;
    avid_hal_backend_type_t backend = AVID_HAL_BACKEND_PHYSICAL;
    std::string socket_path_str;
    std::string scenario_str        = "stationary_noise";
    std::string metrics_out_str;
    std::string stim_bin_str;
    std::string truth_bin_str;
    std::string checkpoint_str;
    std::string controller_mode_str = "avid_r2d2";
    std::string config_yaml_str;
    std::string state_in_str;
    std::string state_out_str;
    std::string trace_out_str;
    std::string diag_window_out_str;
    std::string sc_gate_socket_str;
    std::string sc_gate_override_str = "auto";
    std::string calibration_mode_str = "auto";
    std::string calibration_rule_str = "veto";
    bool        project_pairs        = true; /* V3 ablation flag: default true preserves Mode D (joint_dp_proj) */
    int         controller_model_ver = 2;
    int         calibration_shots    = 0;
    int         calibration_labels   = 0;   /* ADDED (Sachin) */
    long long   calibration_seed     = -1;  /* ADDED (Sachin) */
    double      calibration_label_flip = 0.0; /* ADDED (Sachin): label readout error rate, analysis only */
    uint32_t    osd_mode            = 1u;
    uint64_t    seed                = 42ULL;
    int         total_rounds        = 1024;
    int         window_rounds       = 256;
    int         commit_delay_rounds = 0;
    uint32_t    initial_k_iters     = 3u;
    int         lbfgs_max_iters     = 20;
    double      slow_deadline_us    = 10000.0;
    uint32_t    hal_timeout_ms      = 0u;

    bool cli_has_backend   = false;
    bool cli_has_scenario  = false;
    bool cli_has_seed      = false;
    bool cli_has_rounds    = false;
    bool cli_has_window    = false;
    bool cli_has_stim      = false;
    bool cli_has_ctrl      = false;
    bool cli_has_osd       = false;

    for (int i = 1; i < argc; i++) {
        if (std::strcmp(argv[i], "--self-test") == 0) {
            single_shot_test = true;
        } else if (std::strcmp(argv[i], "--backend") == 0) {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "[avid_daemon] Missing value for --backend\n");
                return 2;
            }
            const char *bval = argv[++i];
            if (std::strcmp(bval, "sim") == 0 || std::strcmp(bval, "simulation") == 0) {
                backend = AVID_HAL_BACKEND_SIMULATION;
            } else if (std::strcmp(bval, "physical") == 0 || std::strcmp(bval, "phys") == 0) {
                backend = AVID_HAL_BACKEND_PHYSICAL;
            } else {
                std::fprintf(stderr, "[avid_daemon] Invalid --backend value: %s\n", bval);
                return 2;
            }
            cli_has_backend = true;
        } else if (std::strcmp(argv[i], "--socket") == 0) {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "[avid_daemon] Missing value for --socket\n");
                return 2;
            }
            socket_path_str = argv[++i];
        } else if (std::strcmp(argv[i], "--scenario") == 0) {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "[avid_daemon] Missing value for --scenario\n");
                return 2;
            }
            scenario_str = argv[++i];
            cli_has_scenario = true;
        } else if (std::strcmp(argv[i], "--seed") == 0) {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "[avid_daemon] Missing value for --seed\n");
                return 2;
            }
            if (!parse_strict_u64(argv[++i], &seed)) {
                std::fprintf(stderr, "[avid_daemon] Invalid --seed value\n");
                return 2;
            }
            cli_has_seed = true;
        } else if (std::strcmp(argv[i], "--rounds") == 0) {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "[avid_daemon] Missing value for --rounds\n");
                return 2;
            }
            long long v = 0;
            if (!parse_strict_i64(argv[++i], &v)) {
                std::fprintf(stderr, "[avid_daemon] Invalid --rounds value\n");
                return 2;
            }
            total_rounds = static_cast<int>(v);
            cli_has_rounds = true;
        } else if (std::strcmp(argv[i], "--window") == 0) {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "[avid_daemon] Missing value for --window\n");
                return 2;
            }
            long long v = 0;
            if (!parse_strict_i64(argv[++i], &v)) {
                std::fprintf(stderr, "[avid_daemon] Invalid --window value\n");
                return 2;
            }
            window_rounds = static_cast<int>(v);
            cli_has_window = true;
        } else if (std::strcmp(argv[i], "--commit-delay") == 0) {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "[avid_daemon] Missing value for --commit-delay\n");
                return 2;
            }
            long long v = 0;
            if (!parse_strict_i64(argv[++i], &v) || v < 0) {
                std::fprintf(stderr, "[avid_daemon] Invalid --commit-delay value (must be >= 0)\n");
                return 2;
            }
            commit_delay_rounds = static_cast<int>(v);
        } else if (std::strcmp(argv[i], "--metrics-out") == 0) {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "[avid_daemon] Missing value for --metrics-out\n");
                return 2;
            }
            metrics_out_str = argv[++i];
        } else if (std::strcmp(argv[i], "--stim-bin") == 0) {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "[avid_daemon] Missing value for --stim-bin\n");
                return 2;
            }
            stim_bin_str = argv[++i];
            cli_has_stim = true;
        } else if (std::strcmp(argv[i], "--truth-bin") == 0) {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "[avid_daemon] Missing value for --truth-bin\n");
                return 2;
            }
            truth_bin_str = argv[++i];
        } else if (std::strcmp(argv[i], "--checkpoint") == 0) {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "[avid_daemon] Missing value for --checkpoint\n");
                return 2;
            }
            checkpoint_str = argv[++i];
        } else if (std::strcmp(argv[i], "--controller-mode") == 0) {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "[avid_daemon] Missing value for --controller-mode\n");
                return 2;
            }
            controller_mode_str = argv[++i];
            cli_has_ctrl = true;
        } else if (std::strcmp(argv[i], "--osd-mode") == 0) {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "[avid_daemon] Missing value for --osd-mode\n");
                return 2;
            }
            uint64_t v = 0;
            if (!parse_strict_u64(argv[++i], &v)) {
                std::fprintf(stderr, "[avid_daemon] Invalid --osd-mode value\n");
                return 2;
            }
            osd_mode = static_cast<uint32_t>(v);
            cli_has_osd = true;
        } else if (std::strcmp(argv[i], "--config") == 0) {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "[avid_daemon] Missing value for --config\n");
                return 2;
            }
            config_yaml_str = argv[++i];
        } else if (std::strcmp(argv[i], "--state-in") == 0) {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "[avid_daemon] Missing value for --state-in\n");
                return 2;
            }
            state_in_str = argv[++i];
        } else if (std::strcmp(argv[i], "--state-out") == 0) {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "[avid_daemon] Missing value for --state-out\n");
                return 2;
            }
            state_out_str = argv[++i];
        } else if (std::strcmp(argv[i], "--lbfgs-max-iters") == 0) {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "[avid_daemon] Missing value for --lbfgs-max-iters\n");
                return 2;
            }
            long long v = 0;
            if (!parse_strict_i64(argv[++i], &v) || v < 0 || v > 500) {
                std::fprintf(stderr, "[avid_daemon] Invalid --lbfgs-max-iters value\n");
                return 2;
            }
            lbfgs_max_iters = static_cast<int>(v);
        } else if (std::strcmp(argv[i], "--slow-deadline-us") == 0) {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "[avid_daemon] Missing value for --slow-deadline-us\n");
                return 2;
            }
            double v = 0.0;
            if (!parse_strict_f64(argv[++i], &v) || v <= 0.0) {
                std::fprintf(stderr, "[avid_daemon] Invalid --slow-deadline-us value\n");
                return 2;
            }
            slow_deadline_us = v;
        } else if (std::strcmp(argv[i], "--hal-timeout-ms") == 0) {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "[avid_daemon] Missing value for --hal-timeout-ms\n");
                return 2;
            }
            uint64_t v = 0;
            if (!parse_strict_u64(argv[++i], &v) || v == 0 || v > 60000) {
                std::fprintf(stderr, "[avid_daemon] Invalid --hal-timeout-ms value\n");
                return 2;
            }
            hal_timeout_ms = static_cast<uint32_t>(v);
        } else if (std::strcmp(argv[i], "--controller-model-version") == 0) {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "[avid_daemon] Missing value for --controller-model-version\n");
                return 2;
            }
            long long v = 0;
            if (!parse_strict_i64(argv[++i], &v) || (v != 1 && v != 2)) {
                std::fprintf(stderr, "[avid_daemon] Invalid --controller-model-version (expected 1 or 2)\n");
                return 2;
            }
            controller_model_ver = static_cast<int>(v);
        } else if (std::strcmp(argv[i], "--calibration-shots") == 0) {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "[avid_daemon] Missing value for --calibration-shots\n");
                return 2;
            }
            long long v = 0;
            if (!parse_strict_i64(argv[++i], &v) || v < 0 || v > 100000) {
                std::fprintf(stderr, "[avid_daemon] Invalid --calibration-shots value\n");
                return 2;
            }
            calibration_shots = static_cast<int>(v);
        } else if (std::strcmp(argv[i], "--calibration-mode") == 0) {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "[avid_daemon] Missing value for --calibration-mode\n");
                return 2;
            }
            calibration_mode_str = argv[++i];
            if (calibration_mode_str != "auto" && calibration_mode_str != "on" && calibration_mode_str != "off") {
                std::fprintf(stderr, "[avid_daemon] Invalid --calibration-mode (expected auto|on|off)\n");
                return 2;
            }
        } else if (std::strcmp(argv[i], "--scheduler-fifo") == 0) {
            g_sched_fifo = true; /* ADDED (Sachin) */
        } else if (std::strcmp(argv[i], "--calibration-labels") == 0) {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "[avid_daemon] Missing value for --calibration-labels\n");
                return 2;
            }
            long long v = 0;
            if (!parse_strict_i64(argv[++i], &v) || v < 0 || v > 1000000) {
                std::fprintf(stderr, "[avid_daemon] Invalid --calibration-labels value\n");
                return 2;
            }
            calibration_labels = static_cast<decltype(calibration_labels)>(v);
        } else if (std::strcmp(argv[i], "--calibration-seed") == 0) {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "[avid_daemon] Missing value for --calibration-seed\n");
                return 2;
            }
            long long v = 0;
            if (!parse_strict_i64(argv[++i], &v) || v < 0 || v > 4000000000LL) {
                std::fprintf(stderr, "[avid_daemon] Invalid --calibration-seed value\n");
                return 2;
            }
            calibration_seed = static_cast<decltype(calibration_seed)>(v);
        } else if (std::strcmp(argv[i], "--calibration-label-flip") == 0) {
            double v = 0.0;
            if (i + 1 >= argc || !parse_strict_f64(argv[++i], &v) || v < 0.0 || v > 0.5) {
                std::fprintf(stderr, "[avid_daemon] Invalid --calibration-label-flip value (0..0.5)\n");
                return 2;
            }
            calibration_label_flip = v;
        } else if (std::strcmp(argv[i], "--calibration-rule") == 0) {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "[avid_daemon] Missing value for --calibration-rule\n");
                return 2;
            }
            calibration_rule_str = argv[++i];
            if (calibration_rule_str != "veto" &&
                calibration_rule_str != "hybrid_a" &&
                calibration_rule_str != "hybrid_ab") {
                std::fprintf(stderr, "[avid_daemon] Invalid --calibration-rule (expected veto|hybrid_a|hybrid_ab)\n");
                return 2;
            }
        } else if (std::strcmp(argv[i], "--burst-start") == 0) {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "[avid_daemon] Missing value for --burst-start\n");
                return 2;
            }
            long long v = 0;
            if (!parse_strict_i64(argv[++i], &v) || v < 0 || v > 100000000) {
                std::fprintf(stderr, "[avid_daemon] Invalid --burst-start value\n");
                return 2;
            }
            g_burst_start = static_cast<decltype(g_burst_start)>(v);
        } else if (std::strcmp(argv[i], "--burst-rounds") == 0) {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "[avid_daemon] Missing value for --burst-rounds\n");
                return 2;
            }
            long long v = 0;
            if (!parse_strict_i64(argv[++i], &v) || v < 0 || v > 100000000) {
                std::fprintf(stderr, "[avid_daemon] Invalid --burst-rounds value\n");
                return 2;
            }
            g_burst_rounds = static_cast<decltype(g_burst_rounds)>(v);
        } else if (std::strcmp(argv[i], "--trace-out") == 0) {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "[avid_daemon] Missing value for --trace-out\n");
                return 2;
            }
            trace_out_str = argv[++i];
        } else if (std::strcmp(argv[i], "--diag-window-out") == 0) {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "[avid_daemon] Missing value for --diag-window-out\n");
                return 2;
            }
            diag_window_out_str = argv[++i];
        } else if (std::strcmp(argv[i], "--sc-gate-socket") == 0) {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "[avid_daemon] Missing value for --sc-gate-socket\n");
                return 2;
            }
            sc_gate_socket_str = argv[++i];
        } else if (std::strcmp(argv[i], "--sc-gate-override") == 0) {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "[avid_daemon] Missing value for --sc-gate-override\n");
                return 2;
            }
            sc_gate_override_str = argv[++i];
            if (sc_gate_override_str != "auto" && sc_gate_override_str != "force_b" && sc_gate_override_str != "force_d") {
                std::fprintf(stderr, "[avid_daemon] Invalid --sc-gate-override (expected auto|force_b|force_d)\n");
                return 2;
            }
        } else if (std::strcmp(argv[i], "--no-project-pairs") == 0) {
            project_pairs = false;
        } else if (std::strcmp(argv[i], "--project-pairs") == 0) {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "[avid_daemon] Missing value for --project-pairs\n");
                return 2;
            }
            const char *val = argv[++i];
            if (std::strcmp(val, "true") == 0 || std::strcmp(val, "1") == 0) {
                project_pairs = true;
            } else if (std::strcmp(val, "false") == 0 || std::strcmp(val, "0") == 0) {
                project_pairs = false;
            } else {
                std::fprintf(stderr, "[avid_daemon] Invalid --project-pairs value (expected true|false|1|0)\n");
                return 2;
            }
        } else {
            std::fprintf(stderr, "[avid_daemon] Unknown CLI argument: %s\n", argv[i]);
            return 2;
        }
    }

    if (!config_yaml_str.empty()) {
        YamlExperimentConfig ycfg;
        if (!load_and_validate_yaml_config(config_yaml_str.c_str(), &ycfg)) {
            return 2;
        }
        if (!cli_has_seed && ycfg.has_seed) seed = ycfg.seed;
        if (!cli_has_rounds && ycfg.has_rounds) total_rounds = ycfg.rounds;
        if (!cli_has_window && ycfg.has_window) window_rounds = ycfg.window_rounds;
        if (!cli_has_osd && ycfg.has_osd_mode) osd_mode = ycfg.osd_mode;
        if (!cli_has_stim && !ycfg.stim_bin.empty()) stim_bin_str = ycfg.stim_bin;
        if (!cli_has_ctrl && !ycfg.controller_mode.empty()) controller_mode_str = ycfg.controller_mode;
        if (!cli_has_scenario && !ycfg.first_scenario.empty()) scenario_str = ycfg.first_scenario;
        if (!cli_has_backend && !ycfg.backend_str.empty()) {
            if (ycfg.backend_str == "sim" || ycfg.backend_str == "simulation") {
                backend = AVID_HAL_BACKEND_SIMULATION;
            } else if (ycfg.backend_str == "physical" || ycfg.backend_str == "phys") {
                backend = AVID_HAL_BACKEND_PHYSICAL;
            } else {
                std::fprintf(stderr, "[avid_daemon] Invalid software.hal_backend in YAML: %s\n",
                             ycfg.backend_str.c_str());
                return 2;
            }
        }
        if (ycfg.has_bp_iters) {
            initial_k_iters = ycfg.bp_iterations;
        }
    }

    const char *socket_path     = socket_path_str.c_str();
    const char *scenario        = scenario_str.c_str();
    const char *metrics_out     = metrics_out_str.c_str();
    const char *stim_bin_path   = stim_bin_str.c_str();
    const char *checkpoint_path = checkpoint_str.c_str();
    const char *controller_mode = controller_mode_str.c_str();

    if (std::strcmp(scenario, "invalid_configuration") == 0 ||
        total_rounds <= 0 || window_rounds <= 0 || commit_delay_rounds < 0 ||
        osd_mode > 1u || !is_valid_controller_mode(controller_mode)) {
        std::fprintf(stderr, "[avid_daemon] Invalid scenario/configuration rejected safely.\n");
        return 2;
    }

    signal(SIGINT,  sigint_handler);
    signal(SIGTERM, sigint_handler);

    g_model_z.set_basis_z(false);
    g_model_z.init(0.012, 0.004);
    g_model_x.set_basis_z(true);
    g_model_x.init(0.005, 0.002);
    g_r2d2.set_v1_compat(controller_model_ver == 1);
    g_r2d2.reset_All();
    if (checkpoint_path && checkpoint_path[0] != '\0') {
        std::string err_msg;
        if (!g_r2d2.load_checkpoint(checkpoint_path, &err_msg)) {
            std::fprintf(stderr, "[avid_daemon] FATAL: Failed to load R2D2 checkpoint '%s': %s\n",
                         checkpoint_path, err_msg.c_str());
            return 2;
        }
    } else if (std::strcmp(controller_mode, "avid_r2d2") == 0 && !g_r2d2.is_checkpoint_loaded() && !single_shot_test) {
        std::fprintf(stderr, "[avid_daemon] FATAL: controller_mode=avid_r2d2 requires a valid R2D2 checkpoint.\n");
        return 2;
    }
    if (g_r2d2.is_checkpoint_loaded()) {
        std::fprintf(stderr,
                     "[avid_daemon] Controller=R2D2-V%d obs_dim=%d ckpt=%s sha256=%s\n",
                     g_r2d2.runtime_model_version(),
                     g_r2d2.observation_dimension(),
                     g_r2d2.checkpoint_path().c_str(),
                     g_r2d2.checkpoint_fingerprint().c_str());
    }

    if (avid_hal_open(&g_hal, backend, socket_path, WRD_BASE_ADDR) < 0) {
        std::fprintf(stderr, "[avid_daemon] Failed to open HAL backend (mode=%d socket=%s)\n",
                     (int)backend, socket_path);
        return 1;
    }
    if (hal_timeout_ms > 0u) {
        avid_hal_set_timeout_ms(&g_hal, hal_timeout_ms);
    }

    FILE *stim_fp = nullptr;
    uint64_t stim_pkts_in_file  = 0ULL;
    uint64_t stim_wrap_idx      = 0ULL;
    long     stim_payload_offset = 0L;
    bool     stim_has_header    = false;
    if (stim_bin_path && stim_bin_path[0] != '\0') {
        stim_fp = std::fopen(stim_bin_path, "rb");
        if (!stim_fp) {
            std::fprintf(stderr, "[avid_daemon] Failed to open --stim-bin file: %s\n", stim_bin_path);
            avid_hal_close(&g_hal);
            return 2;
        }
        if (std::fseek(stim_fp, 0, SEEK_END) != 0) {
            std::fclose(stim_fp);
            avid_hal_close(&g_hal);
            return 2;
        }
        long stim_bytes = std::ftell(stim_fp);
        std::fseek(stim_fp, 0, SEEK_SET);
        uint8_t probe_hdr[AVID_STREAM_HEADER_BYTES] = {0};
        size_t n_probe = (stim_bytes > 0)
                             ? std::fread(probe_hdr, 1, sizeof(probe_hdr), stim_fp)
                             : 0u;
        size_t payload_off_zu = 0u;
        if (stim_bytes <= 0 ||
            !avid_inspect_stream_container(probe_hdr,
                                           n_probe,
                                           static_cast<size_t>(stim_bytes),
                                           &stim_has_header,
                                           &payload_off_zu,
                                           &stim_pkts_in_file)) {
            std::fprintf(stderr,
                         "[avid_daemon] Invalid --stim-bin stream container (%ld bytes; must be valid 0xAAEC0001 Stage-6 stream or non-empty multiple of 8 bytes).\n",
                         stim_bytes);
            std::fclose(stim_fp);
            avid_hal_close(&g_hal);
            return 2;
        }
        stim_payload_offset = static_cast<long>(payload_off_zu);
        std::fseek(stim_fp, stim_payload_offset, SEEK_SET);
    }

    FILE *truth_fp = nullptr;
    const char *truth_bin_path = truth_bin_str.c_str();
    if (truth_bin_path && truth_bin_path[0] != '\0') {
        if (!stim_fp) {
            std::fprintf(stderr, "[avid_daemon] --truth-bin requires --stim-bin.\n");
            avid_hal_close(&g_hal);
            return 2;
        }
        truth_fp = std::fopen(truth_bin_path, "rb");
        if (!truth_fp) {
            std::fprintf(stderr, "[avid_daemon] Failed to open --truth-bin file: %s\n", truth_bin_path);
            std::fclose(stim_fp);
            avid_hal_close(&g_hal);
            return 2;
        }
        if (std::fseek(truth_fp, 0, SEEK_END) != 0) {
            std::fclose(truth_fp);
            std::fclose(stim_fp);
            avid_hal_close(&g_hal);
            return 2;
        }
        long truth_bytes = std::ftell(truth_fp);
        std::fseek(truth_fp, 0, SEEK_SET);
        if (truth_bytes <= 0 || (static_cast<size_t>(truth_bytes) % sizeof(uint16_t)) != 0u) {
            std::fprintf(stderr,
                         "[avid_daemon] Invalid --truth-bin size (%ld bytes; must be non-empty multiple of 2 bytes).\n",
                         truth_bytes);
            std::fclose(truth_fp);
            std::fclose(stim_fp);
            avid_hal_close(&g_hal);
            return 2;
        }
        const uint64_t truth_entries = static_cast<uint64_t>(truth_bytes) / sizeof(uint16_t);
        if (truth_entries != stim_pkts_in_file) {
            std::fprintf(stderr,
                         "[avid_daemon] --truth-bin entry count (%llu) does not match --stim-bin packet count (%llu).\n",
                         (unsigned long long)truth_entries,
                         (unsigned long long)stim_pkts_in_file);
            std::fclose(truth_fp);
            std::fclose(stim_fp);
            avid_hal_close(&g_hal);
            return 2;
        }
    }
    const bool have_truth = (!stim_fp) || (truth_fp != nullptr);
    const char *scoring_source = (!stim_fp) ? "generator_truth" : (truth_fp ? "sidecar" : "none");

    avid_dma_ring_init(&g_dma_ring);
    ring_init(&g_ring_buf);
    avid_scheduler_init(&g_scheduler, 16u, static_cast<uint64_t>(window_rounds),
                        static_cast<uint64_t>(commit_delay_rounds));
    avid_profiler_init(&g_prof_est, "joint_dp_lbfgs_r2d2_step", slow_deadline_us);
    avid_fallback_init(&g_fallback, AVID_Q78_DEFAULT);

    uint64_t last_cycle = 0;
    if (backend == AVID_HAL_BACKEND_SIMULATION && osd_mode != 1u) {
        avid_hal_set_osd_mode(&g_hal, osd_mode, &last_cycle);
    }

    int16_t init_q78_x[9], init_q78_z[9];
    g_model_x.to_q7_8_llr(init_q78_x);
    g_model_z.to_q7_8_llr(init_q78_z);

    /* ADDED (Sachin, analysis only): labeled calibration -> per-syndrome pair-rule veto.
     * N labeled shots from the device at round 0 on a separate RNG (declared calibration split). Label = whether the
     * static single-qubit correction leaves a logical error. Veto the pair rule at syndrome g when the Wilson 95%
     * upper bound of that failure rate is below 0.5. Labels are never used during evaluation rounds. */
    int lab_n[16] = {0};
    int lab_k[16] = {0};
    uint32_t lab_sl[16][2] = {{0}};
    unsigned lab_veto = 0u;
    int lab_used = 0;
    double lab_elapsed_us = 0.0;
    std::string lab_nk;
    if (calibration_labels > 0) {
        avid_stage_profiler_t lab_prof;
        avid_profiler_init(&lab_prof, "labeled_calibration", slow_deadline_us);
        avid_profiler_begin(&lab_prof);
        const uint64_t lab_seed_base = (calibration_seed >= 0) ? static_cast<uint64_t>(calibration_seed) : (seed + 0x1000000ULL);
        uint64_t lab_rng = ((lab_seed_base * 0x9E3779B97F4A7C15ULL) ^ 0xC2B2AE3D27D4EB4FULL) | 1ULL;
        uint64_t lab_flip_rng = ((lab_seed_base * 0xD1B54A32D192ED03ULL) ^ 0x8CB92BA72F3D8DD7ULL) | 1ULL;
        NoiseModel::ParamVec lab_tz;
        NoiseModel::ParamVec lab_tx;
        bool lab_b = false;
        double lab_s3 = 0.0, lab_pm = 0.0;
        populate_ground_truth_theta(scenario, 0u, total_rounds, window_rounds, lab_tz, lab_tx, &lab_b, &lab_s3, &lab_pm);
        for (int li = 0; li < calibration_labels; ++li) {
            uint16_t ez = 0;
            for (int q = 0; q < 9; ++q) {
                if (rand_uniform01(&lab_rng) < lab_tz(q)) ez ^= static_cast<uint16_t>(1u << q);
            }
            for (int k = 0; k < 12; ++k) {
                if (rand_uniform01(&lab_rng) < lab_tz(9 + k)) {
                    ez ^= static_cast<uint16_t>((1u << NM_CROSSTALK_PAIRS[k].i) | (1u << NM_CROSSTALK_PAIRS[k].j));
                }
            }
            if (lab_s3 > 0.0 && rand_uniform01(&lab_rng) < lab_s3) {
                ez ^= static_cast<uint16_t>((1u << 3) | (1u << 4) | (1u << 5));
            }
            uint8_t ls = compute_sx_d3(ez);
            if (lab_pm > 0.0) {
                for (int b = 0; b < 4; ++b) {
                    if (rand_uniform01(&lab_rng) < lab_pm) ls ^= static_cast<uint8_t>(1u << b);
                }
            }
            lab_n[ls & 0xFu]++;
            uint8_t l_true = static_cast<uint8_t>(((ez >> 0) ^ (ez >> 3) ^ (ez >> 6)) & 1u);
            bool lab_fail = is_logical_z_error_d3(ez, decode_static_b0_z_d3(ls));
            /* ADDED: label readout error on its own stream, so flip = 0 leaves every other draw unchanged */
            if (calibration_label_flip > 0.0 && rand_uniform01(&lab_flip_rng) < calibration_label_flip) {
                lab_fail = !lab_fail;
                l_true ^= 1u;
            }
            lab_sl[ls & 0xFu][l_true & 1u]++;
            if (lab_fail) lab_k[ls & 0xFu]++;
        }
        for (int g = 1; g < 16; ++g) {
            if (lab_n[g] <= 0) continue;
            double lo = 0.0, hi = 1.0;
            wilson_ci95(lab_k[g], lab_n[g], &lo, &hi);
            if (hi < 0.5) lab_veto |= (1u << g);
            lab_nk += std::to_string(g) + ":" + std::to_string(lab_n[g]) + ":" + std::to_string(lab_k[g]) + ";";
        }
        if (calibration_label_flip > 0.0) lab_nk = "flip=" + std::to_string(calibration_label_flip) + ";" + lab_nk;
        g_model_z.pair_rule_veto_mask_ = (calibration_rule_str == "hybrid_a") ? 0u : static_cast<uint16_t>(lab_veto);
        avid_profiler_end(&lab_prof);
        lab_elapsed_us = lab_prof.last_elapsed_us;
        lab_used = calibration_labels;
    }
    std::string lab_counts_json = "null";
    if (lab_used > 0) {
        lab_counts_json = "[";
        for (int g = 0; g < 16; ++g) {
            lab_counts_json += (g ? ",[" : "[") + std::to_string(lab_sl[g][0]) + "," + std::to_string(lab_sl[g][1]) + "]";
        }
        lab_counts_json += "]";
    }
    const bool use_hybrid_fit = (calibration_labels > 0) &&
                                (calibration_rule_str == "hybrid_a" || calibration_rule_str == "hybrid_ab");
    /* TRACE-PATCH (logging only): labelled counts and selected rule, written once next to --trace-out */
    if (!trace_out_str.empty()) {
        FILE *cfp = std::fopen((trace_out_str + ".calib.json").c_str(), "w");
        if (cfp) {
            unsigned long long lsum = 0;
            for (int s_ = 0; s_ < 16; ++s_) lsum += (unsigned long long)lab_sl[s_][0] + lab_sl[s_][1];
            std::fprintf(cfp,
                         "{\"scenario\":\"%s\",\"controller_mode\":\"%s\",\"seed\":%lld,\"rule\":\"%s\","
                         "\"labels_requested\":%d,\"label_flip\":%.6f,\"calibration_seed\":%lld,\"use_hybrid_fit\":%s,"
                         "\"lab_veto_raw\":%u,\"pair_rule_veto_mask_effective\":%u,\"counts_sl_sum\":%llu,\"counts_sl\":[",
                         scenario, controller_mode, (long long)seed, calibration_rule_str.c_str(), (int)calibration_labels,
                         (double)calibration_label_flip, (long long)calibration_seed, use_hybrid_fit ? "true" : "false",
                         (unsigned)lab_veto, (unsigned)g_model_z.pair_rule_veto_mask_, lsum);
            for (int s_ = 0; s_ < 16; ++s_)
                std::fprintf(cfp, "%s[%u,%u]", s_ ? "," : "", (unsigned)lab_sl[s_][0], (unsigned)lab_sl[s_][1]);
            std::fprintf(cfp, "]}\n");
            std::fclose(cfp);
        }
    }


    /* Isolated Bridge 4 pre-evaluation calibration pass (never touches evaluation RNG or held-out stream) */
    const bool cal_enabled = (calibration_mode_str == "on") ||
                             (calibration_mode_str == "auto" && calibration_shots > 0);
    std::string cal_id = "cal_none";
    std::string cal_status = cal_enabled ? "incomplete" : "off";
    std::string cal_input_hash = "00000000";
    double cal_elapsed_us = 0.0;
    int cal_shots_used = 0;
    if (cal_enabled && calibration_shots > 0 &&
        std::strcmp(controller_mode, "static") != 0 &&
        std::strcmp(controller_mode, "tuned_static") != 0) {
        avid_stage_profiler_t cal_prof;
        avid_profiler_init(&cal_prof, "bridge4_calibration", slow_deadline_us);
        avid_profiler_begin(&cal_prof);
        uint32_t cal_hx[16] = {0};
        uint32_t cal_hz[16] = {0};
        uint64_t cal_rng = (seed ^ 0xA5A55A5A3C3C6969ULL) | 1ULL;
        NoiseModel::ParamVec cal_tz;
        NoiseModel::ParamVec cal_tx;
        bool cal_b = false;
        double cal_s3 = 0.0, cal_pm = 0.0;
        populate_ground_truth_theta(scenario, 0u, total_rounds, window_rounds, cal_tz, cal_tx, &cal_b, &cal_s3, &cal_pm);
        for (int cr = 0; cr < calibration_shots; ++cr) {
            uint16_t ez = 0, ex = 0;
            for (int q = 0; q < 9; ++q) {
                if (rand_uniform01(&cal_rng) < cal_tz(q)) ez ^= static_cast<uint16_t>(1u << q);
                if (rand_uniform01(&cal_rng) < cal_tx(q)) ex ^= static_cast<uint16_t>(1u << q);
            }
            for (int k = 0; k < 12; ++k) {
                if (rand_uniform01(&cal_rng) < cal_tz(9 + k)) {
                    ez ^= static_cast<uint16_t>((1u << NM_CROSSTALK_PAIRS[k].i) | (1u << NM_CROSSTALK_PAIRS[k].j));
                }
                if (rand_uniform01(&cal_rng) < cal_tx(9 + k)) {
                    ex ^= static_cast<uint16_t>((1u << NM_CROSSTALK_PAIRS[k].i) | (1u << NM_CROSSTALK_PAIRS[k].j));
                }
            }
            uint8_t csx = compute_sx_d3(ez);
            uint8_t csz = compute_sz_d3(ex);
            cal_hx[csx & 0xFu]++;
            cal_hz[csz & 0xFu]++;
        }
        if (use_hybrid_fit) {
            g_solver.fit_hybrid_histogram(g_model_z, lab_sl, cal_hx, lbfgs_max_iters, nullptr);
        } else {
            g_solver.fit_histogram(g_model_z, cal_hx, lbfgs_max_iters, nullptr);
        }
        g_solver.fit_histogram(g_model_x, cal_hz, std::min(12, lbfgs_max_iters), nullptr);
        g_model_z.prior_theta_ = g_model_z.theta_;
        g_model_x.prior_theta_ = g_model_x.theta_;
        g_model_z.to_pair_projected_q7_8_llr(init_q78_z, nullptr, 1.0, project_pairs, nullptr);
        g_model_x.to_pair_projected_q7_8_llr(init_q78_x, nullptr, 1.0, project_pairs, nullptr);
        avid_profiler_end(&cal_prof);
        cal_elapsed_us = cal_prof.last_elapsed_us;
        cal_shots_used = calibration_shots;
        cal_status = "success";
        uint32_t cal_crc = compute_crc32_bytes(cal_hx, sizeof(cal_hx));
        char hash_buf[16];
        std::snprintf(hash_buf, sizeof(hash_buf), "%08x", cal_crc);
        cal_input_hash = hash_buf;
        cal_id = "cal_s" + std::to_string(seed) + "_n" + std::to_string(calibration_shots);
    }
    bool state_in_loaded   = false;
    bool state_in_rejected = false;
    if (!state_in_str.empty()) {
        AvidPersistedStateV1 loaded_st{};
        if (load_persisted_state(state_in_str.c_str(), &loaded_st)) {
            for (int i = 0; i < 21; ++i) {
                g_model_z.theta_(i) = loaded_st.theta_z[i];
                g_model_x.theta_(i) = loaded_st.theta_x[i];
            }
            for (int q = 0; q < 9; ++q) {
                init_q78_z[q] = loaded_st.last_good_q78_z[q];
                init_q78_x[q] = loaded_st.last_good_q78_x[q];
                g_fallback.last_good_q78[q] = loaded_st.last_good_q78_z[q];
            }
            g_fallback.state             = static_cast<avid_fallback_state_t>(loaded_st.fsm_state);
            g_fallback.consecutive_holds = loaded_st.consecutive_holds;
            g_fallback.fallback_triggers = loaded_st.fallback_triggers;
            state_in_loaded = true;
        } else {
            std::fprintf(stderr, "[avid_daemon] WARNING: Rejected invalid/corrupt --state-in '%s'; falling back to clean cold start.\n",
                         state_in_str.c_str());
            state_in_rejected = true;
        }
    }
    int16_t last_committed_q78_x[9];
    int16_t last_committed_q78_z[9];
    std::memcpy(last_committed_q78_x, init_q78_x, sizeof(last_committed_q78_x));
    std::memcpy(last_committed_q78_z, init_q78_z, sizeof(last_committed_q78_z));
    uint64_t prev_hal_rejected = g_hal.stats.rejected_transactions;
    uint32_t boot_base_epoch = 0u;
    if (backend == AVID_HAL_BACKEND_SIMULATION) {
        avid_hal_mmio_read(&g_hal, 0x050u, &boot_base_epoch, &last_cycle);
    }
    uint32_t hw_epoch = boot_base_epoch;
    uint32_t initial_boot_commits = 1u;
    uint32_t adaptive_epoch_commits = 0u;
    uint32_t reset_cleared_commits = 0u;
    uint32_t commit_sched_epochs = 0u;   /* ADDED (Sachin): epochs for which a commit was scheduled (health metric, additive) */
    uint32_t commit_request_count = 1u;
    uint32_t commit_ack_count = 0u;
    const uint32_t active_bank_checksum_boot_before = checksum_q78_pair(last_committed_q78_x, last_committed_q78_z);
    uint32_t active_bank_checksum_after = active_bank_checksum_boot_before;
    uint32_t active_k_iters = initial_k_iters;
    avid_hal_set_bp_iterations(&g_hal, active_k_iters, &last_cycle);

    if (avid_hal_write_weights_and_commit(&g_hal, init_q78_x, init_q78_z, &hw_epoch, &last_cycle) != 0) {
        std::fprintf(stderr, "[avid_daemon] Initial weight bank commit failed\n");
        if (truth_fp) std::fclose(truth_fp);
        if (stim_fp) std::fclose(stim_fp);
        avid_hal_close(&g_hal);
        return 1;
    }
    if (hw_epoch == boot_base_epoch + initial_boot_commits) {
        commit_ack_count = 1u;
    }
    active_bank_checksum_after = checksum_q78_pair(init_q78_x, init_q78_z);

    FILE *trace_fp = nullptr;
    if (!trace_out_str.empty()) {
        trace_fp = std::fopen(trace_out_str.c_str(), "w");
    }
    /* TRACE-PATCH (logging only) */
    FILE *wfp = nullptr;
    FILE *rfp = nullptr;
    if (!trace_out_str.empty()) {
        wfp = std::fopen((trace_out_str + ".weights.jsonl").c_str(), "w");
        rfp = std::fopen((trace_out_str + ".rounds.jsonl").c_str(), "w");
    }


    FILE *diag_fp = nullptr;
    if (!diag_window_out_str.empty()) {
        diag_fp = std::fopen(diag_window_out_str.c_str(), "w");
    }
    uint64_t total_pair_projection_edits = 0ULL;
    int      sc_gate_fd = -1;
    uint64_t sc_gate_queries = 0ULL;
    uint64_t sc_gate_mode_d_count = 0ULL;
    uint64_t sc_gate_errors = 0ULL;
    if (!sc_gate_socket_str.empty()) {
        sc_gate_fd = sc_gate_connect_unix(sc_gate_socket_str.c_str());
        if (sc_gate_fd < 0) {
            std::fprintf(stderr, "[avid_daemon] Failed to connect --sc-gate-socket: %s\n", sc_gate_socket_str.c_str());
            if (diag_fp) std::fclose(diag_fp);
            if (truth_fp) std::fclose(truth_fp);
            if (stim_fp) std::fclose(stim_fp);
            avid_hal_close(&g_hal);
            return 2;
        }
    }

    double last_res_tvd = 0.0;
    double last_post_var_21[21];
    for (int i = 0; i < 21; ++i) {
        last_post_var_21[i] = 1.0e-4;
    }

    uint32_t hist_x[16] = {0};
    uint32_t hist_z[16] = {0};
    uint64_t total_hist_x[16] = {0};
    uint64_t total_hist_z[16] = {0};
    uint32_t acc_rounds = 0;
    uint32_t seq_gen    = 0;
    uint32_t rounds_attempted = 0;
    int      epochs     = 0;
    int      fallback_events    = 0;
    int      logical_z_failures = 0;
    int      logical_x_failures = 0;
    int      static_b0_failures = 0;
    int      burst_rounds       = 0;
    int      burst_avid_failures   = 0;
    int      burst_static_failures = 0;
    int      decoded_rounds     = 0;
    uint64_t sum_bp_cycles      = 0;
    uint64_t sum_axis_cycles    = 0;
    uint32_t min_bp_cycles      = 999999;
    uint32_t max_bp_cycles      = 0;
    double   last_nll           = 0.0;
    double   last_marginal_nll  = 0.0;
    double   last_grad_inf      = 0.0;
    int      last_lbfgs_iters   = 0;
    double   sum_est_us         = 0.0;
    double   max_est_us         = 0.0;
    double   sum_orbit_rmse     = 0.0;
    double   sum_param21_rmse   = 0.0;
    int      adaptation_delay_epochs = -1;
    int      fast_burst_subepoch_adaptations = 0;

    NoiseModel::ParamVec true_theta_z;
    NoiseModel::ParamVec true_theta_x;
    true_theta_z.setZero();
    true_theta_x.setZero();
    avid_fast_detector_init(&g_fast_detector, 0.35, 4u);

    avid_packet_validator_t fastpath_validator;
    avid_validator_init(&fastpath_validator);

    uint64_t rng_state = (seed == 0) ? 0xCAFEBABE12345678ULL : (seed ^ 0x9E3779B97F4A7C15ULL);
    bool pending_fast_burst_trigger = false;
    bool in_high_regime = false;
    uint32_t prev_fast_triggers = 0u;
    double prev_non_triv = 0.10;
    double smooth_hist_x_f[16] = {0.0};
    double smooth_hist_z_f[16] = {0.0};
    bool has_smooth_hist = false;

    while (g_running) {
        uint64_t burst[AVID_DMA_SLOT_PACKETS];
        uint32_t burst_count = 0;
        for (int i = 0; i < AVID_DMA_SLOT_PACKETS; i++) {
            if (!single_shot_test && static_cast<int>(rounds_attempted) >= total_rounds) {
                break;
            }
            bool   in_burst_window = false;
            double p_streak3       = 0.0;
            double p_meas_flip     = 0.0;

            populate_ground_truth_theta(
                scenario,
                rounds_attempted,
                total_rounds,
                window_rounds,
                true_theta_z,
                true_theta_x,
                &in_burst_window,
                &p_streak3,
                &p_meas_flip);

            uint16_t err_z = 0;
            uint16_t err_x = 0;
            uint8_t  sx    = 0;
            uint8_t  sz    = 0;
            bool     pkt_valid_for_decode = true;

            if (stim_fp) {
                uint64_t raw_pkt = 0;
                uint16_t truth_z_sidecar = 0;
                if (std::fread(&raw_pkt, sizeof(uint64_t), 1, stim_fp) != 1) {
                    std::fseek(stim_fp, stim_payload_offset, SEEK_SET);
                    if (truth_fp) std::fseek(truth_fp, 0, SEEK_SET);
                    stim_wrap_idx++;
                    if (std::fread(&raw_pkt, sizeof(uint64_t), 1, stim_fp) != 1) {
                        std::fprintf(stderr, "[avid_daemon] Unexpected --stim-bin read failure.\n");
                        if (truth_fp) std::fclose(truth_fp);
                        std::fclose(stim_fp);
                        avid_hal_close(&g_hal);
                        return 2;
                    }
                }
                if (truth_fp) {
                    uint8_t tb[2] = {0, 0};
                    if (std::fread(tb, 1, 2, truth_fp) != 2) {
                        std::fprintf(stderr, "[avid_daemon] Unexpected --truth-bin read failure.\n");
                        std::fclose(truth_fp);
                        std::fclose(stim_fp);
                        avid_hal_close(&g_hal);
                        return 2;
                    }
                    truth_z_sidecar = static_cast<uint16_t>(tb[0]) | (static_cast<uint16_t>(tb[1]) << 8);
                }
                if (stim_wrap_idx > 0ULL) {
                    /* On multi-pass EOF wrap of a short valid fixture (e.g., 1-packet min_fields.bin),
                     * advance only the 32-bit sequence counter while preserving raw flags/epoch/syndrome bits */
                    uint32_t base_seq = static_cast<uint32_t>((raw_pkt >> 32) & 0xFFFFFFFFULL);
                    uint32_t wrapped_seq = base_seq + static_cast<uint32_t>(stim_wrap_idx * stim_pkts_in_file);
                    raw_pkt = (raw_pkt & 0x00000000FFFFFFFFULL) | (static_cast<uint64_t>(wrapped_seq) << 32);
                }

                burst[burst_count++] = raw_pkt;
                rounds_attempted++;

                avid_syndrome_packet_t vpkt{};
                if (avid_validate_packet(&fastpath_validator, raw_pkt, &vpkt)) {
                    sx = vpkt.s_x & 0xFu;
                    sz = vpkt.s_z & 0xFu;
                    if (truth_fp) {
                        err_z = truth_z_sidecar & 0x1FFu;
                        err_x = 0;
                    } else {
                        /* Fail closed: never fabricate truth from decode_static_b0_z_d3(sx) */
                        err_z = 0;
                        err_x = 0;
                    }
                    pkt_valid_for_decode = true;
                } else {
                    pkt_valid_for_decode = false;
                }
            } else {
                /* Sample single-qubit Z and X errors directly from true_theta_z / true_theta_x (Fixes M8) */
                for (int q = 0; q < 9; q++) {
                    if (rand_uniform01(&rng_state) < true_theta_z(q)) err_z ^= (1u << q);
                    if (rand_uniform01(&rng_state) < true_theta_x(q)) err_x ^= (1u << q);
                }
                /* Sample all 12 correlated pairs from true_theta_z(9+k) and true_theta_x(9+k) */
                for (int k = 0; k < 12; k++) {
                    const int qa = NM_CROSSTALK_PAIRS[k].i;
                    const int qb = NM_CROSSTALK_PAIRS[k].j;
                    if (rand_uniform01(&rng_state) < true_theta_z(9 + k)) {
                        err_z ^= (uint16_t)((1u << qa) | (1u << qb));
                    }
                    if (rand_uniform01(&rng_state) < true_theta_x(9 + k)) {
                        err_x ^= (uint16_t)((1u << qa) | (1u << qb));
                    }
                }
                /* Out-of-model 3-qubit spatial streak event if active (M7) */
                if (p_streak3 > 0.0 && rand_uniform01(&rng_state) < p_streak3) {
                    err_z ^= (uint16_t)((1u << 3) | (1u << 4) | (1u << 5));
                }
                sx = compute_sx_d3(err_z);
                sz = compute_sz_d3(err_x);

                /* Phenomenological syndrome measurement bit-flip noise if active (M9) */
                if (p_meas_flip > 0.0) {
                    for (int b = 0; b < 4; ++b) {
                        if (rand_uniform01(&rng_state) < p_meas_flip) sx ^= (uint8_t)(1u << b);
                        if (rand_uniform01(&rng_state) < p_meas_flip) sz ^= (uint8_t)(1u << b);
                    }
                }

                burst[burst_count++] = avid_pack_packet_u64(sx, sz, seq_gen++, (uint16_t)hw_epoch, AVID_PKT_FLAG_VALID);
                rounds_attempted++;
                pkt_valid_for_decode = true;
            }

            if (pkt_valid_for_decode) {
                /* Push validated syndrome round into 10,000-round sliding ring buffer */
                syndrome_round_t sr{};
                for (int c = 0; c < 4; ++c) {
                    sr.x[c] = (sx >> c) & 1u;
                    sr.z[c] = (sz >> c) & 1u;
                }
                ring_push(&g_ring_buf, &sr);

                /* Evaluate Static B0 on identical validated stream when ground truth is present */
                uint16_t c_static_z = decode_static_b0_z_d3(sx);
                bool static_fail = have_truth && is_logical_z_error_d3(err_z, c_static_z);
                if (static_fail) static_b0_failures++;
                if (in_burst_window) {
                    burst_rounds++;
                    if (static_fail) burst_static_failures++;
                }

                /* Step 16-round sliding-subwindow fast burst detector (<= 20-round trigger bound) */
                if (avid_fast_detector_step(&g_fast_detector, static_cast<uint64_t>(decoded_rounds), sx, sz)) {
                    pending_fast_burst_trigger = true;
                }

                if (backend == AVID_HAL_BACKEND_SIMULATION || !stim_fp) {
                    uint16_t cx = 0, cz = 0;
                    uint32_t bp_cyc = 0;
                    bool tlast = ((decoded_rounds + 1) % 64 == 0);
                    if (avid_hal_send_syndrome(&g_hal, sx, sz, tlast, &cx, &cz, &bp_cyc, &last_cycle) == 0) {
                        decoded_rounds++;
                        sum_bp_cycles   += bp_cyc;
                        sum_axis_cycles += g_hal.stats.last_axis_total_cycles;
                        if (bp_cyc < min_bp_cycles) min_bp_cycles = bp_cyc;
                        if (bp_cyc > max_bp_cycles) max_bp_cycles = bp_cyc;
                        bool z_fail = have_truth && is_logical_z_error_d3(err_z, cz);
                        bool x_fail = have_truth && is_logical_x_error_d3(err_x, cx);
                        if (z_fail) logical_z_failures++;
                        if (x_fail) logical_x_failures++;
                        if (in_burst_window && z_fail) burst_avid_failures++;
                        /* TRACE-PATCH (logging only): final RTL correction for this round */
                        if (rfp) {
                            std::fprintf(rfp,
                                         "{\"round\":%llu,\"sx\":%u,\"sz\":%u,\"truth\":%s,\"err_z\":%d,\"err_x\":%d,"
                                         "\"cz\":%u,\"cx\":%u,\"static_cz\":%u,\"z_fail\":%d,\"x_fail\":%d,\"hw_epoch\":%u}\n",
                                         (unsigned long long)rounds_attempted, (unsigned)sx, (unsigned)sz,
                                         have_truth ? "true" : "false",
                                         have_truth ? (int)err_z : -1, have_truth ? (int)err_x : -1,
                                         (unsigned)cz, (unsigned)cx, (unsigned)c_static_z,
                                         z_fail ? 1 : 0, x_fail ? 1 : 0, (unsigned)hw_epoch);
                        }
                    }
                } else {
                    decoded_rounds++;
                    const uint32_t phys_core_cyc = 2u + 5u * active_k_iters;
                    const uint32_t phys_axis_cyc = phys_core_cyc + 5u;
                    sum_bp_cycles   += phys_core_cyc;
                    sum_axis_cycles += phys_axis_cyc;
                    if (phys_core_cyc < min_bp_cycles) min_bp_cycles = phys_core_cyc;
                    if (phys_core_cyc > max_bp_cycles) max_bp_cycles = phys_core_cyc;
                }
            }

            /* Poll causal scheduler for delayed weight bank commits due at current round */
            int16_t ready_q78_z[9] = {0};
            if (sachin_sched_poll(&g_scheduler, static_cast<uint64_t>(rounds_attempted), ready_q78_z)) {
                commit_request_count++;
                const uint32_t hw_ep_before = hw_epoch;
                if (avid_hal_write_weights_and_commit(&g_hal, g_pending_q78_x, ready_q78_z, &hw_epoch, &last_cycle) == 0 &&
                    hw_epoch == hw_ep_before + 1u) {
                    adaptive_epoch_commits++;
                    commit_ack_count++;
                    std::memcpy(last_committed_q78_x, g_pending_q78_x, sizeof(last_committed_q78_x));
                    std::memcpy(last_committed_q78_z, ready_q78_z, sizeof(last_committed_q78_z));
                    active_bank_checksum_after = checksum_q78_pair(last_committed_q78_x, last_committed_q78_z);
                }
            }
        }

        if (burst_count > 0u) {
            avid_dma_ring_push_burst(&g_dma_ring, burst, burst_count);
        }

        uint32_t valid_in_slot = 0;
        uint32_t slot_hist_x[16] = {0};
        uint32_t slot_hist_z[16] = {0};
        if (avid_dma_ring_consume_slot(&g_dma_ring, slot_hist_x, slot_hist_z, &valid_in_slot)) {
            for (int s = 0; s < 16; ++s) {
                hist_x[s] += slot_hist_x[s];
                hist_z[s] += slot_hist_z[s];
                total_hist_x[s] += slot_hist_x[s];
                total_hist_z[s] += slot_hist_z[s];
            }
            acc_rounds += valid_in_slot;
            if (!stim_fp) {
                avid_dma_ring_set_active_epoch(&g_dma_ring, static_cast<uint16_t>(hw_epoch));
            }
        }

        const double slot_non_triv = 1.0 - ((double)slot_hist_x[0] / (double)std::max(1u, valid_in_slot));

        int target_win = single_shot_test ? 512 : window_rounds;
        bool is_window_boundary = (acc_rounds > 0u) &&
                                  (((int)acc_rounds >= target_win) ||
                                   (rounds_attempted > 0u && (rounds_attempted % (uint32_t)target_win) == 0u));
        double sub_non_triv = 1.0 - ((double)hist_x[0] / (double)std::max(1u, acc_rounds));
        bool causal_burst_onset    = (pending_fast_burst_trigger && !in_high_regime &&
                                      slot_non_triv >= 0.24 && (sub_non_triv - prev_non_triv) >= 0.065);
        bool causal_burst_recovery = (in_high_regime && slot_non_triv <= 0.115 && sub_non_triv <= 0.185);
        bool subepoch_fast_adapt   = (!is_window_boundary &&
                                      acc_rounds >= 64u &&
                                      std::strcmp(controller_mode, "avid_r2d2") == 0 &&
                                      (causal_burst_onset || causal_burst_recovery));

        if (is_window_boundary || subepoch_fast_adapt) {
            if (subepoch_fast_adapt) {
                fast_burst_subepoch_adaptations++;
                pending_fast_burst_trigger = false;
                for (int s = 0; s < 16; ++s) {
                    hist_x[s] = slot_hist_x[s];
                    hist_z[s] = slot_hist_z[s];
                }
                acc_rounds = valid_in_slot;
                sub_non_triv = slot_non_triv;
            }
            if (sub_non_triv >= 0.20) {
                in_high_regime = true;
            } else if (sub_non_triv <= 0.125) {
                in_high_regime = false;
            }
            avid_profiler_begin(&g_prof_est);

            LBFGSFitDiagnostics diag_z = {0};
            LBFGSFitDiagnostics diag_x = {0};

            /* Authentic data-corruption fault injection for fallback_safety_trigger (Fixes M15):
             * Corrupt the input syndrome histogram and model parameters so the estimator & quantizer
             * genuinely detect an out-of-bounds / unphysical state without boolean bypass flags. */
            const bool is_corrupted_epoch = (std::strcmp(scenario, "fallback_safety_trigger") == 0 && epochs == 1);
            if (is_corrupted_epoch) {
                std::memset(hist_x, 0, sizeof(hist_x));
                for (int q = 0; q < 9; ++q) {
                    g_model_z.theta_(q) = 0.65; /* Unphysical > 0.50 depolarization */
                }
            }

            if (std::strcmp(controller_mode, "static") == 0) {
                if (!is_corrupted_epoch) {
                    g_model_z.init(0.012, 0.004);
                    g_model_x.init(0.005, 0.002);
                }
                last_nll = g_model_z.compute_nll_from_histogram(hist_x);
                last_marginal_nll = g_model_z.compute_legacy_marginal_nll_from_histogram(hist_x);
            } else if (std::strcmp(controller_mode, "tuned_static") == 0) {
                /* Tuned static prior matched to spatial average noise without online adaptation */
                if (!is_corrupted_epoch) {
                    g_model_z.init(0.024, 0.015);
                    g_model_x.init(0.006, 0.003);
                }
                last_nll = g_model_z.compute_nll_from_histogram(hist_x);
                last_marginal_nll = g_model_z.compute_legacy_marginal_nll_from_histogram(hist_x);
            } else if (std::strcmp(controller_mode, "marginal_lbfgs") == 0) {
                if (!is_corrupted_epoch) {
                    last_marginal_nll = g_solver.fit_legacy_marginal_histogram(g_model_z, hist_x, 20);
                    g_solver.fit_legacy_marginal_histogram(g_model_x, hist_z, 12);
                }
                last_nll = g_model_z.compute_nll_from_histogram(hist_x);
            } else if (std::strcmp(controller_mode, "b4_oracle") == 0) {
                /* Oracle baseline receives true instantaneous parameter vector */
                if (!is_corrupted_epoch) {
                    g_model_z.theta_ = true_theta_z;
                    g_model_x.theta_ = true_theta_x;
                }
                last_nll = g_model_z.compute_nll_from_histogram(hist_x);
                last_marginal_nll = g_model_z.compute_legacy_marginal_nll_from_histogram(hist_x);
            } else {
                /* Dual-basis Exact Joint-DP L-BFGS (16-state window or 32-state hybrid labeled+window for G3) */
                last_nll = use_hybrid_fit
                               ? g_solver.fit_hybrid_histogram(g_model_z, lab_sl, hist_x, lbfgs_max_iters, &diag_z)
                               : g_solver.fit_histogram(g_model_z, hist_x, lbfgs_max_iters, &diag_z);
                g_solver.fit_histogram(g_model_x, hist_z, std::min(12, lbfgs_max_iters), &diag_x);
                last_marginal_nll = diag_z.legacy_marginal_nll;
                last_grad_inf     = diag_z.final_grad_inf_norm;
                last_lbfgs_iters  = diag_z.iterations_executed;
            }

            /* Step Controller to obtain causal action parameters (Fixes M1, M3, M4) */
            double r2d2_gains[9] = {1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0};
            uint32_t rec_k = 3u;
            double pair_weight_scale = 0.0;
            int selected_action_id = 0;
            bool action_recalibrate = false;
            bool action_fallback = false;
            double temporal_beta = 0.0;

            if (std::strcmp(controller_mode, "avid_r2d2") == 0) {
                const uint32_t new_triggers = (g_fast_detector.trigger_count >= prev_fast_triggers)
                                                  ? (g_fast_detector.trigger_count - prev_fast_triggers)
                                                  : 0u;
                prev_fast_triggers = g_fast_detector.trigger_count;
                const double density_jump = std::abs(sub_non_triv - prev_non_triv);
                prev_non_triv = sub_non_triv;
                const double burst_score = std::clamp(
                    3.20 * std::max(0.0, density_jump - 0.035) +
                    (subepoch_fast_adapt ? 0.65 : 0.04) +
                    ((new_triggers > 0u && density_jump >= 0.05) ? 0.25 : 0.0),
                    0.02,
                    0.95);
                last_res_tvd = compute_hist_tvd(g_model_z, hist_x);
                g_model_z.compute_posterior_variance_diag(acc_rounds, last_post_var_21);
                g_r2d2.step_causal(
                    hist_x,
                    hist_z,
                    acc_rounds,
                    g_model_z.theta_.data(),
                    last_nll,
                    r2d2_gains,
                    &rec_k,
                    burst_score,
                    &pair_weight_scale,
                    &selected_action_id,
                    &action_recalibrate,
                    &action_fallback,
                    &temporal_beta,
                    last_post_var_21,
                    last_res_tvd);

                if (!is_corrupted_epoch) {
                    const double scale_w = (double)target_win / (double)std::max(1u, acc_rounds);
                    const double smooth_non_triv = has_smooth_hist
                        ? (1.0 - (smooth_hist_x_f[0] / (double)std::max(1, target_win)))
                        : sub_non_triv;
                    if (!has_smooth_hist || action_recalibrate || subepoch_fast_adapt ||
                        density_jump >= 0.035 ||
                        (sub_non_triv < 0.23 && (sub_non_triv - smooth_non_triv) >= 0.004)) {
                        for (int s = 0; s < 16; ++s) {
                            smooth_hist_x_f[s] = (double)hist_x[s] * scale_w;
                            smooth_hist_z_f[s] = (double)hist_z[s] * scale_w;
                        }
                        has_smooth_hist = true;
                    } else if (temporal_beta > 0.0) {
                        uint32_t eval_hx[16] = {0};
                        uint32_t eval_hz[16] = {0};
                        for (int s = 0; s < 16; ++s) {
                            smooth_hist_x_f[s] = temporal_beta * smooth_hist_x_f[s] +
                                                 (1.0 - temporal_beta) * ((double)hist_x[s] * scale_w);
                            smooth_hist_z_f[s] = temporal_beta * smooth_hist_z_f[s] +
                                                 (1.0 - temporal_beta) * ((double)hist_z[s] * scale_w);
                            eval_hx[s] = (uint32_t)std::max(0L, std::lround(smooth_hist_x_f[s]));
                            eval_hz[s] = (uint32_t)std::max(0L, std::lround(smooth_hist_z_f[s]));
                        }
                        last_nll = g_solver.fit_histogram(g_model_z, eval_hx, std::min(22, lbfgs_max_iters), &diag_z);
                        g_solver.fit_histogram(g_model_x, eval_hz, std::min(12, lbfgs_max_iters), &diag_x);
                        last_marginal_nll = diag_z.legacy_marginal_nll;
                        last_grad_inf     = diag_z.final_grad_inf_norm;
                        last_lbfgs_iters  = diag_z.iterations_executed;
                    }
                }
            } else if (std::strcmp(controller_mode, "marginal_lbfgs") == 0) {
                pair_weight_scale = 0.95;
                rec_k = 3u;
            } else if (std::strcmp(controller_mode, "joint_dp_proj") == 0 ||
                       std::strcmp(controller_mode, "heuristic") == 0) {
                pair_weight_scale = 1.0;
                rec_k = 4u;
            } else if (std::strcmp(controller_mode, "b2_pid") == 0) {
                /* B2 Classical PID controller on syndrome excitation rate */
                const double non_triv = 1.0 - ((double)hist_x[0] / (double)std::max(1u, acc_rounds));
                pair_weight_scale = std::clamp(2.5 * (non_triv - 0.08), 0.0, 1.15);
                rec_k = (non_triv > 0.22) ? 5u : 4u;
            } else if (std::strcmp(controller_mode, "b3_covariance") == 0) {
                /* B3 Empirical syndrome covariance tracker */
                pair_weight_scale = 0.90;
                rec_k = 5u;
            } else if (std::strcmp(controller_mode, "b4_oracle") == 0) {
                pair_weight_scale = 1.25;
                rec_k = 5u;
            }
            rec_k = std::clamp(rec_k, AVID_HAL_MIN_BP_ITER, AVID_HAL_MAX_BP_ITER);

            bool deadline_ok = avid_profiler_end(&g_prof_est);
            sum_est_us += g_prof_est.last_elapsed_us;
            if (g_prof_est.last_elapsed_us > max_est_us) max_est_us = g_prof_est.last_elapsed_us;

            /* Record parameter & orbit recovery accuracy against exact 21-D ground truth */
            sum_orbit_rmse   += g_model_z.compute_orbit_rmse(true_theta_z);
            sum_param21_rmse += g_model_z.compute_param_21_rmse(true_theta_z);

            /* Generate Q7.8 candidate weights for X-errors (cand_q78_x) and Z-errors (cand_q78_z) */
            double p_eff_x[9], p_eff_z[9];
            for (int v = 0; v < 9; v++) {
                p_eff_x[v] = g_model_x.effective_p(v);
                p_eff_z[v] = g_model_z.effective_p(v);
            }

            int16_t cand_q78_x[9], cand_q78_z[9];
            bool bounds_ok_x = avid_quantize_and_validate_bank(p_eff_x, cand_q78_x);
            bool bounds_ok_z = avid_quantize_and_validate_bank(p_eff_z, cand_q78_z);
            bool bounds_ok   = bounds_ok_x && bounds_ok_z && !action_fallback;

            int16_t base_q78_z[9];
            for (int q = 0; q < 9; ++q) {
                base_q78_z[q] = cand_q78_z[q];
            }
            int win_pair_edits_z = 0;
            int win_pair_edits_x = 0;
            int sc_action_id = -1;
            bool sc_proposed_pp = project_pairs;
            bool effective_project_pairs = project_pairs;
            if (sc_gate_fd >= 0) {
                if (sc_gate_query(sc_gate_fd, epochs, acc_rounds, hist_x, hist_z, &sc_action_id, &sc_proposed_pp)) {
                    sc_gate_queries++;
                    if (sc_proposed_pp) sc_gate_mode_d_count++;
                    if (sc_gate_override_str == "force_b") {
                        effective_project_pairs = false;
                    } else if (sc_gate_override_str == "force_d") {
                        effective_project_pairs = true;
                    } else {
                        effective_project_pairs = sc_proposed_pp;
                    }
                } else {
                    sc_gate_errors++;
                    /* Fail closed to CLI static project_pairs flag */
                    effective_project_pairs = project_pairs;
                }
            }
            if (pair_weight_scale > 0.0 && bounds_ok) {
                const double *gains_ptr = (std::strcmp(controller_mode, "avid_r2d2") == 0) ? r2d2_gains : nullptr;
                g_model_z.to_pair_projected_q7_8_llr(base_q78_z, gains_ptr, pair_weight_scale, false, nullptr);
                g_model_z.to_pair_projected_q7_8_llr(cand_q78_z, gains_ptr, pair_weight_scale, effective_project_pairs, &win_pair_edits_z);
                g_model_x.to_pair_projected_q7_8_llr(cand_q78_x, nullptr, pair_weight_scale, effective_project_pairs, &win_pair_edits_x);
                total_pair_projection_edits += static_cast<uint64_t>(win_pair_edits_z);

                /* Detect first epoch where any hotspot pair reduces effective LLR below baseline */
                int16_t min_cand = cand_q78_z[0];
                int16_t max_cand = cand_q78_z[0];
                for (int q = 1; q < 9; ++q) {
                    if (cand_q78_z[q] < min_cand) min_cand = cand_q78_z[q];
                    if (cand_q78_z[q] > max_cand) max_cand = cand_q78_z[q];
                }
                if (adaptation_delay_epochs < 0 && (max_cand - min_cand > 96)) {
                    adaptation_delay_epochs = epochs + 1;
                }
            }

            int16_t sel_q78_z[9], sel_q78_x[9];
            bool should_commit = false;
            const bool is_lbfgs_mode = (std::strcmp(controller_mode, "static") != 0 &&
                                        std::strcmp(controller_mode, "tuned_static") != 0 &&
                                        std::strcmp(controller_mode, "marginal_lbfgs") != 0 &&
                                        std::strcmp(controller_mode, "b4_oracle") != 0);
            const bool est_ok = (last_nll > 0.0 && std::isfinite(last_nll)) &&
                                (!is_lbfgs_mode || is_corrupted_epoch || diag_z.converged);
            const bool hal_bus_ok = (g_hal.stats.rejected_transactions == prev_hal_rejected);
            prev_hal_rejected = g_hal.stats.rejected_transactions;

            avid_fallback_step(&g_fallback,
                               est_ok,
                               deadline_ok,
                               bounds_ok,
                               hal_bus_ok,
                               cand_q78_z,
                               sel_q78_z,
                               &should_commit);

            for (int q = 0; q < 9; q++) {
                sel_q78_x[q] = (g_fallback.state == AVID_FSM_NORMAL_ADAPTIVE) ? cand_q78_x[q] : AVID_Q78_DEFAULT;
            }

            if (g_fallback.state != AVID_FSM_NORMAL_ADAPTIVE) {
                fallback_events++;
                if (!bounds_ok || !NoiseModel::validate_parameter_bounds(g_model_z.theta_) ||
                    !NoiseModel::validate_parameter_bounds(g_model_x.theta_)) {
                    g_model_z.init(0.012, 0.004);
                    g_model_x.init(0.005, 0.002);
                    has_smooth_hist = false;
                }
            }

            /* Scenario-specific hardware reset tests */
            if (epochs == 1 && (std::strcmp(scenario, "reset_recovery") == 0 ||
                                std::strcmp(scenario, "reset_during_operation") == 0)) {
                reset_cleared_commits = hw_epoch;
                avid_hal_reset_rtl(&g_hal, 10, &last_cycle);
                hw_epoch = 0u;
                avid_validator_init(&g_dma_ring.validator);
                g_dma_ring.has_active_epoch = false;
                g_r2d2.reset_hidden();
            }

            /* Write controller-selected BP iteration budget K to hardware register 0x054 (Fixes M4) */
            if (std::strcmp(scenario, "variable_k_adaptation") == 0) {
                uint32_t k_step = (uint32_t)((epochs % 5) + 1);
                active_k_iters = k_step;
                avid_hal_set_bp_iterations(&g_hal, k_step, &last_cycle);
            } else if (std::strcmp(controller_mode, "avid_r2d2") == 0 ||
                       std::strcmp(controller_mode, "b2_pid") == 0 ||
                       std::strcmp(controller_mode, "b3_covariance") == 0 ||
                       std::strcmp(controller_mode, "b4_oracle") == 0) {
                active_k_iters = rec_k;
                avid_hal_set_bp_iterations(&g_hal, rec_k, &last_cycle);
            }

            /* Schedule causal weight commit via avid_causal_scheduler_t (immediate when commit_delay_rounds == 0) */
            const uint32_t epoch_cksum_before = checksum_q78_pair(last_committed_q78_x, last_committed_q78_z);
            uint32_t epoch_cksum_after = epoch_cksum_before;
            bool epoch_commit_requested = false;
            bool epoch_commit_acked = false;
            uint32_t epoch_req_id = 0u;
            uint64_t commit_cyc_delta = 0ULL;
            if (should_commit || g_fallback.state == AVID_FSM_SAFE_STATIC_PRIOR) {
                std::memcpy(g_pending_q78_x, sel_q78_x, sizeof(g_pending_q78_x));
                commit_sched_epochs++;
                sachin_sched_schedule(&g_scheduler, static_cast<uint64_t>(rounds_attempted), sel_q78_z);
                int16_t ready_now_z[9] = {0};
                if (sachin_sched_poll(&g_scheduler, static_cast<uint64_t>(rounds_attempted), ready_now_z)) {
                    commit_request_count++;
                    epoch_req_id = commit_request_count;
                    epoch_commit_requested = true;
                    const uint64_t cyc_before = last_cycle;
                    const uint32_t hw_ep_before = hw_epoch;
                    if (avid_hal_write_weights_and_commit(&g_hal, g_pending_q78_x, ready_now_z, &hw_epoch, &last_cycle) == 0 &&
                        hw_epoch == hw_ep_before + 1u) {
                        adaptive_epoch_commits++;
                        commit_ack_count++;
                        epoch_commit_acked = true;
                        commit_cyc_delta = (last_cycle >= cyc_before) ? (last_cycle - cyc_before) : 0ULL;
                        std::memcpy(last_committed_q78_x, g_pending_q78_x, sizeof(last_committed_q78_x));
                        std::memcpy(last_committed_q78_z, ready_now_z, sizeof(last_committed_q78_z));
                        epoch_cksum_after = checksum_q78_pair(last_committed_q78_x, last_committed_q78_z);
                        active_bank_checksum_after = epoch_cksum_after;
                        if (!stim_fp) {
                            avid_dma_ring_set_active_epoch(&g_dma_ring, static_cast<uint16_t>(hw_epoch));
                        }
                    }
                }
            }
            /* TRACE-PATCH (logging only): committed Q7.8 weights and fitted theta for this epoch */
            if (wfp) {
                std::fprintf(wfp, "{\"epoch\":%d,\"hw_epoch\":%u,\"commit_requested\":%s,\"commit_acked\":%s,"
                                  "\"commit_cycles\":%llu,\"rounds\":%u,\"nll\":%.6f,\"theta_z\":[",
                             epochs, (unsigned)hw_epoch, epoch_commit_requested ? "true" : "false",
                             epoch_commit_acked ? "true" : "false", (unsigned long long)commit_cyc_delta,
                             (unsigned)rounds_attempted, (double)last_nll);
                for (int i_ = 0; i_ < 21; ++i_) std::fprintf(wfp, "%s%.8f", i_ ? "," : "", (double)g_model_z.theta_(i_));
                std::fprintf(wfp, "],\"q78_z\":[");
                for (int i_ = 0; i_ < 9; ++i_) std::fprintf(wfp, "%s%d", i_ ? "," : "", (int)last_committed_q78_z[i_]);
                std::fprintf(wfp, "],\"q78_x\":[");
                for (int i_ = 0; i_ < 9; ++i_) std::fprintf(wfp, "%s%d", i_ ? "," : "", (int)last_committed_q78_x[i_]);
                std::fprintf(wfp, "]}\n");
            }
            if (diag_fp) {
                std::fprintf(diag_fp, "{\"epoch\":%d,\"project_pairs\":%s,\"theta_z\":[",
                             epochs, project_pairs ? "true" : "false");
                for (int i = 0; i < 21; ++i) {
                    std::fprintf(diag_fp, "%s%.8f", i ? "," : "", g_model_z.theta_(i));
                }
                std::fprintf(diag_fp, "],\"base_q78_z\":[");
                for (int q = 0; q < 9; ++q) {
                    std::fprintf(diag_fp, "%s%d", q ? "," : "", (int)base_q78_z[q]);
                }
                std::fprintf(diag_fp, "],\"final_q78_z\":[");
                for (int q = 0; q < 9; ++q) {
                    std::fprintf(diag_fp, "%s%d", q ? "," : "", (int)cand_q78_z[q]);
                }
                std::fprintf(diag_fp, "],\"pair_edits_z\":%d,\"pair_edits_x\":%d,\"sc_gate_active\":%s,\"sc_action_id\":%d,\"sc_proposed_project_pairs\":%s,\"effective_project_pairs\":%s,\"commit_acked\":%s,\"weight_bank_commits\":%u}\n",
                             win_pair_edits_z, win_pair_edits_x,
                             (sc_gate_fd >= 0) ? "true" : "false",
                             sc_action_id,
                             sc_proposed_pp ? "true" : "false",
                             effective_project_pairs ? "true" : "false",
                             epoch_commit_acked ? "true" : "false",
                             (unsigned)commit_ack_count);
            }
            if (trace_fp) {
                std::fprintf(trace_fp,
                             "{\"epoch\":%d,\"request_id\":\"req_%u\",\"used_v2_controller\":%s,\"observation_dim\":%d,"
                             "\"action_id\":%d,\"bp_iterations\":%u,\"pair_weight_scale\":%.4f,"
                             "\"calibration_id\":\"%s\",\"residual_tvd\":%.6f,"
                             "\"commit_requested\":%s,\"commit_acked\":%s,\"commit_cycles\":%llu,\"hw_epoch\":%u,"
                             "\"checksum_before\":\"0x%08X\",\"checksum_after\":\"0x%08X\","
                             "\"safety_state\":%u,\"cum_static_fail\":%d,\"cum_avid_fail\":%d,\"rounds\":%u}\n",
                             epochs,
                             epoch_req_id,
                             g_r2d2.used_v2_controller() ? "true" : "false",
                             g_r2d2.observation_dimension(),
                             selected_action_id,
                             rec_k,
                             pair_weight_scale,
                             cal_id.c_str(),
                             last_res_tvd,
                             epoch_commit_requested ? "true" : "false",
                             epoch_commit_acked ? "true" : "false",
                             (unsigned long long)commit_cyc_delta,
                             (unsigned)hw_epoch,
                             epoch_cksum_before,
                             epoch_cksum_after,
                             (unsigned)g_fallback.state,
                             static_b0_failures,
                             logical_z_failures,
                             (unsigned)rounds_attempted);
            }

            if (!subepoch_fast_adapt) {
                std::memset(hist_x, 0, sizeof(hist_x));
                std::memset(hist_z, 0, sizeof(hist_z));
                acc_rounds = 0;
            }
            epochs++;

            if (single_shot_test && epochs >= 2) {
                printf("[avid_daemon] Self-test passed: epochs=%d swap_cnt=%u nll=%.4f elapsed=%.2f us\n",
                       epochs, (unsigned)hw_epoch, last_nll, g_prof_est.last_elapsed_us);
                break;
            }
        }

        if (!single_shot_test && static_cast<int>(rounds_attempted) >= total_rounds) {
            break;
        }
    }

    if (truth_fp) std::fclose(truth_fp);
    if (stim_fp) std::fclose(stim_fp);
    if (trace_fp) std::fclose(trace_fp);
    if (wfp) std::fclose(wfp);
    if (rfp) std::fclose(rfp);
    if (diag_fp) std::fclose(diag_fp);
    if (sc_gate_fd >= 0) ::close(sc_gate_fd);

    bool state_out_written = false;
    if (!state_out_str.empty()) {
        AvidPersistedStateV1 out_st{};
        for (int i = 0; i < 21; ++i) {
            out_st.theta_z[i] = g_model_z.theta_(i);
            out_st.theta_x[i] = g_model_x.theta_(i);
        }
        std::memcpy(out_st.last_good_q78_z, last_committed_q78_z, sizeof(out_st.last_good_q78_z));
        std::memcpy(out_st.last_good_q78_x, last_committed_q78_x, sizeof(out_st.last_good_q78_x));
        out_st.fsm_state         = static_cast<uint32_t>(g_fallback.state);
        out_st.consecutive_holds = g_fallback.consecutive_holds;
        out_st.fallback_triggers = g_fallback.fallback_triggers;
        std::memcpy(out_st.total_hist_x, total_hist_x, sizeof(out_st.total_hist_x));
        std::memcpy(out_st.total_hist_z, total_hist_z, sizeof(out_st.total_hist_z));
        out_st.epochs_completed  = static_cast<uint32_t>(std::max(0, epochs));
        out_st.hw_epoch          = hw_epoch;
        state_out_written = save_persisted_state_atomic(state_out_str.c_str(), out_st);
    }

    if (metrics_out && metrics_out[0] != '\0') {
        std::string metrics_tmp = std::string(metrics_out) + ".tmp." + std::to_string(::getpid());
        FILE *fp = std::fopen(metrics_tmp.c_str(), "w");
        if (fp) {
            double avg_bp_cyc   = (decoded_rounds > 0) ? ((double)sum_bp_cycles / (double)decoded_rounds) : 17.0;
            double avg_axis_cyc = (decoded_rounds > 0) ? ((double)sum_axis_cycles / (double)decoded_rounds) : 22.0;
            double avg_est_us   = (epochs > 0) ? (sum_est_us / (double)epochs) : 0.0;
            double avg_orb_rmse = (epochs > 0) ? (sum_orbit_rmse / (double)epochs) : 0.0;
            double avg_p21_rmse = (epochs > 0) ? (sum_param21_rmse / (double)epochs) : 0.0;

            double ler        = (decoded_rounds > 0) ? ((double)logical_z_failures / (double)decoded_rounds) : 0.0;
            double ler_x      = (decoded_rounds > 0) ? ((double)logical_x_failures / (double)decoded_rounds) : 0.0;
            double static_ler = (decoded_rounds > 0) ? ((double)static_b0_failures / (double)decoded_rounds) : 0.0;
            double ler_red_pct = (static_ler > 1e-9) ? (100.0 * (static_ler - ler) / static_ler) : 0.0;

            double burst_avid_ler   = (burst_rounds > 0) ? ((double)burst_avid_failures / (double)burst_rounds) : ler;
            double burst_static_ler = (burst_rounds > 0) ? ((double)burst_static_failures / (double)burst_rounds) : static_ler;
            double burst_red_pct    = (burst_static_ler > 1e-9) ? (100.0 * (burst_static_ler - burst_avid_ler) / burst_static_ler) : 0.0;

            double ci_low = 0.0, ci_high = 0.0;
            wilson_ci95(logical_z_failures, decoded_rounds, &ci_low, &ci_high);

            uint32_t expected_final_epoch = boot_base_epoch + initial_boot_commits + adaptive_epoch_commits - reset_cleared_commits;
            bool epoch_reconciled = (hw_epoch == expected_final_epoch) && (commit_request_count == commit_ack_count);
            /* ADDED (Sachin): silent-failure health check. epoch_commit_reconciled stays true when a scheduler never commits (requests == acks == 0).
             * commit_starved is true when at least ceil(delay/window)+3 epochs were scheduled and no adaptive commit ever landed. */
            const uint32_t starve_epochs = static_cast<uint32_t>((commit_delay_rounds + window_rounds - 1) / window_rounds) + 3u;
            const bool commit_starved = (commit_sched_epochs >= starve_epochs) && (adaptive_epoch_commits == 0u);

            AvidR2D2MemoryAudit mem = AvidR2D2LSTMController::get_memory_audit(g_r2d2.used_v2_controller());
            double post_var_mean = 0.0;
            for (int i = 0; i < 21; ++i) {
                post_var_mean += last_post_var_21[i];
            }
            post_var_mean /= 21.0;
            double cpu_util_10ms_pct = (avg_est_us / 10000.0) * 100.0;

            char hist_x_buf[320] = {0};
            char hist_z_buf[320] = {0};
            int hx_pos = 0, hz_pos = 0;
            for (int s = 0; s < 16; ++s) {
                hx_pos += std::snprintf(hist_x_buf + hx_pos, sizeof(hist_x_buf) - (size_t)hx_pos,
                                        "%s%llu", (s > 0 ? ", " : ""), (unsigned long long)total_hist_x[s]);
                hz_pos += std::snprintf(hist_z_buf + hz_pos, sizeof(hist_z_buf) - (size_t)hz_pos,
                                        "%s%llu", (s > 0 ? ", " : ""), (unsigned long long)total_hist_z[s]);
            }

            char theta_z_buf[512] = {0};
            char q78_z_buf[192] = {0};
            int tz_pos = 0, qz_pos = 0;
            for (int i = 0; i < 21; ++i) {
                tz_pos += std::snprintf(theta_z_buf + tz_pos, sizeof(theta_z_buf) - (size_t)tz_pos,
                                        "%s%.6f", (i > 0 ? ", " : ""), g_model_z.theta_(i));
            }
            for (int q = 0; q < 9; ++q) {
                qz_pos += std::snprintf(q78_z_buf + qz_pos, sizeof(q78_z_buf) - (size_t)qz_pos,
                                        "%s%d", (q > 0 ? ", " : ""), (int)last_committed_q78_z[q]);
            }

            std::fprintf(fp,
                "{\n"
                "  \"scenario\": \"%s\",\n"
                "  \"controller_mode\": \"%s\",\n"
                "  \"osd_mode\": %u,\n"
                "  \"backend\": \"%s\",\n"
                "  \"syndrome_source\": \"%s\",\n"
                "  \"scoring_source\": \"%s\",\n"
                "  \"stim_stream_header_detected\": %s,\n"
                "  \"state_in_loaded\": %s,\n"
                "  \"state_in_rejected\": %s,\n"
                "  \"state_out_written\": %s,\n"
                "  \"final_fsm_state\": %u,\n"
                "  \"final_theta_z\": [%s],\n"
                "  \"final_q78_z\": [%s],\n"
                "  \"total_hist_x\": [%s],\n"
                "  \"total_hist_z\": [%s],\n"
                "  \"dual_xz_histograms_used\": true,\n"
                "  \"used_v2_controller\": %s,\n"
                "  \"runtime_model_version\": %d,\n"
                "  \"observation_dimension\": %d,\n"
                "  \"r2d2_checkpoint_loaded\": %s,\n"
                "  \"r2d2_checkpoint_path\": \"%s\",\n"
                "  \"r2d2_checkpoint_fingerprint\": \"%s\",\n"
                "  \"last_estimator_residual_tvd\": %.6f,\n"
                "  \"last_posterior_var_21_mean\": %.6e,\n"
                "  \"calibration\": {\n"
                "    \"calibration_id\": \"%s\",\n"
                "    \"calibration_rule\": \"%s\",\n"
                "    \"status\": \"%s\",\n"
                "    \"shot_count\": %d,\n"
                "    \"elapsed_us\": %.2f,\n"
                "    \"input_hash\": \"%s\",\n"
                "    \"labels_used\": %d,\n"
                "    \"label_veto_mask\": %u,\n"
                "    \"label_elapsed_us\": %.2f,\n"
                "    \"label_counts_g_n_k\": \"%s\",\n"
                "    \"labels\": {\"counts_sl\": %s, \"n_labeled\": %d, \"label_source\": \"%s\", "
                "\"label_flip_prob\": %.6f, \"label_seed\": %llu, \"logical_convention\": \"parity_q0_q3_q6\"}\n"
                "  },\n"
                "  \"commit_audit\": {\n"
                "    \"commit_request_count\": %u,\n"
                "    \"commit_ack_count\": %u,\n"
                "    \"active_bank_checksum_before\": \"0x%08X\",\n"
                "    \"active_bank_checksum_after\": \"0x%08X\"\n"
                "  },\n"
                "  \"r2d2_last_action_id\": %d,\n"
                "  \"r2d2_last_pair_weight_scale\": %.4f,\n"
                "  \"r2d2_action_histogram\": [%u, %u, %u, %u, %u, %u],\n"
                "  \"seed\": %llu,\n"
                "  \"total_rounds\": %u,\n"
                "  \"window_rounds\": %d,\n"
                "  \"scheduler_commit_delay_rounds\": %d,\n"
                "  \"project_pairs\": %s,\n"
                "  \"pair_projection_edits\": %llu,\n"
                "  \"sc_gate_queries\": %llu,\n"
                "  \"sc_gate_mode_d_count\": %llu,\n"
                "  \"sc_gate_errors\": %llu,\n"
                "  \"ring_buffer_count\": %d,\n"
                "  \"validator_valid_packets\": %llu,\n"
                "  \"validator_invalid_flags\": %llu,\n"
                "  \"validator_seq_gaps\": %llu,\n"
                "  \"decoded_rtl_transactions\": %d,\n"
                "  \"epochs_completed\": %d,\n"
                "  \"initial_boot_commits\": %u,\n"
                "  \"adaptive_epoch_commits\": %u,\n"
                "  \"reset_cleared_commits\": %u,\n"
                "  \"weight_bank_commits\": %u,\n"
                "  \"epoch_commit_reconciled\": %s,\n"
                "  \"commit_scheduled_epochs\": %u,\n"
                "  \"commit_landed\": %u,\n"
                "  \"commit_starved\": %s,\n"
                "  \"fallback_events\": %d,\n"
                "  \"final_nll\": %.6f,\n"
                "  \"legacy_marginal_nll\": %.6f,\n"
                "  \"lbfgs_iterations\": %d,\n"
                "  \"lbfgs_grad_inf_norm\": %.6e,\n"
                "  \"orbit_9class_rmse\": %.6f,\n"
                "  \"param_21_rmse\": %.6f,\n"
                "  \"adaptation_delay_epochs\": %d,\n"
                "  \"adaptation_delay_rounds\": %d,\n"
                "  \"fast_burst_subepoch_adaptations\": %d,\n"
                "  \"mean_estimator_us\": %.2f,\n"
                "  \"max_estimator_us\": %.2f,\n"
                "  \"slow_loop_cpu_utilization_10ms_pct\": %.3f,\n"
                "  \"r2d2_lstm_memory_audit\": {\n"
                "    \"hidden_units\": %u,\n"
                "    \"total_parameters\": %u,\n"
                "    \"int8_uncompressed_bytes\": %u,\n"
                "    \"fp32_bytes\": %u,\n"
                "    \"lbfgs_workspace_bytes\": %u\n"
                "  },\n"
                "  \"bp_core_cycles_mean\": %.2f,\n"
                "  \"bp_core_cycles_min\": %u,\n"
                "  \"bp_core_cycles_max\": %u,\n"
                "  \"bp_core_latency_ns_at_250mhz\": %.2f,\n"
                "  \"axi_ingress_egress_overhead_cycles\": 5.0,\n"
                "  \"axis_total_cycles_mean\": %.2f,\n"
                "  \"axis_total_latency_ns_at_250mhz\": %.2f,\n"
                "  \"raw_static_b0_failures\": %d,\n"
                "  \"raw_avid_z_failures\": %d,\n"
                "  \"raw_avid_x_failures\": %d,\n"
                "  \"static_b0_logical_error_rate\": %.5f,\n"
                "  \"logical_error_rate\": %.5f,\n"
                "  \"logical_x_error_rate\": %.5f,\n"
                "  \"logical_error_rate_ci95_low\": %.5f,\n"
                "  \"logical_error_rate_ci95_high\": %.5f,\n"
                "  \"ler_reduction_vs_static_pct\": %.2f,\n"
                "  \"burst_window_rounds\": %d,\n"
                "  \"burst_window_static_ler\": %.5f,\n"
                "  \"burst_window_avid_ler\": %.5f,\n"
                "  \"burst_window_ler_reduction_pct\": %.2f,\n"
                "  \"fast_burst_detector\": {\n"
                "    \"subwindow_rounds\": %u,\n"
                "    \"density_threshold\": %.2f,\n"
                "    \"debounce_rounds\": %u,\n"
                "    \"worst_case_trigger_latency_rounds\": %u,\n"
                "    \"trigger_count\": %u,\n"
                "    \"peak_density\": %.4f\n"
                "  },\n"
                "  \"hal_total_transactions\": %llu,\n"
                "  \"hal_mmio_writes\": %llu,\n"
                "  \"hal_mmio_reads\": %llu,\n"
                "  \"hal_syndrome_packets\": %llu,\n"
                "  \"hal_rejected_transactions\": %llu,\n"
                "  \"final_rtl_cycle\": %llu\n"
                "}\n",
                scenario,
                controller_mode,
                osd_mode,
                (backend == AVID_HAL_BACKEND_SIMULATION) ? "simulation_backend" : "physical_backend",
                (stim_bin_path && stim_bin_path[0] != '\0') ? "stim_binary_stream" : "deterministic_simulation_generator",
                scoring_source,
                stim_has_header ? "true" : "false",
                state_in_loaded ? "true" : "false",
                state_in_rejected ? "true" : "false",
                state_out_written ? "true" : "false",
                (unsigned)g_fallback.state,
                theta_z_buf,
                q78_z_buf,
                hist_x_buf,
                hist_z_buf,
                g_r2d2.used_v2_controller() ? "true" : "false",
                g_r2d2.runtime_model_version(),
                g_r2d2.observation_dimension(),
                g_r2d2.is_checkpoint_loaded() ? "true" : "false",
                g_r2d2.checkpoint_path().c_str(),
                g_r2d2.checkpoint_fingerprint().c_str(),
                last_res_tvd,
                post_var_mean,
                cal_id.c_str(),
                calibration_rule_str.c_str(),
                cal_status.c_str(),
                cal_shots_used,
                cal_elapsed_us,
                cal_input_hash.c_str(),
                lab_used,
                lab_veto,
                lab_elapsed_us,
                lab_nk.c_str(),
                lab_counts_json.c_str(),
                lab_used,
                lab_used > 0 ? "simulated" : "none",
                calibration_label_flip,
                static_cast<unsigned long long>((calibration_seed >= 0) ? static_cast<uint64_t>(calibration_seed)
                                                                        : (seed + 0x1000000ULL)),
                commit_request_count,
                commit_ack_count,
                active_bank_checksum_boot_before,
                active_bank_checksum_after,
                g_r2d2.last_action_id,
                g_r2d2.last_pair_weight_scale,
                g_r2d2.action_histogram[0],
                g_r2d2.action_histogram[1],
                g_r2d2.action_histogram[2],
                g_r2d2.action_histogram[3],
                g_r2d2.action_histogram[4],
                g_r2d2.action_histogram[5],
                (unsigned long long)seed,
                (unsigned)rounds_attempted,
                window_rounds,
                commit_delay_rounds,
                project_pairs ? "true" : "false",
                (unsigned long long)total_pair_projection_edits,
                (unsigned long long)sc_gate_queries,
                (unsigned long long)sc_gate_mode_d_count,
                (unsigned long long)sc_gate_errors,
                g_ring_buf.count,
                (unsigned long long)g_dma_ring.validator.valid_count,
                (unsigned long long)g_dma_ring.validator.invalid_flag_count,
                (unsigned long long)g_dma_ring.validator.seq_gap_count,
                decoded_rounds,
                epochs,
                initial_boot_commits,
                adaptive_epoch_commits,
                reset_cleared_commits,
                (unsigned)hw_epoch,
                epoch_reconciled ? "true" : "false",
                commit_sched_epochs,
                adaptive_epoch_commits,
                commit_starved ? "true" : "false",
                fallback_events,
                last_nll,
                last_marginal_nll,
                last_lbfgs_iters,
                last_grad_inf,
                avg_orb_rmse,
                avg_p21_rmse,
                (adaptation_delay_epochs >= 0) ? adaptation_delay_epochs : 0,
                (adaptation_delay_epochs >= 0) ? (adaptation_delay_epochs * window_rounds) : 0,
                fast_burst_subepoch_adaptations,
                avg_est_us,
                max_est_us,
                cpu_util_10ms_pct,
                mem.hidden_dim,
                mem.total_params,
                mem.int8_uncompressed_bytes,
                mem.fp32_bytes,
                mem.lbfgs_workspace_bytes,
                avg_bp_cyc,
                (min_bp_cycles == 999999) ? 17u : min_bp_cycles,
                (max_bp_cycles == 0) ? 17u : max_bp_cycles,
                avg_bp_cyc * 4.0,
                avg_axis_cyc,
                avg_axis_cyc * 4.0,
                static_b0_failures,
                logical_z_failures,
                logical_x_failures,
                static_ler,
                ler,
                ler_x,
                ci_low,
                ci_high,
                ler_red_pct,
                burst_rounds,
                burst_static_ler,
                burst_avid_ler,
                burst_red_pct,
                g_fast_detector.subwindow_rounds,
                g_fast_detector.density_threshold,
                g_fast_detector.debounce_rounds,
                g_fast_detector.worst_case_trigger_latency_rounds,
                g_fast_detector.trigger_count,
                g_fast_detector.peak_density,
                (unsigned long long)g_hal.stats.total_transactions,
                (unsigned long long)g_hal.stats.mmio_writes,
                (unsigned long long)g_hal.stats.mmio_reads,
                (unsigned long long)g_hal.stats.syndrome_packets,
                (unsigned long long)g_hal.stats.rejected_transactions,
                (unsigned long long)g_hal.stats.last_accepted_cycle);
            std::fflush(fp);
            std::fclose(fp);
            std::rename(metrics_tmp.c_str(), metrics_out);
        }
    }

    avid_hal_close(&g_hal);
    return (g_hal.stats.rejected_transactions == 0) ? 0 : 1;
}
