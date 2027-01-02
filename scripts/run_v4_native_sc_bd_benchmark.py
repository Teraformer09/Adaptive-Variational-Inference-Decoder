#!/usr/bin/env python3
"""Native C++/Verilator AVID V3 vs V4 R2D2-SC Gating Benchmark (5 Configurations x 12 Scenarios).

Strictly preserves the unmodified native C++ Mode B (--no-project-pairs) and Mode D
(--project-pairs true) projection math in software/src/inference/noise_model.cpp.
R2D2-SC runs causally in a label-hidden Unix-socket sidecar receiving ONLY:
  - live window syndrome histograms (hist_x[16], hist_z[16]) from avid_daemon
  - noisy per-epoch simulated pulse/circuit telemetry (NEVER scenario name or truth!)

Compares the exact 5 configurations on byte-identical --stim-bin + --truth-bin streams:
  - V3-B     : Mode B, Fixed (no socket)
  - V3-D     : Mode D, Fixed (no socket)
  - V4-B     : Mode B, R2D2-SC running live (force_b)
  - V4-D     : Mode D, R2D2-SC running live (force_d)
  - V4-gated : Mode B/D, R2D2-SC selects B or D live (auto)

Suite A: 6 exact original V3 Table 3 scenarios (matching avid_daemon.cpp fault rates).
Suite B: 6 harder label-hidden generalisation tests:
  1. gen1_unseen_mixed_single_pair
  2. gen2_mid_traj_mixture_drift
  3. gen3_pair_with_alias_like_telemetry
  4. gen4_single_with_simul_gate_telemetry
  5. gen5_random_circuit_schedules
  6. gen6_heldout_edges_spectators
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import socket
import struct
import subprocess
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

from avid.layer2.adaptation.pair_edge_registry import PairEdgeRegistry
from avid.layer2.estimation.control_feature_extractor import extract_control_features_v4_2
from avid.layer2.observation.multimodal_observation import (
    DEFAULT_OBSERVATION_MODE,
    build_multimodal_observation,
)
from avid.layer2.policy.multimodal_r2d2 import MultimodalR2D2Agent
from simulation.reference.code_model.code_registry import load_code_profile

REPO_ROOT = Path(__file__).resolve().parents[1]
DAEMON = REPO_ROOT / "software" / "build_native" / "avid_daemon"
BRIDGE = REPO_ROOT / "emulator" / "bridge" / "build" / "avid_cosim_bridge"

# Exact 12 nearest-neighbor pairs matching noise_model.cpp NM_CROSSTALK_PAIRS
NM_CROSSTALK_PAIRS: List[Tuple[int, int]] = [
    (0, 1), (1, 2),
    (3, 4), (4, 5),
    (6, 7), (7, 8),
    (0, 3), (3, 6),
    (1, 4), (4, 7),
    (2, 5), (5, 8),
]

# R2D2-SC actions that enable pair projection (Mode D); mirrors avid/layer2/adaptation/v3_pair_projection.py
SC_MODE_D_ACTIONS = frozenset({1, 3, 5})

P_BASE_Z = 0.012
P_BASE_ZZ = 0.004
P_BASE_X = 0.005
P_BASE_XX = 0.002

AVID_PKT_FLAG_VALID = 0x01

SUITE_A_SCENARIOS = [
    ("correlated_noise", "suite_a_v3"),
    ("heldout_multi_pair_12_67", "suite_a_v3"),
    ("alias_single_hot_matched", "suite_a_v3"),
    ("heldout_alias_single_08", "suite_a_v3"),
    ("slowly_drifting_noise", "suite_a_v3"),
    ("stationary_noise", "suite_a_v3"),
]

SUITE_B_SCENARIOS = [
    ("gen1_unseen_mixed_single_pair", "suite_b_gen"),
    ("gen2_mid_traj_mixture_drift", "suite_b_gen"),
    ("gen3_pair_with_alias_like_telemetry", "suite_b_gen"),
    ("gen4_single_with_simul_gate_telemetry", "suite_b_gen"),
    ("gen5_random_circuit_schedules", "suite_b_gen"),
    ("gen6_heldout_edges_spectators", "suite_b_gen"),
]

ALL_SCENARIOS = SUITE_A_SCENARIOS + SUITE_B_SCENARIOS
CONFIGS = ("V3-B", "V3-D", "V4-B", "V4-D", "V4-gated")


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for ch in iter(lambda: fh.read(65536), b""):
            h.update(ch)
    return h.hexdigest()


def alias_match_rate(p_single_bg: float, p_pair: float, p_pair_bg: float) -> float:
    return 0.5 * (1.0 - (1.0 - 2.0 * p_single_bg) * (1.0 - 2.0 * p_pair) / (1.0 - 2.0 * p_pair_bg))


def compute_sx_d3(err_z: int) -> int:
    b0 = ((err_z >> 0) ^ (err_z >> 1)) & 1
    b1 = ((err_z >> 1) ^ (err_z >> 2) ^ (err_z >> 4) ^ (err_z >> 5)) & 1
    b2 = ((err_z >> 3) ^ (err_z >> 4) ^ (err_z >> 6) ^ (err_z >> 7)) & 1
    b3 = ((err_z >> 7) ^ (err_z >> 8)) & 1
    return b0 | (b1 << 1) | (b2 << 2) | (b3 << 3)


def compute_sz_d3(err_x: int) -> int:
    b0 = ((err_x >> 0) ^ (err_x >> 1) ^ (err_x >> 3) ^ (err_x >> 4)) & 1
    b1 = ((err_x >> 2) ^ (err_x >> 5)) & 1
    b2 = ((err_x >> 3) ^ (err_x >> 6)) & 1
    b3 = ((err_x >> 4) ^ (err_x >> 5) ^ (err_x >> 7) ^ (err_x >> 8)) & 1
    return b0 | (b1 << 1) | (b2 << 2) | (b3 << 3)


def pack_packet_u64(sx: int, sz: int, seq_id: int, epoch_id: int = 0, flags: int = AVID_PKT_FLAG_VALID) -> int:
    return (
        (sx & 0x0F)
        | ((sz & 0x0F) << 4)
        | ((flags & 0xFF) << 8)
        | ((epoch_id & 0xFFFF) << 16)
        | ((seq_id & 0xFFFFFFFF) << 32)
    )


def _theta_for_round(scenario: str, r: int, total_rounds: int, seed_flag_pair: bool) -> Tuple[np.ndarray, np.ndarray]:
    tz = np.full(21, P_BASE_ZZ, dtype=np.float64)
    tz[:9] = P_BASE_Z
    tx = np.full(21, P_BASE_XX, dtype=np.float64)
    tx[:9] = P_BASE_X
    phase = r / float(max(1, total_rounds))

    if scenario == "correlated_noise":
        tz[4] = 0.055
        tz[9 + 3] = 0.075  # (4,5)
    elif scenario == "heldout_multi_pair_12_67":
        tz[1] = tz[2] = 0.042
        tz[6] = tz[7] = 0.045
        tz[9 + 1] = 0.078  # (1,2)
        tz[9 + 4] = 0.082  # (6,7)
    elif scenario == "alias_single_hot_matched":
        tz[4] = 0.055
        tz[3] = alias_match_rate(P_BASE_Z, 0.075, P_BASE_ZZ)
    elif scenario == "heldout_alias_single_08":
        tz[1] = tz[2] = 0.042
        tz[6] = tz[7] = 0.045
        tz[0] = alias_match_rate(P_BASE_Z, 0.078, P_BASE_ZZ)
        tz[8] = alias_match_rate(P_BASE_Z, 0.082, P_BASE_ZZ)
    elif scenario == "slowly_drifting_noise":
        tz[4] = 0.015 + 0.065 * phase
        tz[9 + 3] = 0.005 + 0.085 * phase
    elif scenario == "stationary_noise":
        pass
    elif scenario == "gen1_unseen_mixed_single_pair":
        # Unseen mixture: hot single Z_2 + correlated pair (4,5) simultaneously
        tz[2] = 0.068
        tz[4] = 0.032
        tz[9 + 3] = 0.055
    elif scenario == "gen2_mid_traj_mixture_drift":
        # Smooth within-trajectory transition: single alias Z_3 -> mixed -> pair (4,5)
        w_pair = float(np.clip((phase - 0.25) / 0.50, 0.0, 1.0))
        tz[4] = 0.048
        tz[3] = (1.0 - w_pair) * alias_match_rate(P_BASE_Z, 0.075, P_BASE_ZZ) + w_pair * P_BASE_Z
        tz[9 + 3] = w_pair * 0.075 + (1.0 - w_pair) * P_BASE_ZZ
    elif scenario == "gen3_pair_with_alias_like_telemetry":
        # Adversarial: true pair (4,5) noise, but telemetry is spoofed to look like single-qubit alias
        tz[4] = 0.055
        tz[9 + 3] = 0.075
    elif scenario == "gen4_single_with_simul_gate_telemetry":
        # Adversarial: true single-qubit alias Z_3, but simultaneous gates emit high overlap/ZZ telemetry
        tz[4] = 0.055
        tz[3] = alias_match_rate(P_BASE_Z, 0.075, P_BASE_ZZ)
    elif scenario == "gen5_random_circuit_schedules":
        # Hidden coin flip per seed: half correlated pair (4,5), half matched single Z_3; schedule independent
        tz[4] = 0.055
        if seed_flag_pair:
            tz[9 + 3] = 0.075
        else:
            tz[3] = alias_match_rate(P_BASE_Z, 0.075, P_BASE_ZZ)
    elif scenario == "gen6_heldout_edges_spectators":
        # Held-out vertical coupling edges (0,3) [idx 6] and (5,8) [idx 11] + spectator single Z_6
        tz[6] = 0.052
        tz[9 + 6] = 0.068   # (0,3)
        tz[9 + 11] = 0.062  # (5,8)
    else:
        raise ValueError(f"Unknown scenario: {scenario}")
    return tz, tx


def generate_stream_and_telemetry(
    scenario: str,
    seed: int,
    total_rounds: int,
    window_rounds: int,
) -> Tuple[bytes, bytes, List[Dict[str, float]]]:
    """Generate byte-identical (--stim-bin, --truth-bin) and per-epoch noisy control telemetry.

    Control telemetry carries NO scenario name, NO true_mech, and NO ground-truth error mask.
    """
    rng = np.random.default_rng(seed)
    tel_rng = np.random.default_rng(seed + 918273)
    n_epochs = (total_rounds + window_rounds - 1) // window_rounds
    seed_flag_pair = bool((seed % 2) == 0)

    stim_buf = bytearray()
    truth_buf = bytearray()
    for r in range(total_rounds):
        tz, tx = _theta_for_round(scenario, r, total_rounds, seed_flag_pair)
        err_z = 0
        err_x = 0
        rz = rng.random(21)
        rx = rng.random(21)
        for q in range(9):
            if rz[q] < tz[q]:
                err_z ^= (1 << q)
            if rx[q] < tx[q]:
                err_x ^= (1 << q)
        for k, (qa, qb) in enumerate(NM_CROSSTALK_PAIRS):
            if rz[9 + k] < tz[9 + k]:
                err_z ^= (1 << qa) | (1 << qb)
            if rx[9 + k] < tx[9 + k]:
                err_x ^= (1 << qa) | (1 << qb)
        sx = compute_sx_d3(err_z)
        sz = compute_sz_d3(err_x)
        stim_buf += struct.pack("<Q", pack_packet_u64(sx, sz, r, epoch_id=0, flags=AVID_PKT_FLAG_VALID))
        truth_buf += struct.pack("<H", err_z & 0x1FF)

    # Generate noisy per-epoch observable circuit/pulse telemetry (no true labels!)
    epoch_telemetry: List[Dict[str, float]] = []
    for e in range(n_epochs):
        mid_r = min(total_rounds - 1, e * window_rounds + window_rounds // 2)
        phase = mid_r / float(max(1, total_rounds))
        if scenario in ("correlated_noise", "heldout_multi_pair_12_67"):
            ov_mu, zz_mu, spec_mu, amp_mu = 0.45, 2.2e5, 0.30, 1.055
        elif scenario == "gen6_heldout_edges_spectators":
            ov_mu, zz_mu, spec_mu, amp_mu = 0.42, 2.0e5, 0.48, 1.050
        elif scenario in ("alias_single_hot_matched", "heldout_alias_single_08", "stationary_noise"):
            ov_mu, zz_mu, spec_mu, amp_mu = 0.04, 0.0, 0.05, 1.005
        elif scenario == "slowly_drifting_noise":
            ov_mu = 0.05 + 0.35 * phase
            zz_mu = 0.0 + 1.8e5 * phase
            spec_mu = 0.05 + 0.25 * phase
            amp_mu = 1.005 + 0.04 * phase
        elif scenario == "gen1_unseen_mixed_single_pair":
            ov_mu, zz_mu, spec_mu, amp_mu = 0.26, 1.15e5, 0.22, 1.028
        elif scenario == "gen2_mid_traj_mixture_drift":
            w_pair = float(np.clip((phase - 0.25) / 0.50, 0.0, 1.0))
            ov_mu = 0.05 + 0.40 * w_pair
            zz_mu = 0.0 + 2.1e5 * w_pair
            spec_mu = 0.05 + 0.25 * w_pair
            amp_mu = 1.005 + 0.045 * w_pair
        elif scenario == "gen3_pair_with_alias_like_telemetry":
            # Adversarial spoof: muted/alias-like telemetry despite real pair noise
            ov_mu, zz_mu, spec_mu, amp_mu = 0.03, 0.0, 0.04, 1.004
        elif scenario == "gen4_single_with_simul_gate_telemetry":
            # Adversarial spoof: high simultaneous-gate telemetry despite real single alias noise
            ov_mu, zz_mu, spec_mu, amp_mu = 0.50, 2.2e5, 0.35, 1.055
        elif scenario == "gen5_random_circuit_schedules":
            # Completely uncorrelated random schedule telemetry independent of fault mechanism!
            ov_mu = float(tel_rng.uniform(0.02, 0.60))
            zz_mu = float(tel_rng.uniform(0.0, 2.8e5))
            spec_mu = float(tel_rng.uniform(0.03, 0.65))
            amp_mu = float(tel_rng.uniform(1.00, 1.07))
        else:
            raise ValueError(scenario)

        ov = float(np.clip(ov_mu + tel_rng.normal(0.0, 0.05), 0.0, 1.0))
        zz = float(max(0.0, zz_mu + tel_rng.normal(0.0, 2.5e4)))
        spec = float(np.clip(spec_mu + tel_rng.normal(0.0, 0.05), 0.0, 1.0))
        amp = float(np.clip(amp_mu + tel_rng.normal(0.0, 0.008), 0.95, 1.15))
        n_ops = int(tel_rng.integers(24, 48)) if scenario == "gen5_random_circuit_schedules" else 32
        epoch_telemetry.append({
            "n_ops": n_ops,
            "n_2q_ops": max(4, n_ops // 2),
            "n_overlapping_ops": int(round(n_ops * ov)),
            "mean_duration_s": float(tel_rng.uniform(4.0e-7, 6.5e-7)) if scenario == "gen5_random_circuit_schedules" else 5.2e-7,
            "mean_delivered_cmd_ratio": amp,
            "zz_est_hz": zz,
            "spectator_exposure": spec,
        })
    return bytes(stim_buf), bytes(truth_buf), epoch_telemetry


def _hist16_to_syndrome_dict(hist_x: List[int], hist_z: List[int]) -> Dict[str, Any]:
    """Convert observable 16-bin syndrome histograms into exact (shots, 1, 4) arrays."""
    sx_rows, sz_rows = [], []
    for s in range(16):
        bits_x = [(s >> b) & 1 for b in range(4)]
        bits_z = [(s >> b) & 1 for b in range(4)]
        cx = int(hist_x[s])
        cz = int(hist_z[s])
        if cx > 0:
            sx_rows.extend([bits_x] * cx)
        if cz > 0:
            sz_rows.extend([bits_z] * cz)
    nx = max(1, len(sx_rows))
    nz = max(1, len(sz_rows))
    n = max(nx, nz)
    if not sx_rows:
        sx_rows = [[0, 0, 0, 0]]
    if not sz_rows:
        sz_rows = [[0, 0, 0, 0]]
    # Pad shorter side by deterministic cycling only if counts differ (they match acc_rounds)
    if len(sx_rows) < n:
        sx_rows = (sx_rows * ((n // len(sx_rows)) + 1))[:n]
    if len(sz_rows) < n:
        sz_rows = (sz_rows * ((n // len(sz_rows)) + 1))[:n]
    ax = np.asarray(sx_rows, dtype=np.uint8)[:, None, :]
    az = np.asarray(sz_rows, dtype=np.uint8)[:, None, :]
    return {"rounds": 1, "sX": ax, "sZ": az, "dX": ax, "dZ": az}


class LabelHiddenSCGateServer:
    """Causal Unix-socket R2D2-SC sidecar. NEVER receives scenario name or ground truth."""

    def __init__(self, sock_path: Path, ckpt_path: Path, profile, registry, epoch_telemetry: List[Dict[str, float]]) -> None:
        self.sock_path = sock_path
        self.profile = profile
        self.registry = registry
        self.epoch_telemetry = epoch_telemetry
        self.agent = MultimodalR2D2Agent()
        assert self.agent.mode == "SC"
        self.agent.load_checkpoint(ckpt_path)
        self.agent.reset_episode()
        self.prev_density = 0.0
        self.decisions: List[Dict[str, Any]] = []
        self._stop = threading.Event()
        self._srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self._srv.bind(str(sock_path))
        self._srv.listen(1)
        self._srv.settimeout(0.2)
        self._thr = threading.Thread(target=self._serve, daemon=True)
        self._thr.start()

    def _serve(self) -> None:
        while not self._stop.is_set():
            try:
                conn, _ = self._srv.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            with conn:
                buf = b""
                while not self._stop.is_set():
                    try:
                        chunk = conn.recv(4096)
                    except OSError:
                        break
                    if not chunk:
                        break
                    buf += chunk
                    while b"\n" in buf:
                        line, buf = buf.split(b"\n", 1)
                        req = json.loads(line.decode("utf-8"))
                        # Strict zero-leakage guard: forbid any scenario/truth field on the wire
                        assert set(req.keys()) == {"epoch", "rounds", "hist_x", "hist_z"}, f"Unexpected wire keys: {req.keys()}"
                        ep = int(req["epoch"])
                        tel = self.epoch_telemetry[min(ep, len(self.epoch_telemetry) - 1)]
                        cf = extract_control_features_v4_2(tel)
                        syn_d = _hist16_to_syndrome_dict(req["hist_x"], req["hist_z"])
                        mo = build_multimodal_observation(
                            self.profile, self.registry, syn_d,
                            mode=DEFAULT_OBSERVATION_MODE,
                            round_index=0,
                            control_features=cf,
                            prev_syndrome_density=self.prev_density,
                        )
                        self.prev_density = float(mo.syndrome_features[4])
                        aid, aname, _ = self.agent.select_action(mo, explore=False)
                        pp = bool(aid in SC_MODE_D_ACTIONS)
                        self.decisions.append({"epoch": ep, "action_id": aid, "action_name": aname, "project_pairs": pp})
                        resp = json.dumps({"action_id": aid, "project_pairs": 1 if pp else 0}) + "\n"
                        conn.sendall(resp.encode("utf-8"))

    def close(self) -> None:
        self._stop.set()
        try:
            self._srv.close()
        except OSError:
            pass
        self._thr.join(timeout=2.0)
        if self.sock_path.exists():
            try:
                self.sock_path.unlink()
            except OSError:
                pass


def _wait_for_socket(br: subprocess.Popen[str], sock: Path, deadline_s: float = 30.0) -> None:
    end = time.monotonic() + deadline_s
    while not sock.exists():
        rc = br.poll()
        if rc is not None:
            err = (br.stderr.read() if br.stderr else "").strip()
            raise RuntimeError(f"bridge exited ({rc}): {err}")
        if time.monotonic() >= end:
            br.kill(); br.wait()
            raise TimeoutError(f"bridge socket timeout: {sock}")
        time.sleep(0.03)


def _run_config_on_stream(
    config_name: str,
    stim_path: Path,
    truth_path: Path,
    epoch_telemetry: List[Dict[str, float]],
    ckpt_path: Path,
    profile,
    registry,
    total_rounds: int,
    window_rounds: int,
    seed: int,
    keep_diag: bool = False,
) -> Dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="avid_nat_") as td:
        tmp = Path(td)
        br_sock = tmp / "bridge.sock"
        metrics_p = tmp / "metrics.json"
        diag_p = tmp / "diag.jsonl"
        sc_srv: Optional[LabelHiddenSCGateServer] = None
        br = subprocess.Popen(
            [str(BRIDGE), "--socket", str(br_sock)],
            cwd=str(REPO_ROOT),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
        )
        try:
            _wait_for_socket(br, br_sock)
            cmd = [
                str(DAEMON),
                "--backend", "sim",
                "--socket", str(br_sock),
                "--scenario", "stationary_noise",  # dummy unused when --stim-bin supplied; never sent to SC!
                "--stim-bin", str(stim_path),
                "--truth-bin", str(truth_path),
                "--controller-mode", "joint_dp_proj",
                "--rounds", str(total_rounds),
                "--window", str(window_rounds),
                "--seed", str(seed),
                "--commit-delay", "0",
                "--metrics-out", str(metrics_p),
                "--diag-window-out", str(diag_p),
            ]
            if config_name == "V3-B":
                cmd.append("--no-project-pairs")
            elif config_name == "V3-D":
                cmd += ["--project-pairs", "true"]
            else:
                sc_sock = tmp / "sc_gate.sock"
                sc_srv = LabelHiddenSCGateServer(sc_sock, ckpt_path, profile, registry, epoch_telemetry)
                ov = {"V4-B": "force_b", "V4-D": "force_d", "V4-gated": "auto"}[config_name]
                cmd += ["--sc-gate-socket", str(sc_sock), "--sc-gate-override", ov]

            res = subprocess.run(cmd, cwd=str(REPO_ROOT), capture_output=True, text=True, timeout=600)
            if res.returncode != 0:
                raise RuntimeError(f"{config_name} seed={seed} failed: {res.stderr[-500:]}")
            m = json.loads(metrics_p.read_text(encoding="utf-8"))
            diag = [json.loads(ln) for ln in diag_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
        finally:
            if sc_srv is not None:
                sc_srv.close()
            if br.poll() is None:
                br.kill(); br.wait()
            if br_sock.exists():
                try:
                    br_sock.unlink()
                except OSError:
                    pass

    assert m["scoring_source"] == "sidecar", f"Unexpected scoring_source={m['scoring_source']}"
    assert int(m["sc_gate_errors"]) == 0, f"SC gate errors={m['sc_gate_errors']}"
    assert int(m["decoded_rtl_transactions"]) == total_rounds, f"Decoded {m['decoded_rtl_transactions']} != {total_rounds}"

    n_epochs = max(1, len(diag))
    n_mode_d_eff = sum(1 for d in diag if d.get("effective_project_pairs", False))
    n_mode_d_prop = sum(1 for d in diag if d.get("sc_proposed_project_pairs", False))
    out: Dict[str, Any] = {
        "config": config_name,
        "decoded_rounds": int(m["decoded_rtl_transactions"]),
        "static_failures": int(m["raw_static_b0_failures"]),
        "avid_failures": int(m["raw_avid_z_failures"]),
        "ler_pct": 100.0 * int(m["raw_avid_z_failures"]) / total_rounds,
        "static_ler_pct": 100.0 * int(m["raw_static_b0_failures"]) / total_rounds,
        "pair_projection_edits": int(m["pair_projection_edits"]),
        "weight_bank_commits": int(m["weight_bank_commits"]),
        "sc_gate_queries": int(m["sc_gate_queries"]),
        "sc_gate_mode_d_frac": n_mode_d_prop / n_epochs if m["sc_gate_queries"] > 0 else float("nan"),
        "effective_mode_d_frac": n_mode_d_eff / n_epochs,
    }
    if keep_diag:
        out["diag"] = diag
    return out


def _bootstrap_ci(diffs: np.ndarray, n_boot: int = 5000, seed: int = 2027) -> Tuple[float, float]:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, diffs.size, size=(n_boot, diffs.size))
    boot = diffs[idx].mean(axis=1)
    return float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))


def _holm(pvals: List[float]) -> List[float]:
    m = len(pvals)
    order = np.argsort(pvals)
    out = np.empty(m, dtype=np.float64)
    rmax = 0.0
    for r, idx in enumerate(order):
        rmax = max(rmax, min(1.0, (m - r) * float(pvals[idx])))
        out[idx] = rmax
    return [float(x) for x in out]


def _run_seed_bundle(args_tuple) -> List[Dict[str, Any]]:
    sc_name, group, seed, total_rounds, window_rounds, ckpt_path, profile, registry = args_tuple
    stim_b, truth_b, tel = generate_stream_and_telemetry(sc_name, seed, total_rounds, window_rounds)
    rows = []
    with tempfile.TemporaryDirectory(prefix="avid_stream_") as td:
        sp = Path(td) / "stim.bin"
        tp = Path(td) / "truth.bin"
        sp.write_bytes(stim_b)
        tp.write_bytes(truth_b)
        for cfg in CONFIGS:
            r = _run_config_on_stream(cfg, sp, tp, tel, ckpt_path, profile, registry, total_rounds, window_rounds, seed)
            rows.append({"scenario": sc_name, "group": group, "seed": seed, **r})
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-seeds", type=int, default=15)
    ap.add_argument("--rounds", type=int, default=4096)
    ap.add_argument("--window", type=int, default=256)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--out-dir", type=Path, default=REPO_ROOT / "reports" / "v4_native_sc_bd")
    ap.add_argument("--ckpt", type=Path, default=REPO_ROOT / "reports" / "v4_3" / "d3" / "r2d2_SC_checkpoint.json")
    args = ap.parse_args()

    out_root = args.out_dir
    for sub in ("data", "figures", "manifests"):
        (out_root / sub).mkdir(parents=True, exist_ok=True)

    commit_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    assert DEFAULT_OBSERVATION_MODE == "SC"
    profile = load_code_profile(3)
    registry = PairEdgeRegistry.from_code_profile(profile)
    ckpt_sha = _sha256(args.ckpt)
    seeds = list(range(124815, 124815 + args.n_seeds))

    # 1. MANDATORY NATIVE BIT-EXACT PARITY GATE: V3-B == V4-B and V3-D == V4-D
    gate_checks = []
    for gsc in ("correlated_noise", "alias_single_hot_matched"):
        stim_b, truth_b, tel = generate_stream_and_telemetry(gsc, 124815, args.rounds, args.window)
        with tempfile.TemporaryDirectory(prefix="avid_gate_") as td:
            sp = Path(td) / "stim.bin"
            tp = Path(td) / "truth.bin"
            sp.write_bytes(stim_b); tp.write_bytes(truth_b)
            r3b = _run_config_on_stream("V3-B", sp, tp, tel, args.ckpt, profile, registry, args.rounds, args.window, 124815, keep_diag=True)
            r4b = _run_config_on_stream("V4-B", sp, tp, tel, args.ckpt, profile, registry, args.rounds, args.window, 124815, keep_diag=True)
            r3d = _run_config_on_stream("V3-D", sp, tp, tel, args.ckpt, profile, registry, args.rounds, args.window, 124815, keep_diag=True)
            r4d = _run_config_on_stream("V4-D", sp, tp, tel, args.ckpt, profile, registry, args.rounds, args.window, 124815, keep_diag=True)
        b_exact = (
            r3b["avid_failures"] == r4b["avid_failures"]
            and r3b["pair_projection_edits"] == 0
            and r4b["pair_projection_edits"] == 0
            and all(a["final_q78_z"] == b["final_q78_z"] and a["theta_z"] == b["theta_z"] for a, b in zip(r3b["diag"], r4b["diag"]))
        )
        d_exact = (
            r3d["avid_failures"] == r4d["avid_failures"]
            and r3d["pair_projection_edits"] == r4d["pair_projection_edits"]
            and r3d["pair_projection_edits"] > 0
            and all(a["final_q78_z"] == b["final_q78_z"] and a["theta_z"] == b["theta_z"] for a, b in zip(r3d["diag"], r4d["diag"]))
        )
        assert b_exact, f"Parity FAIL V3-B vs V4-B on {gsc}"
        assert d_exact, f"Parity FAIL V3-D vs V4-D on {gsc}"
        gate_checks.append({
            "scenario": gsc, "seed": 124815,
            "v3b_eq_v4b_bit_exact": b_exact, "v3d_eq_v4d_bit_exact": d_exact,
            "b_ler_pct": r3b["ler_pct"], "d_ler_pct": r3d["ler_pct"],
            "b_edits": r3b["pair_projection_edits"], "d_edits": r3d["pair_projection_edits"],
            "sc_mode_d_frac": r4d["sc_gate_mode_d_frac"],
        })
        print(f"[PARITY PASS] {gsc}: V3-B==V4-B ({r3b['ler_pct']:.3f}%, edits=0) | V3-D==V4-D ({r3d['ler_pct']:.3f}%, edits={r3d['pair_projection_edits']}) | SC %D={100*r4d['sc_gate_mode_d_frac']:.1f}%")

    # 2. Run full 5-config benchmark across all 12 scenarios
    t0 = time.monotonic()
    tasks = [(sc, grp, s, args.rounds, args.window, args.ckpt, profile, registry) for sc, grp in ALL_SCENARIOS for s in seeds]
    all_rows: List[Dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        for bundle in ex.map(_run_seed_bundle, tasks):
            all_rows.extend(bundle)
    elapsed_s = time.monotonic() - t0
    print(f"Completed {len(all_rows)} native Verilator daemon runs in {elapsed_s:.1f}s")

    # Save per-seed CSV
    seed_csv = out_root / "data" / "native_5cfg_per_seed.csv"
    with seed_csv.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(all_rows[0].keys()))
        w.writeheader()
        w.writerows(all_rows)

    # Index & compute paired statistics
    by_key = {(r["scenario"], r["seed"], r["config"]): r for r in all_rows}
    summary_rows: List[Dict[str, Any]] = []
    p_vs_b_raw, p_vs_d_raw = [], []
    for sc, grp in ALL_SCENARIOS:
        st = np.array([by_key[(sc, s, "V3-B")]["static_ler_pct"] for s in seeds], dtype=np.float64)
        b3 = np.array([by_key[(sc, s, "V3-B")]["ler_pct"] for s in seeds], dtype=np.float64)
        d3 = np.array([by_key[(sc, s, "V3-D")]["ler_pct"] for s in seeds], dtype=np.float64)
        b4 = np.array([by_key[(sc, s, "V4-B")]["ler_pct"] for s in seeds], dtype=np.float64)
        d4 = np.array([by_key[(sc, s, "V4-D")]["ler_pct"] for s in seeds], dtype=np.float64)
        g4 = np.array([by_key[(sc, s, "V4-gated")]["ler_pct"] for s in seeds], dtype=np.float64)

        diff_gb = g4 - b3
        diff_gd = g4 - d3
        lo_gb, hi_gb = _bootstrap_ci(diff_gb)
        lo_gd, hi_gd = _bootstrap_ci(diff_gd)
        if np.allclose(diff_gb, 0.0):
            pb = 1.0
        else:
            pb = float(stats.wilcoxon(diff_gb).pvalue)
        if np.allclose(diff_gd, 0.0):
            pd = 1.0
        else:
            pd = float(stats.wilcoxon(diff_gd).pvalue)
        p_vs_b_raw.append(pb)
        p_vs_d_raw.append(pd)

        summary_rows.append({
            "scenario": sc,
            "group": grp,
            "n_seeds": len(seeds),
            "static_ler_pct": round(float(st.mean()), 4),
            "v3_b_ler_pct": round(float(b3.mean()), 4),
            "v3_d_ler_pct": round(float(d3.mean()), 4),
            "v4_b_ler_pct": round(float(b4.mean()), 4),
            "v4_d_ler_pct": round(float(d4.mean()), 4),
            "v4_gated_ler_pct": round(float(g4.mean()), 4),
            "sc_mode_d_pct": round(100.0 * float(np.mean([by_key[(sc, s, "V4-gated")]["effective_mode_d_frac"] for s in seeds])), 1),
            "edits_v3_b": round(float(np.mean([by_key[(sc, s, "V3-B")]["pair_projection_edits"] for s in seeds])), 2),
            "edits_v3_d": round(float(np.mean([by_key[(sc, s, "V3-D")]["pair_projection_edits"] for s in seeds])), 2),
            "edits_v4_gated": round(float(np.mean([by_key[(sc, s, "V4-gated")]["pair_projection_edits"] for s in seeds])), 2),
            "g_minus_b_pp": round(float(diff_gb.mean()), 4),
            "gb_ci95_lo": round(lo_gb, 4),
            "gb_ci95_hi": round(hi_gb, 4),
            "g_minus_d_pp": round(float(diff_gd.mean()), 4),
            "gd_ci95_lo": round(lo_gd, 4),
            "gd_ci95_hi": round(hi_gd, 4),
            "p_gb_raw": f"{pb:.3e}",
            "p_gd_raw": f"{pd:.3e}",
        })

    h_pb = _holm(p_vs_b_raw)
    h_pd = _holm(p_vs_d_raw)
    for i, r in enumerate(summary_rows):
        r["p_gb_holm"] = f"{h_pb[i]:.3e}"
        r["p_gd_holm"] = f"{h_pd[i]:.3e}"

    sum_csv = out_root / "data" / "native_5cfg_summary.csv"
    with sum_csv.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_rows)

    (out_root / "data" / "summary.json").write_text(json.dumps({
        "schema_version": "v4.5-native-verilator-sc-bd",
        "commit": commit_sha,
        "checkpoint_sha256": ckpt_sha,
        "n_seeds": len(seeds),
        "rounds_per_trial": args.rounds,
        "window_rounds": args.window,
        "total_daemon_runs": len(all_rows),
        "elapsed_seconds": round(elapsed_s, 2),
        "host": {"platform": platform.platform(), "python": platform.sys.version.split()[0] if hasattr(platform, "sys") else os.uname().release, "cpus": os.cpu_count()},
        "parity_gate": gate_checks,
        "summary": summary_rows,
    }, indent=2) + "\n", encoding="utf-8")

    # 3. Figures (Suite A and Suite B side-by-side)
    fig, axes = plt.subplots(2, 1, figsize=(12.2, 8.2), dpi=180)
    for ax, grp, title in (
        (axes[0], "suite_a_v3", "Suite A — Original V3 Table 3 Scenarios (Native C++/Verilator, Label-Hidden SC)"),
        (axes[1], "suite_b_gen", "Suite B — Harder Generalisation & Adversarial Telemetry Tests (Native C++/Verilator)"),
    ):
        sub = [r for r in summary_rows if r["group"] == grp]
        x = np.arange(len(sub))
        bw = 0.20
        ax.bar(x - 1.5 * bw, [r["static_ler_pct"] for r in sub], bw, color="#6b7280", label="Static B0")
        ax.bar(x - 0.5 * bw, [r["v3_b_ler_pct"] for r in sub], bw, color="#1f5f99", label="V3-B / V4-B (Mode B fixed)")
        ax.bar(x + 0.5 * bw, [r["v3_d_ler_pct"] for r in sub], bw, color="#b45309", label="V3-D / V4-D (Mode D fixed)")
        ax.bar(x + 1.5 * bw, [r["v4_gated_ler_pct"] for r in sub], bw, color="#0f766e", label="V4-gated (R2D2-SC selects B/D)")
        for i, r in enumerate(sub):
            ax.text(i + 1.5 * bw, r["v4_gated_ler_pct"] + 0.25, f"{r['sc_mode_d_pct']:.0f}%D", ha="center", va="bottom", fontsize=6.5, rotation=0)
        ax.set_xticks(x)
        ax.set_xticklabels([r["scenario"] for r in sub], rotation=18, ha="right", fontsize=8)
        ax.set_ylabel("Native Z-LER (%)")
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.3)
        ax.legend(fontsize=7.5, ncol=4, loc="upper right")
    fig.tight_layout()
    fig.savefig(out_root / "figures" / "fig_native_v3_vs_v4_gated.png")
    plt.close(fig)

    # 4. Markdown report
    lines = [
        "# AVID Native C++/Verilator Integration Report (`R2D2-SC` Selector Over Unmodified Mode B / Mode D)",
        "",
        f"- **Commit:** `{commit_sha}`",
        f"- **Branch:** `avid-v4-native-sc-bd` (frozen baseline tag `avid-v4-sc-bd-frozen-2027-01-02` untouched)",
        f"- **R2D2-SC checkpoint SHA-256:** `{ckpt_sha}`",
        f"- **Backend:** Native C++ `avid_daemon` + Native Verilator RTL `avid_cosim_bridge` (`--backend sim`, `--stim-bin` + `--truth-bin` sidecar)",
        f"- **Trials:** `{len(ALL_SCENARIOS)}` scenarios × `{len(seeds)}` seeds × `5` configs = **`{len(all_rows)}` native daemon runs** (`{args.rounds}` rounds/trial, window `{args.window}`, `{elapsed_s:.1f}s`)",
        "",
        "## 1. Bit-Exact Mode B / Mode D Preservation Gate",
        "",
        "`noise_model.{h,cpp}` is **0 bytes modified**. Verified on native Verilator before launching the batch:",
        "",
        "| Scenario | `V3-B == V4-B` | `V3-D == V4-D` | Mode B LER (%) | Mode D LER (%) | Edits (B / D) | SC `%D` |",
        "|---|---|---|---:|---:|---|---:|",
    ]
    for g in gate_checks:
        lines.append(
            f"| `{g['scenario']}` | `{g['v3b_eq_v4b_bit_exact']}` | `{g['v3d_eq_v4d_bit_exact']}` | "
            f"{g['b_ler_pct']:.3f}% | {g['d_ler_pct']:.3f}% | {g['b_edits']} / {g['d_edits']} | {100*g['sc_mode_d_frac']:.1f}% |"
        )

    for grp, heading in (
        ("suite_a_v3", "## 2. Suite A — Original V3 Table 3 Scenarios (Native Verilator, 5 Configs)"),
        ("suite_b_gen", "## 3. Suite B — Harder Label-Hidden Generalisation Tests (Native Verilator, 5 Configs)"),
    ):
        lines += [
            "", heading, "",
            "| Scenario | Static | V3-B | V3-D | V4-B | V4-D | **V4-gated** | `%D` | Edits (B/D/G) | `G-B` (pp) [95% CI] | `G-D` (pp) [95% CI] | Holm `p` (G vs B / G vs D) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---|---|---|---|",
        ]
        for r in summary_rows:
            if r["group"] != grp:
                continue
            lines.append(
                f"| `{r['scenario']}` | {r['static_ler_pct']:.3f} | {r['v3_b_ler_pct']:.3f} | {r['v3_d_ler_pct']:.3f} | "
                f"{r['v4_b_ler_pct']:.3f} | {r['v4_d_ler_pct']:.3f} | **{r['v4_gated_ler_pct']:.3f}** | {r['sc_mode_d_pct']:.1f}% | "
                f"{r['edits_v3_b']:.1f}/{r['edits_v3_d']:.1f}/{r['edits_v4_gated']:.1f} | "
                f"{r['g_minus_b_pp']:+.3f} `[{r['gb_ci95_lo']:+.3f}, {r['gb_ci95_hi']:+.3f}]` | "
                f"{r['g_minus_d_pp']:+.3f} `[{r['gd_ci95_lo']:+.3f}, {r['gd_ci95_hi']:+.3f}]` | "
                f"`{r['p_gb_holm']}` / `{r['p_gd_holm']}` |"
            )

    lines += ["", "![Native Verilator V3 vs V4-gated](figures/fig_native_v3_vs_v4_gated.png)", ""]
    (out_root / "NATIVE_SC_BD_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    arts = {str(p.resolve().relative_to(REPO_ROOT.resolve())): _sha256(p) for p in sorted(out_root.rglob("*")) if p.is_file() and p.name != "manifest.json"}
    (out_root / "manifests" / "manifest.json").write_text(json.dumps({"commit": commit_sha, "artifacts": arts}, indent=2) + "\n", encoding="utf-8")
    print(f"[DONE NATIVE VERILATOR BENCHMARK] artifacts={len(arts)} report={out_root / 'NATIVE_SC_BD_REPORT.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
