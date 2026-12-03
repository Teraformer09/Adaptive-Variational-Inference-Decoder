import json
import hashlib
import platform
from pathlib import Path
from datetime import datetime, timezone

import numpy as np

from training.environments import qec_episode_generator as qeg
from training.models.r2d2_network import ACTION_DEFINITIONS

OUT = Path("task29_evidence/calibration_ablation")
SEEDS = list(range(2026, 2058))
FAMILIES = [
    "gaussian_stationary",
    "ou_drift",
    "nonstationary_burst",
]
EPOCHS = 16
WINDOW_ROUNDS = 256
ACTION_ID = 1

class FixedActionPolicy:
    input_dim = 82
    num_actions = 6

    def zero_state(self):
        return np.zeros(64), np.zeros(64)

    def step(self, obs, h, c):
        return {
            "action_id": ACTION_ID,
            "qubit_gains": np.zeros(9),
            "h_next": h.copy(),
            "c_next": c.copy(),
        }

def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()

def evaluate(force_recalibrate):
    ACTION_DEFINITIONS[ACTION_ID]["recalibrate"] = force_recalibrate
    rows = []
    policy = FixedActionPolicy()

    for seed in SEEDS:
        static_fail = decoded_fail = 0
        action_ids = set()

        for family in FAMILIES:
            rec = qeg.generate_v2_qec_episode(
                family=family,
                seed=seed,
                split_name="test",
                num_epochs=EPOCHS,
                policy_net=policy,
                epsilon=0.0,
                window_rounds=WINDOW_ROUNDS,
                observation_mode="full_82d",
            )
            static_fail += int(np.sum(rec.static_failures))
            decoded_fail += int(np.sum(rec.decoded_failures))
            action_ids.update(int(x) for x in rec.actions)

        shots = len(FAMILIES) * EPOCHS * WINDOW_ROUNDS
        rows.append({
            "seed": seed,
            "shots": shots,
            "static_failures": static_fail,
            "decoded_failures": decoded_fail,
            "decoded_ler": decoded_fail / shots,
            "action_ids": sorted(action_ids),
        })

    return rows

original = bool(ACTION_DEFINITIONS[ACTION_ID]["recalibrate"])

try:
    off = evaluate(False)
    on = evaluate(True)
finally:
    ACTION_DEFINITIONS[ACTION_ID]["recalibrate"] = original

off_ler = np.array([r["decoded_ler"] for r in off])
on_ler = np.array([r["decoded_ler"] for r in on])
delta = on_ler - off_ler

rng = np.random.default_rng(29001)
boot = np.empty(10000)
for i in range(len(boot)):
    idx = rng.integers(0, len(SEEDS), len(SEEDS))
    boot[i] = delta[idx].mean()

shots = sum(r["shots"] for r in off)
off_fail = sum(r["decoded_failures"] for r in off)
on_fail = sum(r["decoded_failures"] for r in on)

layer2 = Path.home() / "avid-e2e/layer2/training/environments/qec_episode_generator.py"
layer2_policy = Path.home() / "avid-e2e/layer2/training/models/r2d2_network.py"

result = {
    "experiment": "fixed_action_temporal_recalibration_on_off",
    "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    "seeds": SEEDS,
    "families": FAMILIES,
    "epochs": EPOCHS,
    "window_rounds": WINDOW_ROUNDS,
    "action_id": ACTION_ID,
    "temporal_beta": float(ACTION_DEFINITIONS[ACTION_ID]["temporal_beta"]),
    "shots_per_arm": shots,
    "off": {
        "failures": off_fail,
        "ler": off_fail / shots,
        "per_seed": off,
    },
    "on": {
        "failures": on_fail,
        "ler": on_fail / shots,
        "per_seed": on,
    },
    "paired": {
        "mean_ler_delta_on_minus_off": float(delta.mean()),
        "bootstrap_95_ci": np.quantile(boot, [0.025, 0.975]).tolist(),
        "seeds_improved": int(np.sum(delta < 0)),
        "seeds_regressed": int(np.sum(delta > 0)),
        "static_failures_identical": all(
            a["static_failures"] == b["static_failures"]
            for a, b in zip(off, on)
        ),
        "action_sets_off": sorted({tuple(r["action_ids"]) for r in off}),
        "action_sets_on": sorted({tuple(r["action_ids"]) for r in on}),
    },
    "environment": {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "platform": platform.platform(),
    },
    "source_sha256": {
        str(layer2): sha256(layer2),
        str(layer2_policy): sha256(layer2_policy),
    },
}

out_file = OUT / "calibration_ablation_rerun.json"
out_file.write_text(json.dumps(result, indent=2) + "\n")

print(json.dumps({
    "output": str(out_file),
    "shots_per_arm": shots,
    "off_ler": off_fail / shots,
    "on_ler": on_fail / shots,
    "mean_paired_delta": float(delta.mean()),
    "bootstrap_95_ci": result["paired"]["bootstrap_95_ci"],
    "static_failures_identical": result["paired"]["static_failures_identical"],
    "action_sets_off": result["paired"]["action_sets_off"],
    "action_sets_on": result["paired"]["action_sets_on"],
}, indent=2))
