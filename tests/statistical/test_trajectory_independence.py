"""Phase 10 statistical test (T96): Trajectory seed independence & non-duplicate pairing."""

from __future__ import annotations

from simulation.runtime.experiment_seed_manager import ExperimentSeedManager


def test_trajectory_seed_independence_and_pairing():
    seeds = [ExperimentSeedManager(3000 + i).derive("aer_shots", 0) for i in range(25)]
    assert len(set(seeds)) == len(seeds)
    # Pairing via fork_paired yields identical streams for matched modes A-E.
    a = ExperimentSeedManager(4040)
    b = a.fork_paired()
    for name in ("pulse_schedule", "ar1_couplings", "aer_shots"):
        assert a.derive(name, 0) == b.derive(name, 0)
