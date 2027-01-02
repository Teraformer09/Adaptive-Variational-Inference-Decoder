"""T43 — Unit tests for pulse_interface, pulse_schedule_builder, waveform_generator, channel_mapper, pulse_executor & pulse_trace_v1."""

from pathlib import Path
import yaml

from simulation.stimulus.hardware.circuits.dynamic_circuit_manager import DynamicCircuitConfig, DynamicCircuitManager
from simulation.stimulus.hardware.pulse.control_channel_mapper import map_operation_to_channel
from simulation.stimulus.hardware.pulse.pulse_executor import execute_time_varying_pulse_pair
from simulation.stimulus.hardware.pulse.pulse_interface import PulseOperationRecord
from simulation.stimulus.hardware.pulse.pulse_schedule_builder import build_pulse_schedule
from simulation.stimulus.hardware.pulse.waveform_generator import sample_waveform

REPO_ROOT = Path(__file__).resolve().parents[3]


def test_pulse_engine_contract_and_components() -> None:
    contract = yaml.safe_load((REPO_ROOT / "architecture/contracts/pulse_trace_v1.yaml").read_text())
    assert contract["contract_id"] == "pulse_trace_v1"
    assert contract["qiskit_pulse_required"] is False

    assert map_operation_to_channel("cx", (9, 0)) == "cr_q9_q0"
    assert map_operation_to_channel("h", (0,)) == "drive_q0"
    assert map_operation_to_channel("measure", (9,)) == "meas_q9"
    _, wf = sample_waveform("gaussian", 5.2e-7, 1.0e6, n_samples=16)
    assert len(wf) == 16

    built = DynamicCircuitManager().build(DynamicCircuitConfig("pu", "1.0", distance=3, rounds=2))
    sched = build_pulse_schedule(built.circuit, seed=2027)
    assert isinstance(sched.operations[0], PulseOperationRecord)
    ev = execute_time_varying_pulse_pair((9, 0), timesteps=12)
    assert ev.unitarity_defect < 1e-11
