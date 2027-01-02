"""V4 Test — Spectator crosstalk stays strictly constrained to graph neighbors."""

from simulation.stimulus.hardware.noise.spectator_crosstalk import build_spectator_events, find_spectator_edges


def test_spectator_crosstalk_uses_only_graph_edges() -> None:
    edges = [(0, 1), (1, 2), (3, 4)]
    spec = find_spectator_edges(active_qubits={0}, coupling_edges=edges)
    assert spec == [(0, 1)]
    evs = build_spectator_events(active_qubits={0}, coupling_edges=edges, spectator_rate=0.01)
    assert len(evs) == 1 and evs[0].pair == (0, 1)
