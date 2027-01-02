"""Generate and inspect seeded sparse AR(1) coupling traces (AVID V4)."""

from simulation.reference.code_model.code_registry import load_code_profile
from simulation.stimulus.hardware.noise.spatial_correlated_generator import generate_sparse_coupling_trajectories


def main() -> None:
    p = load_code_profile(3)
    tr = generate_sparse_coupling_trajectories(p.code.zz_edges, n_steps=32, active_k=4, seed=2026)
    print(f"edges={tr.edges}, mean_zz_hz={tr.zz_hz.mean():.1f}, mean_xx_hz={tr.xx_hz.mean():.1f}, mean_xz_hz={tr.xz_hz.mean():.1f}")


if __name__ == "__main__":
    main()
