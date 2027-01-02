# AVID logical-label audit: v1 and v2

Dhaya, 30 December 2026. Code: rotated d=3 surface code, [[9,1,3]].

## Versions

| Item | Revision |
|---|---|
| avid-dq-v1.0.0 generator | `861a848` |
| Label fix | `c121f63` |
| avid-dq-v2.0.0 generator | `5d48d1f` |
| v2 data merged (PR #48) | `4a7cee2` |
| v2 WP1–5 results, B1 rerun | `1fc253a` |

## Label conventions (parity over data qubits, row-major 0–8)

| Field | v1 (wrong) | v2 (corrected) |
|---|---|---|
| `logical_z` (from `err_z_mask`) | {0,1,2} | {0,3,6} |
| `logical_x` (from `err_x_mask`) | {0,3,6} | {0,1,2} |

## Effect on the data (393,216 rows; inputs identical)

| Quantity | Change |
|---|---|
| `logical_z` | 39,599 rows |
| `logical_x` | 12,274 rows |
| `joint_logical_class` | 50,588 rows |
| `ref_corr_z` / `ref_corr_x` | 20,257 / 8,219 rows |
| Mean static error rate | 4.912% → 5.546% |
| Mean Bayes floor | 3.136% (unchanged) |

## Affected experiments

| Result | Status on v2 |
|---|---|
| WP5 B1 supervised decoders | Rerun; see below |
| WP2 static error rate and ambiguity; WP3 | Rerun; some values changed |
| WP1; WP4 | Rerun; differing files not yet reviewed |
| WP5 B2 closed-loop control | Rerun; compared Z-error rates unchanged |
| WP5 report of 26 Dec, section 3.2 | Still quotes v1 B1 numbers |

## WP5 B1: Z error rate on the test split (131,072 shots)

| Model | v1, committed settings | v2, committed settings | v2, longer training |
|---|---|---|---|
| Static lookup table | 11.387% | 6.943% | 6.943% |
| MLP | 6.966% | 7.808% | 6.907% |
| LSTM | 6.966% | 7.808% | 7.052% |
| ST-transformer | 6.966% | 7.808% | 7.021% |
| GNN | 6.966% | 7.808% | 7.092% |

- With committed settings, the v2 rerun reproduces 7.808% and no model predicts 1 on any shot. This equals the share of test rows with `logical_z` = 1.
- Longer training (147,456 shots, 10 epochs) removes the all-zero output. All four models are then close to the static table (6.907–7.092% vs 6.943%).
- This is a single run, so the small differences from the static table do not establish an advantage either way.

## Outstanding

1. Repeat B1 over several seeds.
2. Review the changed WP1 and WP4 files.
3. Update section 3.2 of the WP5 report.
4. Confirm the outcome of Tirtha's tests on v2 before it is designated the version for future work.

## Scope

Veladi's synthetic release is not covered here and should keep a separate identifier.
