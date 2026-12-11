# Sachin: independent run of AVID_UNIFIED_RC_2026-12-11

Start with `ACCEPTANCE_REPORT.md` (draft).

Scripts in `logs/` expect the checkout under test mounted at `/w/frozen`, this folder's `logs/` at `/w/logs` and an output folder at `/w/out`, in the image built from `env/` (the first Dockerfile needs a CA bundle saved beside it as `cacert.pem`).
