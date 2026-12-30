# Changelog

## 1.1.0 — 2026-12-29
- Retain original primary FDH workflow, frozen source, expected results, environment and original verification record.
- Integrate the exploratory account, recurrence, pair concentration, lag and simulated-policy research sources and aggregate outputs used in the manuscript.
- Add the explicit-input FDH replay adapter with input hash checks and score-identity receipt; prevent overwriting retained result tables in new verification commands.
- Provide separate pinned exploratory dependencies, an artificial offline example, exact-allocation and CLI tests, archive table reconstruction, original score-tail verification and historical simulated-policy aggregate checks.
- Document external data and score-checkpoint requirements using input fingerprints.
- Add the post-hoc FDH amount-partition sensitivity grid (240 rows: 12 fits, two operating points, five partitions, two references), its generating code, the replay of the twelve original FDH score vectors (`extensions/exploratory_audit/history/v26_replay`) and `verify_v26_replay.py`.
- `offline_report.py` converts timestamps to whole seconds explicitly instead of assuming nanosecond storage, which pandas 3 no longer uses.
- The amount-partition grid is an exploratory sensitivity analysis. No model was retrained, and the preregistered analysis and primary results are unchanged.

- Clarify installation, verification and full-reproduction paths in the public documentation.

## 1.0.0 — original release
Original primary research workflow and historical verification preserved; see VERIFICATION.md and the original record (DOI 10.5281/zenodo.24552642).
