# TLE 卫星碰撞预警粗筛与 Orekit 精算系统实施计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans (or superpowers:subagent-driven-development) to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build an educational All-vs-All (and optional One-vs-All) TLE conjunction screening system using `sgp4` + NumPy multi-stage coarse filters (Stage 0–4) and Orekit (`orekit-jpype`) fine TCA/probability refinement (Stage 5), validate on ~1,000 real CelesTrak satellites, benchmark scaling to estimate 30,000-object coarse-screening runtime, and document everything with detailed Chinese comments and a Mermaid-flowchart `README.md`.

**Architecture:** Dual-engine funnel pipeline. `sgp4` (`SatrecArray`) + NumPy run Stage 0 validity/120h-age filtering, Stage 1 Apogee-Perigee sweep-line, Stage 2 Hoots line-of-nodes geometric filter, Stage 3 dynamic-cell 3D spatial hash grid, and Stage 4 Smart Sieve conservative lower-bound pruning & window merging. Only surviving candidate windows enter `orekit-jpype` (OpenJDK 21) for EME2000 `TLEPropagator` + Brent TCA refinement, empirical RTN covariance projection onto the B-plane, and Foster 2D $P_c$ / Alfriend 1999 $P_{c,\max}$ calculation.

**Tech Stack:** Python 3.12, `uv`, OpenJDK 21, `orekit-jpype`, `orekitdata` (or verified `orekit-jpype` data loader), `sgp4`, `numpy`, `scipy`, `requests`, `pytest`.

**Spec:** `/home/antigravity/docs/superpowers/specs/2026-12-29-tle-conjunction-screening-design.md`

## Global Constraints
- Core mode: All-vs-All catalog self-screening, with optional `--primary` One-vs-All subset mode.
- Full orbital-regime safety (LEO / MEO / GEO / HEO): Stage 0 drops malformed/checksum-invalid, `e >= 0.99`, perigee altitude `< 120 km`, `|epoch - reference_time| > max_tle_age_hours` (default `120.0`), and SGP4 init failures — all counted and logged in output & report.
- Stage 2 Hoots filter bypasses (passes through) near-coplanar pairs (`I_rel <= 0.5°`) and high-eccentricity/deep-space pairs (`e >= 0.7`), and includes $J_2$ drift margins.
- Stage 3 grid cell size derives dynamically from active population max speed: `v_rel_max = 2 * max(|v|)`.
- Stage 4/5 flag `LONG_TERM` (`window > 20 min`) / `NON_SHORT_TERM` (`v_rel < 0.1 km/s`), skipping B-plane `Pc` / `Pc_max` (`None`) and separating them from the short-term Top-event console table.
- Default parameters: `duration_hours = 24.0`, `miss_distance_km = 10.0`, `combined_radius_m = 20.0`, `max_tle_age_hours = 120.0`, coarse `step_seconds` tuned (`10–20s`) via benchmark.
- TLE has no covariance: empirical RTN sigma model must be explicit, configurable, and clearly caveated in logs, reports, and `README.md`.
- Detailed Chinese comments throughout code; `README.md` includes Mermaid flowchart, math derivations, validation results, 30,000-object runtime estimate from real CelesTrak `GROUP=active` scaling subsets, and future extensions (`cKDTree`, Hermite/Chebyshev, chunked streaming/shell bucketing/multiprocessing).

## Review Focus
1. TLE with `|epoch - reference_time| > 120 h` (both too old and far in the future): must be rejected by Stage 0 and counted separately under `stale_epoch`.
2. Near-coplanar or high-eccentricity pairs (`I_rel <= 0.5°`, `e >= 0.7`): Hoots filter must NOT drop them even if nodal formula degenerates or divides by small $\sin I_{rel}$.
3. Boundary-straddling conjunction between adjacent 3D grid cells and mid-step head-on crossing (including HEO >18 km/s): dynamic cell size + 26-neighbor lookup + Smart Sieve acceleration bound must retain the true pair.
4. Docked/formation/co-located GEO pairs (`v_rel < 0.1 km/s` or `window > 20 min`): must be tagged `NON_SHORT_TERM` with `pc=None, pc_max=None` without dividing by zero in B-plane normal calculation.
5. `One-vs-All` (`--primary`) subset must produce identical refined events for pairs involving that primary satellite as `All-vs-All`.

---

### Task 1: Project Environment, `pyproject.toml`, and `config.py`
**Files:**
- Create: `conjunction_screening/pyproject.toml`
- Create: `conjunction_screening/.gitignore`
- Create: `conjunction_screening/src/conjunction/__init__.py`
- Create: `conjunction_screening/src/conjunction/config.py`
- Test: `conjunction_screening/tests/test_config.py`

**Interfaces:**
- Produces: `ScreeningConfig`, `CovarianceModelConfig`, constants (`EARTH_RADIUS_KM = 6378.137`, `MU_KM3_S2 = 398600.4418`, `J2 = 1.08262668e-3`).
- Verify `orekit-jpype`, `orekit-data` provisioning, and exact `org.orekit.ssa.collision.shorttermencounter.probability.twod` classes (`Foster1992`, `Alfriend1999Max`, etc.) after installing deps into a `uv` virtualenv.

- [ ] Step 1: Set up `pyproject.toml` and `uv` venv, install `orekit-jpype`, `sgp4`, `numpy`, `scipy`, `requests`, `pytest` (and `orekitdata` if available).
- [ ] Step 2: Inspect installed `orekit-jpype` version, `orekit-data` init helper, and `twod` probability classes.
- [ ] Step 3: Write `config.py` with full Chinese docstrings/comments and unit test `test_config.py`.
- [ ] Step 4: Run `pytest tests/test_config.py -v`.

### Task 2: Stage 0 — `tle_loader.py` (CelesTrak Download, Stratified Sampling, Validity & 120h Age Filter)
**Files:**
- Create: `conjunction_screening/src/conjunction/tle_loader.py`
- Test: `conjunction_screening/tests/test_tle_loader.py`

**Interfaces:**
- Produces: `SatelliteRecord`, `Stage0Stats`, `download_celestrak_tle(cache_path, group="active", force=False) -> Path`, `parse_and_filter_tles(tle_text, reference_time_utc, config) -> tuple[list[SatelliteRecord], Stage0Stats]`, `stratified_sample(records, target_count=1000, seed=42) -> list[SatelliteRecord]`.
- `Stage0Stats` tracks: `total_raw`, `kept`, `malformed_or_checksum`, `high_eccentricity`, `low_perigee`, `stale_epoch` (`|epoch - ref| > max_tle_age_hours`), `sgp4_init_error`, `duplicate_norad`, plus `stale_examples` list (up to 10 sample NORAD IDs/ages for logging & reporting).

- [ ] Step 1: Write failing tests covering valid 3-line & 2-line TLEs, checksum failure, `e >= 0.99`, perigee `< 120 km`, `epoch` older than 120h, `epoch` >120h in future, duplicate NORAD IDs, and stratified sampling.
- [ ] Step 2: Implement `tle_loader.py` with detailed Chinese comments.
- [ ] Step 3: Run `pytest tests/test_tle_loader.py -v`.

### Task 3: Stage 1–4 Coarse-Screening Filters (with Zero-Miss Tests)
**Files:**
- Create: `conjunction_screening/src/conjunction/filters/__init__.py`
- Create: `conjunction_screening/src/conjunction/filters/apogee_perigee.py`
- Create: `conjunction_screening/src/conjunction/filters/hoots_geometry.py`
- Create: `conjunction_screening/src/conjunction/filters/spatial_grid.py`
- Create: `conjunction_screening/src/conjunction/filters/smart_sieve.py`
- Test: `conjunction_screening/tests/test_filters.py`

**Interfaces:**
- `apogee_perigee_filter(records, config, primary_indices=None) -> tuple[np.ndarray, np.ndarray]` (sorted sweep-line returning `idx_i, idx_j` arrays with `i < j`).
- `hoots_line_of_nodes_filter(records, idx_i, idx_j, config) -> tuple[np.ndarray, np.ndarray, HootsStats]` (analytic line-of-nodes radial gap with `J2` precession/apsidal drift margin, bypassing near-coplanar `I_rel <= 0.5°` and `e >= 0.7` pairs).
- `propagate_and_spatial_grid_filter(records, pair_i, pair_j, reference_time_utc, config) -> tuple[list[GridHitWindow] | np.ndarray, GridStats]` (vectorized `sgp4.api.SatrecArray`, dynamic cell size from active `v_rel_max = 2 * max(|v|)`, 26-neighbor spatial hash, filtered immediately by allowed active pair set via packed `uint64` key).
- `smart_sieve_and_merge(records, step_hits, t_offsets_s, r_all, v_all, config) -> tuple[list[CandidateWindow], SieveStats]` (per-step linear closest approach minus two-body differential acceleration bound `0.5 * (mu/r1^2 + mu/r2^2) * (dt/2)^2`; merges adjacent hits into `[t_start - step, t_end + step]`; flags `long_term=True` if window duration `> max_short_term_window_s`).

- [ ] Step 1: Write comprehensive failing tests in `tests/test_filters.py` covering sweep-line accuracy, Hoots crossing & near-coplanar/HEO bypass, 3D grid boundary-straddling & HEO speed safety, Smart Sieve acceleration bound & window merging, `LONG_TERM` flagging, and zero-miss verification against brute-force dense sampling on a synthetic 40-satellite constellation.
- [ ] Step 2: Implement all four filter modules with detailed Chinese comments explaining math and edge cases.
- [ ] Step 3: Run `pytest tests/test_filters.py -v`.

### Task 4: Stage 5 — `probability.py` and `orekit_engine.py`
**Files:**
- Create: `conjunction_screening/src/conjunction/probability.py`
- Create: `conjunction_screening/src/conjunction/orekit_engine.py`
- Test: `conjunction_screening/tests/test_probability.py`
- Test: `conjunction_screening/tests/test_orekit_refinement.py`

**Interfaces:**
- `probability.py`:
  - `empirical_rtn_covariance_m2(age_hours, cov_cfg) -> np.ndarray` (3x3 diagonal in m²)
  - `rtn_to_eme2000_matrix(r_km, v_km_s) -> np.ndarray` (3x3 orthonormal rotation)
  - `project_to_b_plane(r_rel_m, v_rel_m_s, cov_rel_m2) -> tuple[np.ndarray, np.ndarray]` (2D miss vector `b_m`, 2x2 `cov_b_m2`)
  - `foster_2d_pc_analytic(b_m, cov_b_m2, radius_m) -> float` (2D Gaussian polar/Gauss-Legendre numerical integral reference)
  - `alfriend_1999_max_pc(b_m, cov_b_m2, radius_m) -> float` (exact closed-form Mahalanobis-distance `Pc_max` formula)
- `orekit_engine.py`:
  - `init_orekit(data_path=None) -> None` (idempotent JVM + `orekit-data` setup)
  - `refine_candidates(records, candidates, reference_time_utc, config) -> tuple[list[ConjunctionEvent], RefinementStats]`
    - EME2000 `TLEPropagator.getPVCoordinates`, dense coarse scan inside window + `scipy.optimize.minimize_scalar(..., method='bounded', options={'xatol': 1e-4})`.
    - Computes `encounter_type` (`SHORT_TERM` vs `NON_SHORT_TERM` when `long_term` or `v_rel_km_s < min_short_term_vrel_km_s`).
    - Calls Orekit `twod` `Foster1992` & `Alfriend1999Max` (verified API) and falls back cleanly / cross-checks with `probability.py`.

- [ ] Step 1: Write failing tests for B-plane orthogonality, `foster_2d_pc_analytic` vs Orekit `Foster1992`, `alfriend_1999_max_pc` vs Orekit `Alfriend1999Max`, `0 <= Pc <= Pc_max <= 1`, synthetic polar-orbit crossing TCA/miss-distance accuracy, and `NON_SHORT_TERM` low-`v_rel` guard.
- [ ] Step 2: Implement `probability.py` and `orekit_engine.py` with rich Chinese comments.
- [ ] Step 3: Run `pytest tests/test_probability.py tests/test_orekit_refinement.py -v`.

### Task 5: Pipeline Orchestration, CLI, Real-Data Validation & Scaling Benchmark
**Files:**
- Create: `conjunction_screening/src/conjunction/pipeline.py`
- Create: `conjunction_screening/src/conjunction/cli.py`
- Create: `conjunction_screening/scripts/benchmark_scaling.py`
- Test: `conjunction_screening/tests/test_pipeline.py`

**Interfaces:**
- `run_screening(records, reference_time_utc, config, primary_norad_ids=None) -> ScreeningReport`
- `cli.py` (`python -m conjunction.cli`): supports `--tle-file`, `--download`, `--sample-size` (default 1000), `--duration-hours`, `--step-seconds`, `--threshold-km`, `--radius-m`, `--max-age-hours` (default 120), `--primary`, `--reference-time`, `--output-dir`, `--disable-hoots`, `--disable-smart-sieve`.
- `benchmark_scaling.py`: downloads full `GROUP=active` (cached), benchmarks real subsets (`N = 500, 1000, 2000, 4000, 8000`) plus step-size comparison (`10s, 20s, 30s, 60s`) on `N = 1000`, measures per-stage runtime, filter ratios, and peak RSS, fits empirical scaling laws, and prints/saves JSON extrapolation to `N = 30,000` (plus separate note/run for dense shell stress scenario).

- [ ] Step 1: Write `test_pipeline.py` verifying end-to-end screening, Stage 0 stats propagation, `One-vs-All` == `All-vs-All` subset match, and JSON/CSV report serialization.
- [ ] Step 2: Implement `pipeline.py`, `cli.py`, and `scripts/benchmark_scaling.py`.
- [ ] Step 3: Run full `pytest -v`.
- [ ] Step 4: Execute real CelesTrak download & ~1,000-satellite end-to-end validation run; save report under `outputs/`.
- [ ] Step 5: Execute `scripts/benchmark_scaling.py`; verify step-size comparison & 30,000-object extrapolation numbers.

### Task 6: Comprehensive `README.md` with Mermaid Flowchart & Real Results
**Files:**
- Create: `conjunction_screening/README.md`

- [ ] Step 1: Write `README.md` covering:
  - Quick start & environment setup
  - **Mermaid engineering workflow flowchart** (Stage 0 → Stage 5 including 120h age filter, Hoots bypass, grid/Smart Sieve, `NON_SHORT_TERM` branch)
  - Detailed walkthrough of each stage, math formulas, safety margins, and coordinate systems (`TEME`, `EME2000`, `RTN`, `B-plane`)
  - TLE limitations & empirical RTN covariance caveats
  - Real ~1,000-satellite CelesTrak validation results (exact numbers from Task 5)
  - Step-size trade-off & **30,000-object coarse-screening runtime & memory estimate** (exact benchmark data + complexity extrapolation + speedup vs brute force)
  - **后续扩展建议** (Hermite/Chebyshev interpolation, `cKDTree` zero-miss cross-validator, time-chunked streaming / shell bucketing / multiprocessing)
