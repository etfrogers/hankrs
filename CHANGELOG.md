# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [2.1.0] - 2027-01-01

### Added
- Added `HankelTransform::qdht_into` and `HankelTransform::iqdht_into`, which write the forward / inverse transform into a caller-provided `&mut ArrayRef<T, D>` buffer of the same shape as the input. Existing contents of the buffer are overwritten without being read, so it can be reused across calls without zeroing.
- Added `HankelScalar::dot_real_matrix_into` and `HankelScalar::transform_2d_into` trait methods with fused scalar multiplication (`scaling: f64`). Both have default implementations that delegate to `dot_real_matrix` / `transform_2d`, so existing custom `HankelScalar` implementations continue to compile unchanged.

### Performance & Optimization
The existing allocating `qdht` / `iqdht` methods now delegate to the `_into` implementations, so the speedups below apply to both APIs. Figures are from the Criterion suite on Apple Silicon (`--features blas` uses Apple Accelerate); 1D transforms are unchanged relative to `2.0.0`.
- **Parallel Non-BLAS GEMM**: Without the `blas` feature, large matrix products are partitioned across Rayon threads along the larger outer dimension (`matrixmultiply` is single-threaded). 2D `f64` transforms of `100 × 1024` arrays are **4.8× faster** (`4.7 ms → 0.97 ms`).
- **`Complex<f64>` 2D Kernels**: Contiguous `Axis(0)` inputs are reinterpreted (via `bytemuck`, without copying) as a single `(N, 2K)` real GEMM. Contiguous `Axis(1)` inputs without BLAS use two parallel strided real GEMMs directly on the input and output buffers. With BLAS, or for non-contiguous inputs, real and imaginary parts are unpacked into contiguous arrays so stride-1 `dgemm` can be used. The `2048 × 128` complex IQDHT (`beam_batch_2048x128`) is **3.4× faster** without BLAS and **1.2× faster** with BLAS; complex `Axis(1)` transforms of `100 × 1024` arrays are **3.1× faster** without BLAS.
- **N-D Transforms**: C-contiguous arrays with three or more dimensions are reshaped (zero-copy) into 2D views. Transforms along the first or last axis run as a single GEMM, and transforms along a middle axis run one GEMM per outer slice (in parallel without BLAS), instead of per-lane matrix-vector products. Non-contiguous N-D arrays still use parallel per-lane products. Last-axis transforms of `10 × 10 × 256` arrays are **3.1× faster** with BLAS; middle-axis transforms are **2.6× faster** without BLAS (**1.3×** with BLAS).
- **Fused Scaling and Fewer Allocations**: The IQDHT scale factor is fused into the GEMM `alpha` coefficient (and, without BLAS, the GEMV `alpha`) rather than applied in a separate full-array pass; with BLAS the 1D `f64` path scales in place after an unscaled `dgemv`, which is faster on Apple Accelerate. `_into` performs no temporary array allocations for `f64` inputs, or for contiguous `Complex<f64>` 2D / N-D inputs (along `Axis(0)`, and along `Axis(1)` without BLAS); 1D `Complex<f64>` transforms still unpack into temporary real/imaginary buffers. With BLAS, `_into` is faster than the allocating call for 2D `f64` transforms (`qdht2d/256`: `55 µs → 48 µs`); for 1D the two are within a few percent of each other and of `2.0.0`.
- **Cubic Spline Interpolation**: Replaced dynamic `IxDyn` permutation vectors and redundant `.to_owned()` clones in `spline_f64` with in-place `swap_axes`, added zero-copy `bytemuck` `(N, 2K)` single-pass interpolation for contiguous `Complex<f64>` arrays (`Axis(0)` C-order and 2D `Axis(1)` F-order) with a parallel `rayon::join` real/imaginary fallback, and transpose non-`Axis(0)` outputs to C-order only when downstream transforms use `as_slice()`. `Complex<f64>` spline interpolation is **1.4–1.9× faster** across 1D/2D/3D arrays (`spline_1d/complex_1024`: `994 µs → 526 µs`), F-order 3D `f64` interpolation is **1.5× faster**, and end-to-end 2D complex beam-propagation pipelines (`optics_pipeline_2d`) are **1.3–1.9× faster**.
- **Transformer Construction**: Replaced rectangular 2D `Zip` tiling on the symmetric `T` matrix with fine-grained Rayon row work-stealing over the upper triangle (`with_max_len(4)`), removed the unused `jr` and `jv` vectors from `HankelTransform` (reducing its memory footprint), eliminated intermediate vector clones and the `(order + 1) × N` intermediate matrix in `spherical_jn_zeros`, hoisted loop invariants, and replaced per-element divisions in both `T` and `M_qdht` with multiplications by precomputed reciprocals. Polar construction is **1.39× faster** at `N = 256` and **1.18× faster** at `N = 1024`; spherical construction (`order = 1`) is **1.23× faster** at `N = 1024` (`8.1 ms → 6.6 ms`) with ~2–3× lower run-to-run variance.

### Fixed
- `HankelTransform` constructors and `one_shot` functions now return `HankelError::InvalidRadius` (rather than `HankelError::EmptyGrid` or silently producing `NaN`/`Inf` matrices) when a non-empty radial or `k`-space grid contains `NaN`, when `max_radius` is `±inf`, or when an all-zero `k`-space grid produces an infinite maximum radius.

### Changed
- Transform outputs and `qdht_matrix()` may differ from `2.0.0` at the level of floating-point rounding, due to fused scaling and reordered arithmetic.
- Added a dependency on `bytemuck` and enabled the `bytemuck` feature of `num-complex`, for zero-copy `Complex<f64>` reinterpretation without `unsafe` code.

### Deprecated
- `HankelScalar::dot_real_matrix`: Deprecated in favor of `HankelScalar::dot_real_matrix_into` (scheduled for removal in `3.0.0`).
- `HankelScalar::transform_2d`: Deprecated in favor of `HankelScalar::transform_2d_into` (scheduled for removal in `3.0.0`).

### Internal & Maintenance
- Split `src/hankel.rs` into focused internal modules (`types`, `bessel`, `interp`, `compute`, `transform`) with no public API changes.
- Reorganized integration tests into submodules under `tests/transformer/`, moved a test out of the shared `tests/utils` module so it no longer runs redundantly in every test binary, and fixed an off-by-one endpoint slice in the test helper `assert_relative_eq_with_end_points`.
- Switched documentation and example plots from PNG to SVG (`plotters` with `default-features = false`), removing the unmaintained `chrono` and `ttf-parser` transitive dev-dependencies, the `RUSTSEC-2026-0192` ignore in `deny.toml`, and the `libfontconfig1-dev` CI dependency.
- Added `benches/spline_benchmark.rs` (covering 1D/2D/3D C-order and F-order spline interpolation and 2D optical propagation pipelines) alongside new `_into`, `qdht1d_complex`, `qdht2d_complex_axis1`, `qdht3d_middle_axis`, `roundtrip_10x`, and `creation/spherical` benchmarks in `benches/hankel_benchmark.rs`.
- Expanded CI (`ci.yml`) to lint both default (non-BLAS) and `--all-features` targets with `clippy`, build docs with `RUSTDOCFLAGS="-D warnings"`, and run release tests both with and without `blas`; updated API docstrings and `README.md` with `# Panics`, `# Cargo Features`, and `qdht_into` examples.
- Added `.agents` and `profile.json` to the `Cargo.toml` `exclude` list so local tooling files are not published.

## [2.0.0] - 2026-10-26

### Breaking Changes
- **Upgraded to `ndarray 0.17`**: Upgraded `ndarray` to `0.17`, `ndarray-stats` to `0.7.0`, and `ndarray-interp` to `0.6.0`.
- **Function arguments migrated to `&ArrayRef`**: Replaced `ArrayView` and `&ArrayBase` argument types with `&ArrayRef` across all `HankelTransform` methods (`qdht`, `iqdht`, `to_transform_r`, `to_original_r`, etc.), `one_shot` convenience functions, and `HankelScalar` trait methods (`dot_real_matrix`, `spline`, `transform_2d`). Functions no longer require the generic storage parameter `S: Data<Elem = T>`, allowing callers to pass any array or view type directly via deref coercion.
- **Removed deprecated methods**: Removed `HankelScalar::div_real_array` and `HankelScalar::mul_real_array_assign` (previously deprecated in 1.2.0 in favor of pre-scaled transform matrices).

### Documentation
- Added compatibility documentation explaining `hankrs` version selection (`1.x` for `ndarray 0.16`, `2.x` for `ndarray 0.17`) in `README.md` and crate-level documentation.

## [1.2.2] - 2026-10-13

### Documentation
- Added `# Errors` documentation sections across all functions returning `Result` in `HankelTransform` constructors, interpolation methods, and `one_shot` convenience functions (`clippy::missing_errors_doc`).

### Quality & Lints
- Enabled `#![warn(clippy::all, clippy::pedantic)]` lint suite.
- Added `#[must_use]` attributes to transform methods, getters, and `TransformType::as_str`.
- Simplified lifetime annotations on `HankelTransform` view getters using lifetime elision.
- Hoisted type casts in `spherical_jn_zeros` to avoid repeated conversions inside root-finding loops.
- Made `HankelTransform::transform_by_lines` an associated function, removing the unused `&self` parameter.

## [1.2.1] - 2026-09-24

### Security & Dependencies
- Updated `amos-bessel-rs` to `1.0.1`, removing the unmaintained `paste` transitive dependency.
- Resolved security and soundness advisories in lockfile (`rustls` TLS 1.3 handshake fix `RUSTSEC-2026-0285`, `rand` soundness fix `RUSTSEC-2026-0097`).
- Added `deny.toml` and GitHub Actions `Security & License Audit` workflow (`security.yml`) running automated `cargo-deny` and `cargo-audit` scans on push, PR, and weekly schedule.

### Benchmark Maintenance
- Cleaned up `benches/hankel_benchmark.rs`: renamed 1D QDHT group to `qdht1d`, removed obsolete manual 3-step scaling baseline (`direct_1d`), and removed temporary scratch baseline in batch beam propagation suite.

## [1.2.0] - 2026-09-23

### Added
- Added pre-scaled QDHT matrix $M_{\text{qdht}}[i, j] = T_{ij} \frac{J_V[i]}{J_R[j]}$ computed at initialization, enabling direct dense matrix multiplication without per-transform vector scaling sweeps.
- Added `HankelTransform::qdht_matrix(&self) -> ArrayView2<'_, f64>` accessor returning a view of the pre-scaled forward QDHT matrix.
- Added `HankelTransform::iqdht_matrix(&self) -> Array2<f64>` accessor returning the pre-scaled inverse IQDHT matrix.
- Added `HankelTransform::iqdht_scale(&self) -> f64` accessor returning the scalar factor $(v_{\max} / r_{\max})^2$ relating IQDHT to QDHT.
- Added `std::ops::MulAssign<f64>` supertrait bound to `HankelScalar`.

### Performance & Optimization
- **Dense 2D GEMM Fast Path**: Added dedicated matrix-matrix multiplication fast path for 2D arrays along axis 0 and axis 1, eliminating the memory-bandwidth bottleneck of iterating 1D lanes and achieving an **11.5× speedup** over `1.1.0` (and **2.2× faster than NumPy** with BLAS).
- **1D GEMV Fast Path**: Direct sequential matrix-vector multiplication fast path for 1D arrays without Rayon thread dispatch overhead.
- **Complex GEMM Decomposition**: For complex arrays (`Complex<f64>`), real and imaginary parts are separated and multiplied concurrently via `rayon::join`. Because the transform matrix is purely real, this requires only two real GEMMs rather than four, halving total floating-point arithmetic compared to generic complex matrix multiplication.
- **Memory Optimization**: Used scalar conversion factor `iqdht_scale` for IQDHT instead of storing a redundant third matrix, saving 33.5 MB of RAM at $N=2048$.
- Added `beam_batch_2048x128` benchmark in `benches/hankel_benchmark.rs` to track 2D optical propagation batch performance.

### Deprecated
- `HankelScalar::div_real_array`: Deprecated in favor of the pre-scaled transform matrix.
- `HankelScalar::mul_real_array_assign`: Deprecated in favor of the pre-scaled transform matrix.

## [1.1.0] - 2026-08-31

### Added
- Added public `TransformType` enum (`Polar`, `Spherical`) representing the coordinate symmetry of the transform.
- Added `HankelTransform::transform_type(&self) -> TransformType` getter method for runtime transform type introspection.
- `TransformType` derives `Debug`, `Clone`, `Copy`, `PartialEq`, `Eq`, and `Hash`.
- `HankelTransform`'s `Debug` format now includes the `transform_type` field.

## [1.0.0] - 2026-08-30

### Added
- First stable `v1.0.0` release.
- Added `qdht_spherical` and `iqdht_spherical` convenience functions in `one_shot` module.
- New `HankelError` enum (`EmptyGrid`, `InvalidRadius`, `Interpolation`, `InvalidOrder`) replacing `InterpError`.
- `HankelTransform` now derives `Clone` and `PartialEq`.
- `HankelError` now derives `PartialEq` and `Eq`.
- Dimension mismatch assertions and `# Panics` doc sections for `qdht` and `iqdht`.
- Packaging verification steps in CI (`cargo package --verbose` with and without `blas`).
- Dedicated error and panic unit tests in `tests/test_errors.rs`.

### Performance & Optimization
- Optimized performance using parallelization and switching to faster Bessel calculation and root computation.
- Made BLAS hardware acceleration an **optional feature** (`[features] blas = ["ndarray/blas"]`), allowing pure-Rust builds without external C/Fortran system dependencies while retaining optional BLAS speedups.
- Added multi-dimensional Criterion benchmarks (`2D` and `3D` transforms) in `benches/hankel_benchmark.rs`.
- Added commit benchmarking script (`bench_commits.sh`) for performance tracking.
- Cached $k$-space transformers (`TRANSFORMERS_K` `LazyLock`) in the test suite to eliminate redundant Bessel root and matrix computations.

### Changed
- **Breaking**: `HankelTransform` constructors (`new`, `new_from_r_grid`, `new_from_k_grid`, `new_spherical`, `new_spherical_from_r_grid`,
`new_spherical_from_k_grid`) now return `Result<HankelTransform, HankelError>` instead of panicking on invalid or empty grids.
- **Breaking**: `one_shot::qdht` and `one_shot::iqdht` now return `Result<(Array1<f64>, Array<T, D>), HankelError>`.
- Replaced monolithic `num` dependency with `num-traits` and removed unused runtime dependencies (`conv`, `csv`, `rand`, `rstest_reuse`).
- Corrected method docstrings for `max_kr`, `max_frequency`, `to_transform_k`, and `to_original_k`.

## [0.2.1] - 2026-07-21

### Fixed
- Fixed an approximation error in the spherical transform.

## [0.2.0] - 2026-07-20

### Added
- Support for Spherical Hankel transforms (`new_spherical`, etc.).
- Documentation and examples for spherical transforms.
- Criterion benchmarks for transform matrix creation and QDHT operations.

### Changed
- Shifted API from `&Array` to `ArrayView` to offer more flexible and ergonomic array handling.
- Overhauled error handling to use structured `Error` types rather than strings (using `thiserror`).
- Removed static dimension constraints to improve compatibility with Python bindings.
- Migrated to a faster version of `bessel-zeros` and integrated `real-bessel` where applicable to boost speed.

### Performance
- Integrated `blas-src` to drastically speed up matrix multiplications.
- Parallelized transform operations (QDHT and IQDHT) using `rayon`.
- Parallelized the generation of the transform matrix.
- Optimized transform matrix creation by exploiting its symmetry.

### Fixed
- Resolved various `clippy` warnings across the codebase and tests.
- CI pipeline now includes `cargo test --release` to verify optimized builds.

## [0.1.0] - 2024-03-XX
- Initial release featuring core Quasi-Discrete Hankel Transforms (QDHT).
