//! A library for performing quasi-discrete Hankel transforms.
//!
//! This crate provides tools for efficiently computing polar and spherical Hankel transforms
//! of various orders using a quasi-discrete approximation. It operates seamlessly
//! on N-dimensional `ndarray` arrays, natively supports both real (`f64`) and complex
//! (`num_complex::Complex64`) numbers via the [`HankelScalar`] trait, and offers both
//! allocating ([`HankelTransform::qdht`], [`HankelTransform::iqdht`]) and buffer-reusing
//! ([`HankelTransform::qdht_into`], [`HankelTransform::iqdht_into`]) APIs.
//!
//! # Cargo Features
//!
//! * **`blas`** *(optional)* — Enables hardware-accelerated BLAS matrix kernels via
//!   `ndarray/blas` (the downstream binary crate must link a BLAS provider such as
//!   `blas-src`). Without this feature, `hankrs` builds in pure Rust with parallel Rayon
//!   matrix multiplication.
//!
//! # Compatibility
//!
//! * **`hankrs 2.x`** targets `ndarray 0.17`.
//! * For projects using `ndarray 0.16`, use **`hankrs 1.x`**.
//!
//! # Examples and Guides
//! Comprehensive examples and theoretical demonstrations can be found in the
//! [online `hankrs` book](https://etfrogers.github.io/hankrs/).
//!
//! ## Quick Start
//! ```rust
//! # #[cfg(feature = "blas")]
//! # extern crate blas_src;
//! use hankrs::HankelTransform;
//! use ndarray::{Array1, Axis};
//!
//! // 1. Create a transformer for order 0 up to radius 10.0 with 256 points
//! let transformer = HankelTransform::new(0, 10.0, 256).unwrap();
//!
//! // 2. Define a function on the generated radial grid `transformer.radius()`
//! let r = transformer.radius();
//! let f = r.mapv(|rad| (-rad * rad).exp()); // Gaussian function
//!
//! // 3. Compute the quasi-discrete Hankel transform (QDHT)
//! let ht = transformer.qdht(&f, Axis(0));
//!
//! // The transformed values are evaluated at `transformer.kr()` (or `transformer.frequency()`)
//! ```

#![warn(clippy::all, clippy::pedantic)]
#![warn(missing_docs)]

mod bessel;
mod compute;
mod interp;
mod transform;
mod types;

/// Convenience functions for performing one-off Hankel transforms.
pub mod one_shot;

pub use compute::HankelScalar;
pub use transform::HankelTransform;
pub use types::{HankelError, TransformType};
