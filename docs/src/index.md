# hankrs

`hankrs` is a Rust implementation of the quasi-discrete Hankel transform (QDHT). It was designed for use primarily in cases where a discrete Hankel transform is required, similar to the FFT for a Fourier transform.

## Key Capabilities

- **Polar & Spherical Symmetry:** Supports standard polar QDHT (`J_n`) and spherical Hankel transforms (`j_n`) of arbitrary non-negative integer order.
- **1D & N-Dimensional Real/Complex Arrays:** Operates directly on `ndarray` arrays of `f64` or `num_complex::Complex64`, with batched GEMM fast paths for 2D and C-contiguous N-D arrays.
- **Flexible APIs:** Provides simple `one_shot` functions, a reusable `HankelTransform` struct, and buffer-reusing `qdht_into` / `iqdht_into` methods for zero-allocation iterative loops.
- **Pure-Rust Parallelism + Optional BLAS:** Builds in pure Rust with multi-threaded Rayon matrix multiplication by default (no C/Fortran dependencies), with an optional `blas` feature for hardware-accelerated BLAS kernels.

## Example Gallery

This documentation hosts a gallery of usage examples demonstrating the capabilities, speed, and accuracy of `hankrs`.

Use the sidebar to navigate through the gallery and see `hankrs` in action. All plots and outputs shown in the examples are generated directly by the underlying Rust code.
