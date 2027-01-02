# Performance Optimization: Single-Shot, Vectorised 2D, and Buffer Reuse

For a one-off transform, convenience functions (`hankrs::one_shot::qdht` and `iqdht`) compute the transform without manually managing a `HankelTransform` struct. However, each call recomputes the Bessel zeros and transform matrix from scratch.

Using the same radially-symmetric Gaussian beam-propagation problem as [Complex Beam Propagation](usage_example.md), this example compares three approaches — and also demonstrates zero-allocation buffer reuse for iterative loops:

1. **Single-shot in a loop:** Calls `one_shot::iqdht` at every \\(z\\) step (slowest).
2. **Reusable `HankelTransform` in a loop:** Precomputes the transform matrix once and loops over 1D \\(z\\) slices.
3. **Reusable `HankelTransform`, vectorised in 2D (`Axis(0)`):** Batches all \\(z\\) slices into a single C-contiguous `(nr, nz)` call to `iqdht` and `to_original_r_nd`, unlocking dense GEMM and single-pass complex spline kernels.
4. **Iterative buffer reuse (`qdht_into` / `iqdht_into`):** For sequential iterative algorithms (such as nonlinear split-step BPM or iterative phase retrieval) where each step depends on the previous one, writing directly into pre-allocated buffers avoids per-iteration output allocations.

Here is the source code:

```rust
{{#include ../../examples/speed_usage_example.rs}}
```

### The Results

Running in release mode via `cargo run --release --example speed_usage_example` (pure-Rust parallel Rayon backend, no external BLAS):

<!-- cmdrun cargo run --release --example speed_usage_example -->

Key takeaways:

- **Reuse `HankelTransform`** whenever computing multiple transforms on the same grid to avoid repeatedly computing Bessel zeros and matrices.
- **Batch independent slices into 2D / N-D arrays** wherever possible (preferring C-contiguous `Axis(0)` for complex 2D arrays) for the largest end-to-end speedup.
- **Use `qdht_into` / `iqdht_into`** in tight sequential loops where steps cannot be batched together and you want to eliminate repeated output allocations.
- **Enable `--features blas`** (with a linked BLAS provider such as `blas-src`) if you want hardware-accelerated BLAS kernels on top of the default multi-threaded pure-Rust execution.

To verify the approaches produce identical fields, we plot the resulting beam propagation for the single-shot and vectorised reusable-object runs:

![Single Shot Output](images/speed_usage_single_shot.svg)
![Object Output](images/speed_usage_object.svg)
