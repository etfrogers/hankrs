# Complex Beam Propagation

To demonstrate the full power of `HankelTransform` with complex values, we will give an example of propagating a radially-symmetric beam using the beam propagation method.

In this case, it will be a simple Gaussian beam propagating away from focus and diverging. We'll utilize the `<T: HankelScalar>` generic trait to perform the QDHT directly on a `Complex64` array.

First we will use a loop over the \\(z\\) position, and then we will demonstrate how `HankelTransform::iqdht` and `to_original_r_nd` vectorize the \\(z\\)-axis propagation across a 2D array in a single batched pass.

> **Performance & Layout Tip:** Batching across \\(z\\) in 2D is substantially faster than looping slice-by-slice, because `hankrs` replaces per-slice matrix-vector products with dense matrix multiplication (GEMM) and multi-slice cubic spline interpolation. Both `(nr, nz)` (`Axis(0)`) and `(nz, nr)` (`Axis(1)`) are well-optimised, with C-contiguous `(nr, nz)` along `Axis(0)` fastest for `Complex64` fields because real/imaginary pairs stay contiguous across the batch axis for zero-copy single-pass GEMM and spline kernels.

Here is the source code:

```rust
{{#include ../../examples/usage_example.rs}}
```

**Initial Electric Field Distribution:**

<!-- cmdrun cargo run --release --example usage_example -->
![Initial Field](images/usage_example_initial_field.svg)

![K Vector](images/usage_example_k_vector.svg)

**Radial Field Intensity as a Function of Propagation:**
![Field Intensity](images/usage_example_irz.svg)

Because the intensity drops as the beam expands, it might be difficult to clearly see the beam growing in \\(r\\). To show that better, let's plot the intensity normalised such that the peak intensity at each \\(z\\) coordinate is identical.

**Normalised Radial Field Intensity:**

![Normalised Field Intensity](images/usage_example_irz_norm.svg)

**Vectorised Approach Match:**

We can also verify that propagating it using the vectorised array matches the loop exactly.

![Vectorised Intensity](images/usage_example_irz_vec.svg)
