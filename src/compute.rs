use ndarray::{
    Array, Array1, Array2, ArrayRef, ArrayRef1, ArrayRef2, ArrayView2, ArrayView3, ArrayViewMut2,
    ArrayViewMut3, Axis, Dim, DimAdd, Dimension, Ix1, Ix2, RemoveAxis, Zip,
    linalg::{general_mat_mul, general_mat_vec_mul},
};
use num_complex::Complex;
use num_traits::Zero;
use rayon::prelude::*;

use crate::interp::spline_f64;

/// A trait for scalar types that can be processed by the Hankel transform.
///
/// Under the hood, the QDHT algorithm computes Hankel transforms using purely real matrices
/// (specifically the Bessel roots and zero values). However, input functions often
/// represent optical fields or physical quantities that are complex-valued (`Complex<f64>`).
///
/// `HankelScalar` bridges this gap by abstracting over basic array arithmetic,
/// matrix multiplications, and interpolation, allowing the exact same underlying mathematical
/// logic to seamlessly process both `f64` (real) and `Complex<f64>` (complex) input arrays.
///
/// # Implementations
/// This trait is already implemented for `f64` and `num_complex::Complex<f64>`. You generally
/// will not need to implement this yourself unless you are passing custom scalar types into the transform.
pub trait HankelScalar: Clone + Zero + Send + Sync + std::ops::MulAssign<f64> {
    /// Multiplies a purely real transform matrix with a vector of this scalar type.
    ///
    /// Prefer [`HankelScalar::dot_real_matrix_into`] to write into a pre-allocated buffer
    /// with fused scaling.
    #[deprecated(
        since = "2.1.0",
        note = "Use `dot_real_matrix_into` instead; this method will be removed in 3.0.0"
    )]
    fn dot_real_matrix(matrix: &ArrayRef2<f64>, vector: &ArrayRef1<Self>) -> Array1<Self>;

    /// Multiplies a purely real transform matrix with a vector of this scalar type,
    /// scaling the result by `scaling` and writing directly into `out`:
    /// `out <- scaling * matrix.dot(vector)`.
    ///
    /// Existing contents of `out` are overwritten without being read.
    /// The default implementation delegates to [`HankelScalar::dot_real_matrix`] for
    /// backwards compatibility; built-in implementations (`f64` and `Complex<f64>`)
    /// override this to avoid allocations.
    fn dot_real_matrix_into(
        matrix: &ArrayRef2<f64>,
        vector: &ArrayRef1<Self>,
        scaling: f64,
        out: &mut ArrayRef1<Self>,
    ) {
        #[allow(deprecated)]
        let res = Self::dot_real_matrix(matrix, vector);
        Zip::from(out).and(&res).for_each(|o, r| {
            *o = r.clone();
            *o *= scaling;
        });
    }

    /// Interpolates the array along the specified axis using a cubic spline.
    ///
    /// # Panics
    /// Panics if `axis` is out of bounds for `y0`, if `y0.len_of(axis)` does not match `x0.len()`,
    /// or if `x0` is not strictly increasing or has too few points for cubic spline interpolation.
    fn spline<D>(
        x0: &ArrayRef1<f64>,
        y0: &ArrayRef<Self, D>,
        x: &ArrayRef1<f64>,
        axis: Axis,
    ) -> Array<Self, D>
    where
        D: Dimension + RemoveAxis,
        Dim<[usize; 1]>: DimAdd<<D as Dimension>::Smaller>;

    /// Performs a 2D transform along the specified axis (0 or 1) using dense matrix multiplication.
    ///
    /// Prefer [`HankelScalar::transform_2d_into`] to write into a pre-allocated buffer
    /// with fused scaling.
    ///
    /// # Panics
    /// Panics if `axis` is out of bounds for a 2D array (i.e. neither `Axis(0)` nor `Axis(1)`).
    #[deprecated(
        since = "2.1.0",
        note = "Use `transform_2d_into` instead; this method will be removed in 3.0.0"
    )]
    fn transform_2d(matrix: &ArrayRef2<f64>, input: &ArrayRef2<Self>, axis: Axis) -> Array2<Self>;

    /// Performs a 2D transform along the specified axis (0 or 1) using dense matrix multiplication,
    /// scaling the result by `scaling` and writing directly into `out`.
    ///
    /// Existing contents of `out` are overwritten without being read.
    /// The default implementation delegates to [`HankelScalar::transform_2d`] for
    /// backwards compatibility; built-in implementations (`f64` and `Complex<f64>`)
    /// override this to avoid allocations where memory layout allows.
    ///
    /// # Panics
    /// Panics if `axis` is out of bounds for a 2D array (i.e. neither `Axis(0)` nor `Axis(1)`).
    fn transform_2d_into(
        matrix: &ArrayRef2<f64>,
        input: &ArrayRef2<Self>,
        axis: Axis,
        scaling: f64,
        out: &mut ArrayRef2<Self>,
    ) {
        #[allow(deprecated)]
        let res = Self::transform_2d(matrix, input, axis);
        Zip::from(out).and(&res).for_each(|o, r| {
            *o = r.clone();
            *o *= scaling;
        });
    }
}

#[inline]
fn mat_mul_overwrite(
    alpha: f64,
    lhs: &ArrayRef2<f64>,
    rhs: &ArrayRef2<f64>,
    out: &mut ArrayRef2<f64>,
) {
    #[cfg(feature = "blas")]
    {
        general_mat_mul(alpha, lhs, rhs, 0.0, out);
    }

    #[cfg(not(feature = "blas"))]
    {
        // `matrixmultiply` is single-threaded; chunk across Rayon threads once the GEMM is
        // large enough to amortize scheduling overhead. Split whichever outer dimension
        // (`m` vs `n`) is larger so the bigger operand (`lhs` vs `rhs`) is partitioned across
        // threads rather than redundantly packed on every thread.
        const PAR_GEMM_MIN_OPS: usize = 500_000;
        const MIN_CHUNK: usize = 16;
        let (m, k) = lhs.dim();
        let (_, n) = rhs.dim();
        let n_threads = rayon::current_num_threads().max(1);

        if n_threads > 1 && m.saturating_mul(k).saturating_mul(n) >= PAR_GEMM_MIN_OPS {
            if m >= n && m > MIN_CHUNK {
                let chunk = m.div_ceil(n_threads).max(MIN_CHUNK);
                lhs.axis_chunks_iter(Axis(0), chunk)
                    .into_par_iter()
                    .zip(out.axis_chunks_iter_mut(Axis(0), chunk))
                    .for_each(|(lhs_chunk, mut out_chunk)| {
                        general_mat_mul(alpha, &lhs_chunk, rhs, 0.0, &mut out_chunk);
                    });
                return;
            } else if n > MIN_CHUNK {
                let chunk = n.div_ceil(n_threads).max(MIN_CHUNK);
                rhs.axis_chunks_iter(Axis(1), chunk)
                    .into_par_iter()
                    .zip(out.axis_chunks_iter_mut(Axis(1), chunk))
                    .for_each(|(rhs_chunk, mut out_chunk)| {
                        general_mat_mul(alpha, lhs, &rhs_chunk, 0.0, &mut out_chunk);
                    });
                return;
            }
        }

        general_mat_mul(alpha, lhs, rhs, 0.0, out);
    }
}

/// Implementation of [`HankelScalar`] for real, 64-bit floating point numbers (`f64`).
/// This allows [`crate::HankelTransform`] methods to be called directly on purely real arrays.
impl HankelScalar for f64 {
    fn dot_real_matrix(matrix: &ArrayRef2<f64>, vector: &ArrayRef1<f64>) -> Array1<f64> {
        matrix.dot(vector)
    }

    fn dot_real_matrix_into(
        matrix: &ArrayRef2<f64>,
        vector: &ArrayRef1<Self>,
        scaling: f64,
        out: &mut ArrayRef1<Self>,
    ) {
        // Accelerate's dgemv is ~50% slower for alpha != 1 (measured at N = 256), so with BLAS
        // run the GEMV unscaled and apply the scale factor as a cheap in-place pass instead.
        #[cfg(feature = "blas")]
        {
            general_mat_vec_mul(1.0, matrix, vector, 0.0, out);
            // Exact comparison is intentional: this only skips a no-op pass when scaling is 1.
            #[allow(clippy::float_cmp)]
            if scaling != 1.0 {
                out.mapv_inplace(|x| x * scaling);
            }
        }
        #[cfg(not(feature = "blas"))]
        general_mat_vec_mul(scaling, matrix, vector, 0.0, out);
    }

    fn spline<D>(
        x0: &ArrayRef1<f64>,
        y0: &ArrayRef<f64, D>,
        x: &ArrayRef1<f64>,
        axis: Axis,
    ) -> Array<f64, D>
    where
        D: Dimension + RemoveAxis,
        Dim<[usize; 1]>: DimAdd<<D as Dimension>::Smaller>,
    {
        let mut y = spline_f64(x0, y0, x, axis);
        // `spline_f64` returns C-order for `Axis(0)` and swapped strides for `axis != Axis(0)`.
        // 2D `f64` GEMM (`dgemm` and `matrixmultiply`) handles F-order strides natively at full
        // speed, so only transpose back to C-order for 3D+ arrays where N-D -> 2D compaction
        // requires `as_slice()`.
        let force_c_order = axis != Axis(0) && y.ndim() > 2;
        if force_c_order {
            y = y.as_standard_layout().into_owned();
        }
        y
    }

    fn transform_2d(matrix: &ArrayRef2<f64>, input: &ArrayRef2<f64>, axis: Axis) -> Array2<f64> {
        match axis {
            Axis(0) => matrix.dot(input),
            Axis(1) => input.dot(&matrix.t()),
            _ => panic!("Axis {axis:?} is out of bounds for 2D transform"),
        }
    }

    fn transform_2d_into(
        matrix: &ArrayRef2<f64>,
        input: &ArrayRef2<Self>,
        axis: Axis,
        scaling: f64,
        out: &mut ArrayRef2<Self>,
    ) {
        match axis {
            Axis(0) => mat_mul_overwrite(scaling, matrix, input, out),
            Axis(1) => mat_mul_overwrite(scaling, input, &matrix.t(), out),
            _ => panic!("Axis {axis:?} is out of bounds for 2D transform"),
        }
    }
}

/// Implementation of [`HankelScalar`] for complex, 64-bit floating point numbers (`Complex<f64>`).
/// This allows [`crate::HankelTransform`] methods to be called directly on complex arrays. Real and
/// imaginary parts are processed through the underlying transform operations seamlessly.
impl HankelScalar for Complex<f64> {
    fn dot_real_matrix(matrix: &ArrayRef2<f64>, vector: &ArrayRef1<Self>) -> Array1<Self> {
        let mut out = Array1::zeros(vector.dim());
        Self::dot_real_matrix_into(matrix, vector, 1.0, &mut out);
        out
    }

    fn dot_real_matrix_into(
        matrix: &ArrayRef2<f64>,
        vector: &ArrayRef1<Self>,
        scaling: f64,
        out: &mut ArrayRef1<Self>,
    ) {
        // Unpack into L1-resident contiguous f64 vectors so both BLAS (cblas_dgemv) and
        // non-BLAS paths use stride-1 SIMD kernels rather than stride-2 or skinny (N, 2) GEMM.
        let re_out = matrix.dot(&vector.mapv(|c| c.re));
        let im_out = matrix.dot(&vector.mapv(|c| c.im));
        Zip::from(&re_out)
            .and(&im_out)
            .and(out)
            .for_each(|&re, &im, o| *o = Complex::new(re * scaling, im * scaling));
    }

    fn spline<D>(
        x0: &ArrayRef1<f64>,
        y0: &ArrayRef<Complex<f64>, D>,
        x: &ArrayRef1<f64>,
        axis: Axis,
    ) -> Array<Complex<f64>, D>
    where
        D: Dimension + RemoveAxis,
        Dim<[usize; 1]>: DimAdd<<D as Dimension>::Smaller>,
    {
        // `Axis(0)` is already C-order. For `axis != Axis(0)`, pay the F->C transpose only when
        // downstream transforms use `as_slice()`: 3D+ N-D compaction always requires C-order, and
        // 2D `Axis(1)` uses the `bytemuck` strided GEMM fast path only when `blas` is disabled
        // (with `blas`, 2D `Axis(1)` unpacks `re`/`im` regardless of input layout).
        let force_c_order = axis != Axis(0) && (y0.ndim() > 2 || !cfg!(feature = "blas"));

        if !y0.is_empty() {
            // Fast path 1: C-contiguous N-D `Complex<f64>` along `Axis(0)` (including 1D).
            // Reinterprets `(n, k)` `Complex<f64>` as `(n, 2 * k)` `f64` with contiguous trailing
            // stride so `Interp1DBuilder` runs once with zero `re`/`im` copies.
            // (We intentionally avoid a 3D `(outer, n, 2 * inner)` view for `axis != Axis(0)`,
            // as non-contiguous trailing axes `(outer, 2 * inner)` degrade `ndarray-interp`.)
            if axis == Axis(0)
                && let Some(y0_slice) = y0.as_slice()
            {
                let n = y0.len_of(Axis(0));
                let k = y0_slice.len() / n;
                let mut out_dim = y0.raw_dim();
                out_dim[0] = x.len();
                let vec_cplx = spline_complex_axis0_slice(x0, y0_slice, n, k, x);
                return Array::from_shape_vec(out_dim, vec_cplx).unwrap();
            }

            // Fast path 2: F-contiguous 2D `Complex<f64>` along `Axis(1)` (`y0.t()` is C-order
            // along `Axis(0)`).
            if axis == Axis(1)
                && let Ok(y2d) = y0.view().into_dimensionality::<Ix2>()
                && let Some(t_slice) = y2d.t().as_slice()
            {
                let (m, n) = y2d.dim();
                let vec_cplx = spline_complex_axis0_slice(x0, t_slice, n, m, x);
                let out_f = Array2::from_shape_vec((x.len(), m), vec_cplx)
                    .unwrap()
                    .reversed_axes();
                let out_2d = if force_c_order {
                    out_f.as_standard_layout().into_owned()
                } else {
                    out_f
                };
                return out_2d.into_dimensionality::<D>().unwrap();
            }
        }

        // Fallback for remaining layouts/axes (e.g. 2D C-order `Axis(1)`, 2D F-order `Axis(0)`,
        // 3D+ `axis != Axis(0)`, and strided views): solve real and imaginary splines in parallel.
        let (real_part, imag_part) = rayon::join(
            || spline_f64(x0, &y0.mapv(|c| c.re), x, axis),
            || spline_f64(x0, &y0.mapv(|c| c.im), x, axis),
        );
        if force_c_order {
            let mut out = Array::zeros(real_part.raw_dim());
            Zip::from(&mut out)
                .and(&real_part)
                .and(&imag_part)
                .for_each(|o, &r, &i| *o = Complex::new(r, i));
            out
        } else {
            Zip::from(&real_part)
                .and(&imag_part)
                .map_collect(|&r, &i| Complex::new(r, i))
        }
    }

    fn transform_2d(matrix: &ArrayRef2<f64>, input: &ArrayRef2<Self>, axis: Axis) -> Array2<Self> {
        let mut out = Array2::zeros(input.dim());
        Self::transform_2d_into(matrix, input, axis, 1.0, &mut out);
        out
    }

    fn transform_2d_into(
        matrix: &ArrayRef2<f64>,
        input: &ArrayRef2<Self>,
        axis: Axis,
        scaling: f64,
        out: &mut ArrayRef2<Self>,
    ) {
        assert!(
            axis == Axis(0) || axis == Axis(1),
            "Axis {axis:?} is out of bounds for 2D transform"
        );
        if let (Some(in_slice), Some(out_slice)) = (input.as_slice(), out.as_slice_mut()) {
            match axis {
                Axis(0) => {
                    let (n, k) = input.dim();
                    let in_2d =
                        ArrayView2::from_shape((n, 2 * k), bytemuck::cast_slice(in_slice)).unwrap();
                    let mut out_2d =
                        ArrayViewMut2::from_shape((n, 2 * k), bytemuck::cast_slice_mut(out_slice))
                            .unwrap();

                    mat_mul_overwrite(scaling, matrix, &in_2d, &mut out_2d);
                    return;
                }
                Axis(1) => {
                    // With BLAS available, the fallback case below is faster,
                    // but without BLAS, this strided approach is quicker.
                    #[cfg(not(feature = "blas"))]
                    {
                        let (m, n) = input.dim();

                        let in_3d =
                            ArrayView3::from_shape((m, n, 2), bytemuck::cast_slice(in_slice))
                                .unwrap();
                        let in_re = in_3d.index_axis(Axis(2), 0);
                        let in_im = in_3d.index_axis(Axis(2), 1);

                        let out_3d = ArrayViewMut3::from_shape(
                            (m, n, 2),
                            bytemuck::cast_slice_mut(out_slice),
                        )
                        .unwrap();
                        let (out_re_3d, out_im_3d) = out_3d.split_at(Axis(2), 1);
                        let mut out_re = out_re_3d.index_axis_move(Axis(2), 0);
                        let mut out_im = out_im_3d.index_axis_move(Axis(2), 0);

                        let matrix_t = matrix.t();
                        rayon::join(
                            || mat_mul_overwrite(scaling, &in_re, &matrix_t, &mut out_re),
                            || mat_mul_overwrite(scaling, &in_im, &matrix_t, &mut out_im),
                        );
                        return;
                    }
                }
                _ => unreachable!(),
            }
        }
        // Fallback for non-contiguous / F-order views (and Axis(1) when BLAS is enabled)
        //
        // Because the transform matrix M is purely real, M * (R + i*I) = (M * R) + i * (M * I).
        // Computing two real GEMMs avoids the 4x matrix multiplications of a generic complex
        // GEMM (zgemm), halving the arithmetic operations.
        // We unpack real and imaginary parts concurrently using rayon::join:
        let (re_in, im_in) = rayon::join(|| input.mapv(|c| c.re), || input.mapv(|c| c.im));
        // Execute the real and imaginary dense GEMMs concurrently on separate threads:
        let (re_out, im_out) = match axis {
            Axis(0) => rayon::join(|| matrix.dot(&re_in), || matrix.dot(&im_in)),
            Axis(1) => {
                let matrix_t = matrix.t();
                rayon::join(|| re_in.dot(&matrix_t), || im_in.dot(&matrix_t))
            }
            _ => unreachable!(),
        };
        // Recombine the transformed real and imaginary components into complex numbers:
        Zip::from(&re_out)
            .and(&im_out)
            .and(out)
            .for_each(|&re, &im, out| *out = Complex::new(re * scaling, im * scaling));
    }
}

/// Validates dimensions and dispatches an N-D QDHT / IQDHT transform across 1D, 2D,
/// contiguous N-D compaction, or parallel lane-iteration paths.
pub(crate) fn execute_transform_into<T: HankelScalar, D: Dimension>(
    f: &ArrayRef<T, D>,
    axis: Axis,
    n_points: usize,
    matrix: &ArrayRef2<f64>,
    scaling: f64,
    out: &mut ArrayRef<T, D>,
) {
    assert_eq!(
        f.len_of(axis),
        n_points,
        "Input array length along axis {:?} ({}) does not match transformer n_points ({})",
        axis,
        f.len_of(axis),
        n_points
    );
    assert_eq!(
        out.raw_dim(),
        f.raw_dim(),
        "output 'out' array ({:?}) must have the same size as the input 'f' array ({:?})",
        out.raw_dim(),
        f.raw_dim(),
    );
    if f.is_empty() {
        return;
    }

    // 1D fast path: sequential execution without Rayon overhead
    if let Ok(f1d) = f.view().into_dimensionality::<Ix1>() {
        let mut out1d = out.view_mut().into_dimensionality::<Ix1>().unwrap();
        T::dot_real_matrix_into(matrix, &f1d, scaling, &mut out1d);
        return;
    }

    // 2D fast path: dense matrix-matrix multiplication (GEMM)
    if let Ok(f2d) = f.view().into_dimensionality::<Ix2>() {
        let mut out2d = out.view_mut().into_dimensionality::<Ix2>().unwrap();
        T::transform_2d_into(matrix, &f2d, axis, scaling, &mut out2d);
        return;
    }

    transform_by_2d_compaction_into(f, axis, matrix, scaling, out);
}

fn transform_by_2d_compaction_into<T: HankelScalar, D: Dimension>(
    f: &ArrayRef<T, D>,
    axis: Axis,
    matrix: &ArrayRef2<f64>,
    scaling: f64,
    out: &mut ArrayRef<T, D>,
) {
    // Fast path for C-contiguous arrays
    if let (Some(f_slice), Some(out_slice)) = (f.as_slice(), out.as_slice_mut()) {
        let shape = f.shape();
        let ax = axis.index();
        let outer: usize = shape[..ax].iter().product(); // 1 if first axis, M if last axis, A if middle
        let n = shape[ax];
        let inner: usize = shape[ax + 1..].iter().product(); // K if first axis, 1 if last axis, B if middle
        if outer == 1 {
            let new_shape = (n, inner);
            let f_2d = ArrayView2::from_shape(new_shape, f_slice).unwrap();
            let mut out_2d = ArrayViewMut2::from_shape(new_shape, out_slice).unwrap();

            T::transform_2d_into(matrix, &f_2d, Axis(0), scaling, &mut out_2d);
        } else if inner == 1 {
            let new_shape = (outer, n);
            let f_2d = ArrayView2::from_shape(new_shape, f_slice).unwrap();
            let mut out_2d = ArrayViewMut2::from_shape(new_shape, out_slice).unwrap();
            T::transform_2d_into(matrix, &f_2d, Axis(1), scaling, &mut out_2d);
        } else {
            let new_shape = (outer, n, inner);
            let f_3d = ArrayView3::from_shape(new_shape, f_slice).unwrap();
            let mut out_3d = ArrayViewMut3::from_shape(new_shape, out_slice).unwrap();
            #[cfg(not(feature = "blas"))]
            {
                Zip::from(f_3d.outer_iter())
                    .and(out_3d.outer_iter_mut())
                    .par_for_each(|f_2d, mut out_2d| {
                        T::transform_2d_into(matrix, &f_2d, Axis(0), scaling, &mut out_2d);
                    });
            }
            #[cfg(feature = "blas")]
            {
                // Iterate outer slices sequentially when BLAS is enabled so we do not
                // oversubscribe the BLAS library's own internal thread pool.
                for (f_2d, mut out_2d) in f_3d.outer_iter().zip(out_3d.outer_iter_mut()) {
                    T::transform_2d_into(matrix, &f_2d, Axis(0), scaling, &mut out_2d);
                }
            }
        }
        return;
    }

    // Fallback for non-contiguous 3D/N-D views: Rayon lane iteration
    transform_by_lines_into(f, axis, matrix, scaling, out);
}

fn transform_by_lines_into<T: HankelScalar, D: Dimension>(
    f: &ArrayRef<T, D>,
    axis: Axis,
    matrix: &ArrayRef2<f64>,
    scaling: f64,
    out: &mut ArrayRef<T, D>,
) {
    out.lanes_mut(axis)
        .into_iter()
        .zip(f.lanes(axis))
        .par_bridge()
        .for_each(|(mut out_line, fr_line)| {
            T::dot_real_matrix_into(matrix, &fr_line, scaling, &mut out_line);
        });
}

/// Interpolates a C-contiguous `(n, k)` slice of `Complex<f64>` along `Axis(0)` by viewing it as
/// a `(n, 2 * k)` `f64` array so `Interp1DBuilder` runs once with stride-1 trailing columns.
fn spline_complex_axis0_slice(
    x0: &ArrayRef1<f64>,
    slice: &[Complex<f64>],
    n: usize,
    k: usize,
    x: &ArrayRef1<f64>,
) -> Vec<Complex<f64>> {
    let f64_slice: &[f64] = bytemuck::cast_slice(slice);
    let in_2d = ArrayView2::from_shape((n, 2 * k), f64_slice).unwrap();
    let out_2d = spline_f64(x0, &in_2d, x, Axis(0));
    let (mut vec_f64, offset) = out_2d.into_raw_vec_and_offset();
    debug_assert_eq!(offset.unwrap_or(0), 0);
    vec_f64.truncate(x.len() * 2 * k);
    match bytemuck::try_cast_vec(vec_f64) {
        Ok(v) => v,
        Err((_, v)) => bytemuck::cast_slice::<f64, Complex<f64>>(&v).to_vec(),
    }
}
