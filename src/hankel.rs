use amos_bessel_rs::bessel_j;
use approx::{AbsDiffEq, RelativeEq};
use bessel_zeros::{BesselFunType, fast::bessel_zeros};
use ndarray::{
    Array, Array1, Array2, ArrayRef, ArrayRef1, ArrayRef2, ArrayView1, ArrayView2, ArrayView3,
    ArrayViewMut2, ArrayViewMut3, Axis, Dim, DimAdd, Dimension, Ix1, Ix2, IxDyn, RemoveAxis, Zip,
    linalg::{general_mat_mul, general_mat_vec_mul},
    s,
};
use ndarray_interp::interp1d::{Interp1DBuilder, cubic_spline::CubicSpline};
use ndarray_stats::QuantileExt;
use num_complex::Complex;
use num_traits::Zero;
use rayon::prelude::*;
use real_bessel::jn as bessel_j_real;
use roots::{SimpleConvergency, find_root_brent};
use std::{
    f64::consts::{FRAC_PI_2, PI},
    fmt::{self, Debug, Display},
};
use thiserror::Error;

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
fn mat_mul_overwrite(alpha: f64, a: &ArrayRef2<f64>, b: &ArrayRef2<f64>, c: &mut ArrayRef2<f64>) {
    #[cfg(feature = "blas")]
    {
        general_mat_mul(alpha, a, b, 0.0, c);
    }

    #[cfg(not(feature = "blas"))]
    {
        // `matrixmultiply` is single-threaded; chunk across Rayon threads once the GEMM is
        // large enough to amortize scheduling overhead. Split whichever outer dimension
        // (`m` vs `n`) is larger so the bigger operand (`a` vs `b`) is partitioned across
        // threads rather than redundantly packed on every thread.
        const PAR_GEMM_MIN_OPS: usize = 500_000;
        const MIN_CHUNK: usize = 16;
        let (m, k) = a.dim();
        let (_, n) = b.dim();
        let n_threads = rayon::current_num_threads().max(1);

        if n_threads > 1 && m.saturating_mul(k).saturating_mul(n) >= PAR_GEMM_MIN_OPS {
            if m >= n && m > MIN_CHUNK {
                let chunk = m.div_ceil(n_threads).max(MIN_CHUNK);
                a.axis_chunks_iter(Axis(0), chunk)
                    .into_par_iter()
                    .zip(c.axis_chunks_iter_mut(Axis(0), chunk))
                    .for_each(|(a_chunk, mut c_chunk)| {
                        general_mat_mul(alpha, &a_chunk, b, 0.0, &mut c_chunk);
                    });
                return;
            } else if n > MIN_CHUNK {
                let chunk = n.div_ceil(n_threads).max(MIN_CHUNK);
                b.axis_chunks_iter(Axis(1), chunk)
                    .into_par_iter()
                    .zip(c.axis_chunks_iter_mut(Axis(1), chunk))
                    .for_each(|(b_chunk, mut c_chunk)| {
                        general_mat_mul(alpha, a, &b_chunk, 0.0, &mut c_chunk);
                    });
                return;
            }
        }

        general_mat_mul(alpha, a, b, 0.0, c);
    }
}

/// Implementation of [`HankelScalar`] for real, 64-bit floating point numbers (`f64`).
/// This allows `HankelTransform` methods to be called directly on purely real arrays.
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
        spline_f64(x0, y0, x, axis)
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
/// This allows `HankelTransform` methods to be called directly on complex arrays. Real and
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
        ndarray::Zip::from(&re_out)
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
        let real_part = spline_f64(x0, &y0.mapv(|c| c.re), x, axis);
        let imag_part = spline_f64(x0, &y0.mapv(|c| c.im), x, axis);
        ndarray::Zip::from(&real_part)
            .and(&imag_part)
            .map_collect(|&r, &i| Complex::new(r, i))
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
                    // with BLAS available, the fallback case below is faster,
                    // but without BLAS, this strided approach is quicker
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
        // Fallback for non-contiguous / F-order views (and
        // Axis(1) when BLAS is enabled)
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
        ndarray::Zip::from(&re_out)
            .and(&im_out)
            .and(out)
            .for_each(|&re, &im, out| *out = Complex::new(re * scaling, im * scaling));
    }
}

/// The main struct for performing Hankel Transforms
///
/// This struct computes the quasi-discrete approximation of the continuous Hankel transform of order p:
///
/// `H_p{ f(r) } = Integral[ f(r) * J_p(k * r) * r dr ]` from `r = 0` to `infinity`
///
/// For the QDHT to work, the function must be sampled at specific points, which this struct generates
/// and stores in `self.r`. Any transform on this grid will be sampled at points
/// `self.v` (frequency space) or equivalently `self.kr`
/// (angular frequency or wavenumber space).
///
/// ## Native Complex Support
/// Because `HankelTransform` accepts arrays parameterized by `T: HankelScalar`, you can seamlessly
/// transform complex-valued arrays (e.g. `Array1<Complex64>`) without splitting them into real
/// and imaginary parts manually.
///
/// ## Examples
/// ```rust
/// # #[cfg(feature = "blas")]
/// # extern crate blas_src;
/// use hankrs::HankelTransform;
/// use ndarray::{Array1, Axis};
///
/// let transformer = HankelTransform::new(0, 10.0, 256).unwrap();
/// let r = transformer.radius();
/// let f = r.mapv(|rad| (-rad * rad).exp());
///
/// // Perform the quasi-discrete Hankel transform
/// let ht = transformer.qdht(&f, Axis(0));
/// ```
///
/// The constructor has one required argument (`order`). The remaining arguments offer
/// three different ways of specifying the radial (and therefore implicitly the frequency) points:
///
/// 1. Supply both a maximum radius `max_radius` and number of transform points `n_points`
/// 2. Supply the original (often equally spaced) `radial_grid` on which you currently
///    have sample points. This approach allows easy conversion from the original grid using
///    [`HankelTransform::to_transform_r`]. `t = HankelTransform::new_from_r_grid(order, r)`
///    is effectively equivalent to `t = HankelTransform::new(order, max_radius, n_points)`
///    except for the fact that the original radial grid is stored in the [`HankelTransform`]
///    object for use in [`HankelTransform::to_transform_r`] and
///    [`HankelTransform::to_original_r`].
/// 3. Supply the original (often equally spaced) `k`-space grid on which you
///    currently have sample points. This is most useful if you intend to do inverse
///    transforms. It allows easy conversion to and from the original grid using
///    [`HankelTransform::to_original_k`] and [`HankelTransform::to_transform_k`].
///    As in option 2, `n_points` is determined by `k_grid.len()`.
///    `max_radius` is determined in a more complex way from the maximum of `k_grid`.
///
/// The algorithm used is that from:
///
/// > *"Computation of quasi-discrete Hankel transforms of the integer
/// > order for propagating optical wave fields"*
/// > Manuel Guizar-Sicairos and Julio C. Guitierrez-Vega
/// > J. Opt. Soc. Am. A **21** (1) 53-58 (2004)
///
/// The algorithm also uses root finding to calculate the roots of the bessel function.
#[derive(PartialEq, Clone)]
pub struct HankelTransform {
    /// Transform order `p`
    order: i32,
    /// Number of sample points `N`
    n_points: usize,
    /// Radial extent of transform `r_max`
    max_radius: f64,
    /// Frequency extent of transform
    max_v: f64,
    /// wavenumber extent of transform
    max_kr: f64,
    /// Original radial grid on which sample points were provided
    original_radial_grid: Option<Array1<f64>>,
    /// Original `k`-space grid on which sample points were provided
    original_k_grid: Option<Array1<f64>>,
    /// Radial co-ordinate vector
    r: Array1<f64>,
    /// Radial wave number co-ordinate vector
    kr: Array1<f64>,
    /// Frequency co-ordinate vector
    v: Array1<f64>,
    /// Transform matrix
    t: Array2<f64>,
    /// Pre-scaled QDHT transform matrix: `M_qdht[i, j] = T[i, j] * (J_V[i] / J_R[j])`
    m_qdht: Array2<f64>,
    /// Scalar factor relating IQDHT to QDHT: `(J_R[k] / J_V[k])^2`
    iqdht_scale: f64,
    /// Frequency transform vector `J_V = J_{p+1}(\alpha) / v_{max}`
    jv: Array1<f64>,
    /// Radius transform vector `J_R = J_{p+1}(\alpha) / r_max`
    jr: Array1<f64>,
    /// Transform type (polar or spherical) that the object will perform
    transform_type: TransformType,
}

#[allow(clippy::missing_fields_in_debug)]
impl Debug for HankelTransform {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HankelTransform")
            .field("order", &self.order)
            .field("transform_type", &self.transform_type)
            .field("n_points", &self.n_points)
            .field("max_radius", &self.max_radius)
            .finish()
    }
}

impl AbsDiffEq for HankelTransform {
    type Epsilon = f64;

    fn default_epsilon() -> Self::Epsilon {
        f64::default_epsilon()
    }

    fn abs_diff_eq(&self, other: &Self, epsilon: Self::Epsilon) -> bool {
        self.relative_eq(other, epsilon, Self::default_max_relative())
    }
}

impl RelativeEq for HankelTransform {
    fn default_max_relative() -> Self::Epsilon {
        f64::default_max_relative()
    }

    fn relative_eq(
        &self,
        other: &Self,
        epsilon: Self::Epsilon,
        max_relative: Self::Epsilon,
    ) -> bool {
        self.order == other.order
            && self.transform_type == other.transform_type
            && self.n_points == other.n_points
            && self
                .max_radius
                .relative_eq(&other.max_radius, epsilon, max_relative)
            && self.r.relative_eq(&other.r, epsilon, max_relative)
            && self.kr.relative_eq(&other.kr, epsilon, max_relative)
            && self.v.relative_eq(&other.v, epsilon, max_relative)
            && self.t.relative_eq(&other.t, epsilon, max_relative)
            && self
                .m_qdht
                .relative_eq(&other.m_qdht, epsilon, max_relative)
            && self
                .iqdht_scale
                .relative_eq(&other.iqdht_scale, epsilon, max_relative)
            && self.jr.relative_eq(&other.jr, epsilon, max_relative)
            && self.jv.relative_eq(&other.jv, epsilon, max_relative)
    }
}

/// How the radial/frequency extent of a [`HankelTransform`] is specified at construction.
#[derive(Clone, Copy)]
pub(crate) enum GridSpec<'a> {
    MaxRadius { max_radius: f64, n_points: usize },
    RadialGrid(&'a Array1<f64>),
    KGrid(&'a Array1<f64>),
}

impl GridSpec<'_> {
    fn n_points(&self) -> usize {
        match self {
            Self::MaxRadius { n_points, .. } => *n_points,
            Self::RadialGrid(grid) | Self::KGrid(grid) => grid.len(),
        }
    }
}

/// Precomputed coordinate vectors and dense matrices for a QDHT / IQDHT grid.
pub(crate) struct QdhtGridAndMatrices {
    pub(crate) n_points: usize,
    pub(crate) max_radius: f64,
    pub(crate) max_v: f64,
    pub(crate) max_kr: f64,
    pub(crate) r: Array1<f64>,
    pub(crate) kr: Array1<f64>,
    pub(crate) v: Array1<f64>,
    pub(crate) t: Array2<f64>,
    pub(crate) m_qdht: Array2<f64>,
    pub(crate) iqdht_scale: f64,
    pub(crate) jv: Array1<f64>,
    pub(crate) jr: Array1<f64>,
}

/// Computes the Bessel roots, sampling grids, and pre-scaled QDHT / IQDHT transform matrices.
pub(crate) fn build_qdht_grid_and_matrices(
    order: i32,
    grid_spec: &GridSpec<'_>,
    transform_type: TransformType,
) -> Result<QdhtGridAndMatrices, HankelError> {
    let n_points = grid_spec.n_points();
    if n_points == 0 {
        return Err(HankelError::EmptyGrid);
    }

    let zero_fun: fn(i32, usize) -> Array1<f64> = match transform_type {
        TransformType::Polar => |ord: i32, n| {
            Array1::from_vec(bessel_zeros(BesselFunType::J, ord, n, 1e-6))
        },
        TransformType::Spherical => {
            if order < 0 {
                return Err(HankelError::InvalidOrder);
            }
            #[allow(clippy::cast_sign_loss)]
            |ord: i32, n: usize| spherical_jn_zeros(ord as u32, n)
        }
    };

    // N + 1 roots must be calculated before max_radius can be derived from a k_grid
    let alpha = zero_fun(order, n_points + 1);
    let alpha_n1 = alpha[n_points];
    let alpha = alpha.slice(s![0..n_points]).to_owned();

    let max_radius = match grid_spec {
        GridSpec::MaxRadius { max_radius, .. } => *max_radius,
        GridSpec::RadialGrid(rg) => *rg.max().map_err(|_| HankelError::EmptyGrid)?,
        GridSpec::KGrid(kg) => {
            let v_max = kg.max().map_err(|_| HankelError::EmptyGrid)? / (2.0 * PI);
            alpha_n1 / (2.0 * PI * v_max)
        }
    };
    if max_radius <= 0.0 || max_radius.is_nan() {
        return Err(HankelError::InvalidRadius);
    }

    // Calculate coordinate vectors
    let r = alpha.clone() * max_radius / alpha_n1;
    let v = alpha.clone() / (2.0 * PI * max_radius);
    let kr = 2.0 * PI * v.clone();
    let max_v = alpha_n1 / (2.0 * PI * max_radius);
    let max_kr = 2.0 * PI * max_v;
    let s = alpha_n1;

    let (jp1, jr, jv): (Array1<_>, Array1<_>, Array1<_>) = match transform_type {
        TransformType::Polar => {
            let jp1 = alpha.map(|a| bessel_j_real(order + 1, *a).abs());
            (jp1.clone(), jp1.clone() / max_radius, jp1 / max_v)
        }
        TransformType::Spherical => {
            let jp1 = alpha.map(|a| spherical_jn(f64::from(order + 1), *a).abs());
            (
                jp1.clone(),
                jp1.clone() / max_radius,
                jp1 * (max_radius.powi(2) * (PI / (2.0 * s.powi(3))).sqrt()),
            )
        }
    };

    let mut t = Array2::<f64>::zeros((n_points, n_points));
    Zip::indexed(&mut t).par_for_each(|(i, j), t_val| {
        // Only evaluate the expensive Bessel function for the upper triangle and diagonal
        if i <= j {
            let a_i = alpha[i];
            let a_j = alpha[j];
            let jp1_i = jp1[i];
            let jp1_j = jp1[j];

            let jp_val = match transform_type {
                TransformType::Polar => bessel_j_real(order, (a_i * a_j) / s),
                TransformType::Spherical => {
                    spherical_jn(f64::from(order), (a_i * a_j) / s) * (PI / (2.0 * s)).sqrt()
                }
            };
            // Write directly into the final T matrix
            *t_val = 2.0 * jp_val / (jp1_i * jp1_j * s);
        }
    });
    // Mirror to the lower triangle sequentially
    // Memory copying is instantaneous compared to evaluating the Bessel library
    for i in 0..n_points {
        for j in 0..i {
            t[[i, j]] = t[[j, i]];
        }
    }

    let iqdht_scale = (jr[0] / jv[0]).powi(2);

    let mut m_qdht = Array2::<f64>::zeros((n_points, n_points));
    Zip::indexed(&mut m_qdht)
        .and(&t)
        .par_for_each(|(i, j), mq, &t_val| {
            *mq = t_val * (jv[i] / jr[j]);
        });

    Ok(QdhtGridAndMatrices {
        n_points,
        max_radius,
        max_v,
        max_kr,
        r,
        kr,
        v,
        t,
        m_qdht,
        iqdht_scale,
        jv,
        jr,
    })
}

impl HankelTransform {
    /// Create a new `HankelTransform` by explicitly specifying the maximum radius and number of points.
    ///
    /// # Arguments
    /// * `order` - Transform order `p`.
    /// * `max_radius` - Radial extent of the transform `r_max`.
    /// * `n_points` - Number of sample points `N`.
    ///
    /// # Errors
    /// Returns [`HankelError::EmptyGrid`] if `n_points` is zero.
    /// Returns [`HankelError::InvalidRadius`] if `max_radius` is non-positive or NaN.
    pub fn new(order: i32, max_radius: f64, n_points: usize) -> Result<Self, HankelError> {
        Self::from_grid_spec(
            order,
            GridSpec::MaxRadius {
                max_radius,
                n_points,
            },
            None,
            None,
            TransformType::Polar,
        )
    }

    /// Create a new `HankelTransform` from an existing radial grid.
    ///
    /// This uses the length of the grid as the number of points, and the maximum value
    /// of the grid as the maximum radius.
    ///
    /// # Arguments
    /// * `order` - Transform order `p`.
    /// * `radial_grid` - The radial grid that will be used to sample input functions.
    ///
    /// # Errors
    /// Returns [`HankelError::EmptyGrid`] if `radial_grid` is empty.
    /// Returns [`HankelError::InvalidRadius`] if the maximum value in `radial_grid` is non-positive or NaN.
    pub fn new_from_r_grid(order: i32, radial_grid: Array1<f64>) -> Result<Self, HankelError> {
        let kernel = build_qdht_grid_and_matrices(
            order,
            &GridSpec::RadialGrid(&radial_grid),
            TransformType::Polar,
        )?;
        Ok(Self::from_kernel(
            order,
            kernel,
            Some(radial_grid),
            None,
            TransformType::Polar,
        ))
    }

    /// Create a new `HankelTransform` from an existing `k`-space grid.
    ///
    /// This uses the length of the grid as the number of points. The maximum radius
    /// is determined dynamically from the maximum value of the `k`-grid.
    ///
    /// # Arguments
    /// * `order` - Transform order `p`.
    /// * `k_grid` - The `k`-space grid that will be used to sample input functions.
    ///
    /// # Errors
    /// Returns [`HankelError::EmptyGrid`] if `k_grid` is empty.
    /// Returns [`HankelError::InvalidRadius`] if the maximum value in `k_grid` produces a non-positive or NaN maximum radius.
    pub fn new_from_k_grid(order: i32, k_grid: Array1<f64>) -> Result<Self, HankelError> {
        let kernel =
            build_qdht_grid_and_matrices(order, &GridSpec::KGrid(&k_grid), TransformType::Polar)?;
        Ok(Self::from_kernel(
            order,
            kernel,
            None,
            Some(k_grid),
            TransformType::Polar,
        ))
    }

    /// Create a new spherical `HankelTransform` by explicitly specifying the maximum radius and number of points.
    ///
    /// # Arguments
    /// * `order` - Transform order `p`.
    /// * `max_radius` - Radial extent of the transform `r_max`.
    /// * `n_points` - Number of sample points `N`.
    ///
    /// # Errors
    /// Returns [`HankelError::EmptyGrid`] if `n_points` is zero.
    /// Returns [`HankelError::InvalidOrder`] if `order` is negative.
    /// Returns [`HankelError::InvalidRadius`] if `max_radius` is non-positive or NaN.
    ///
    /// # See Also
    /// The [online `hankrs` book](https://etfrogers.github.io/hankrs/spherical_known_transforms.html)
    /// gives details of and demonstrates verified transform pairs (Gaussian and top-hat) for the spherical QDHT.
    pub fn new_spherical(
        order: i32,
        max_radius: f64,
        n_points: usize,
    ) -> Result<Self, HankelError> {
        Self::from_grid_spec(
            order,
            GridSpec::MaxRadius {
                max_radius,
                n_points,
            },
            None,
            None,
            TransformType::Spherical,
        )
    }

    /// Create a new spherical `HankelTransform` from an existing radial grid.
    ///
    /// This uses the length of the grid as the number of points, and the maximum value
    /// of the grid as the maximum radius.
    ///
    /// # Arguments
    /// * `order` - Transform order `p`.
    /// * `radial_grid` - The radial grid that will be used to sample input functions.
    ///
    /// # Errors
    /// Returns [`HankelError::EmptyGrid`] if `radial_grid` is empty.
    /// Returns [`HankelError::InvalidOrder`] if `order` is negative.
    /// Returns [`HankelError::InvalidRadius`] if the maximum value in `radial_grid` is non-positive or NaN.
    ///
    /// # See Also
    /// The [online `hankrs` book](https://etfrogers.github.io/hankrs/spherical_known_transforms.html)
    /// gives details of and demonstrates verified transform pairs (Gaussian and top-hat) for the spherical QDHT.
    pub fn new_spherical_from_r_grid(
        order: i32,
        radial_grid: Array1<f64>,
    ) -> Result<Self, HankelError> {
        let kernel = build_qdht_grid_and_matrices(
            order,
            &GridSpec::RadialGrid(&radial_grid),
            TransformType::Spherical,
        )?;
        Ok(Self::from_kernel(
            order,
            kernel,
            Some(radial_grid),
            None,
            TransformType::Spherical,
        ))
    }

    /// Create a new spherical `HankelTransform` from an existing `k`-space grid.
    ///
    /// This uses the length of the grid as the number of points. The maximum radius
    /// is determined dynamically from the maximum value of the `k`-grid.
    ///
    /// # Arguments
    /// * `order` - Transform order `p`.
    /// * `k_grid` - The `k`-space grid that will be used to sample input functions.
    ///
    /// # Errors
    /// Returns [`HankelError::EmptyGrid`] if `k_grid` is empty.
    /// Returns [`HankelError::InvalidOrder`] if `order` is negative.
    /// Returns [`HankelError::InvalidRadius`] if the maximum value in `k_grid` produces a non-positive or NaN maximum radius.
    ///
    /// # See Also
    /// The [online `hankrs` book](https://etfrogers.github.io/hankrs/spherical_known_transforms.html)
    /// gives details of and demonstrates verified transform pairs (Gaussian and top-hat) for the spherical QDHT.
    pub fn new_spherical_from_k_grid(order: i32, k_grid: Array1<f64>) -> Result<Self, HankelError> {
        let kernel = build_qdht_grid_and_matrices(
            order,
            &GridSpec::KGrid(&k_grid),
            TransformType::Spherical,
        )?;
        Ok(Self::from_kernel(
            order,
            kernel,
            None,
            Some(k_grid),
            TransformType::Spherical,
        ))
    }

    fn from_grid_spec(
        order: i32,
        grid_spec: GridSpec<'_>,
        original_radial_grid: Option<Array1<f64>>,
        original_k_grid: Option<Array1<f64>>,
        transform_type: TransformType,
    ) -> Result<Self, HankelError> {
        let kernel = build_qdht_grid_and_matrices(order, &grid_spec, transform_type)?;
        Ok(Self::from_kernel(
            order,
            kernel,
            original_radial_grid,
            original_k_grid,
            transform_type,
        ))
    }

    fn from_kernel(
        order: i32,
        kernel: QdhtGridAndMatrices,
        original_radial_grid: Option<Array1<f64>>,
        original_k_grid: Option<Array1<f64>>,
        transform_type: TransformType,
    ) -> Self {
        Self {
            order,
            n_points: kernel.n_points,
            max_radius: kernel.max_radius,
            max_v: kernel.max_v,
            max_kr: kernel.max_kr,
            original_radial_grid,
            original_k_grid,
            r: kernel.r,
            kr: kernel.kr,
            v: kernel.v,
            t: kernel.t,
            m_qdht: kernel.m_qdht,
            iqdht_scale: kernel.iqdht_scale,
            jv: kernel.jv,
            jr: kernel.jr,
            transform_type,
        }
    }

    /// Returns the order `p` of the transform.
    #[must_use]
    pub fn order(&self) -> i32 {
        self.order
    }

    /// Returns the maximum radius `r_max` of the transform.
    #[must_use]
    pub fn max_radius(&self) -> f64 {
        self.max_radius
    }

    /// Returns the maximum radial wavenumber `kr_max` of the transform.
    #[must_use]
    pub fn max_kr(&self) -> f64 {
        self.max_kr
    }

    /// Returns the maximum frequency `v_max` of the transform.
    #[must_use]
    pub fn max_frequency(&self) -> f64 {
        self.max_v
    }

    /// Returns the transform type (polar or spherical) that the object will perform.
    #[must_use]
    pub fn transform_type(&self) -> TransformType {
        self.transform_type
    }

    /// Returns the number of sample points `N`.
    #[must_use]
    pub fn n_points(&self) -> usize {
        self.n_points
    }

    /// Return the original radial grid used to construct the object, or `None`
    /// if the constructor was not called specifying a `radial_grid` parameter.
    ///
    /// # Returns
    /// An `Option` containing a view of the original radial grid used to construct the object.
    #[must_use]
    pub fn original_radial_grid(&self) -> Option<ArrayView1<'_, f64>> {
        self.original_radial_grid.as_ref().map(|a| a.view())
    }

    /// Return the original k grid used to construct the object, or `None`
    /// if the constructor was not called specifying a `k_grid` parameter.
    ///
    /// # Returns
    /// An `Option` containing a view of the original k grid used to construct the object.
    #[must_use]
    pub fn original_k_grid(&self) -> Option<ArrayView1<'_, f64>> {
        self.original_k_grid.as_ref().map(|a| a.view())
    }

    /// Interpolate a function, assumed to have been given at the original radial
    /// grid points used to construct the [`HankelTransform`] object onto the grid required
    /// for use in the QDHT algorithm.
    ///
    /// If the [`HankelTransform`] object was constructed with a (say) equally-spaced
    /// grid in radius, then it needs the function to transform to be sampled at a specific
    /// grid before it can be passed to [`HankelTransform::qdht`]. This method provides
    /// a convenient way of doing this.
    ///
    /// # Arguments
    /// * `function` - The function to be interpolated. Specified at the radial points
    ///   from [`HankelTransform::original_radial_grid`].
    /// * `axis` - Axis representing the radial dependence of `function`.
    ///
    /// # Returns
    /// Interpolated function suitable for passing to
    /// [`HankelTransform::qdht`] (sampled at `self.r`).
    ///
    /// # Errors
    /// Returns [`HankelError::Interpolation`] if the [`HankelTransform`] object was not constructed
    /// with an original radial grid.
    pub fn to_transform_r<T: HankelScalar>(
        &self,
        function: &ArrayRef<T, Ix1>,
    ) -> Result<Array1<T>, HankelError> {
        self.to_transform_r_nd(function, Axis(0))
    }

    /// Multi-dimensional equivalent of [`HankelTransform::to_transform_r`].
    ///
    /// Interpolates an N-dimensional function, assumed to have been given at the original radial
    /// grid points, onto the grid required for use in the QDHT algorithm along a specified axis.
    ///
    /// # Arguments
    /// * `function` - The N-dimensional function to be interpolated.
    /// * `axis` - Axis representing the radial dependence of `function`.
    ///
    /// # Returns
    /// Interpolated function suitable for passing to [`HankelTransform::qdht`].
    ///
    /// # Errors
    /// Returns [`HankelError::Interpolation`] if the [`HankelTransform`] object was not constructed
    /// with an original radial grid.
    pub fn to_transform_r_nd<T: HankelScalar, D: Dimension + RemoveAxis>(
        &self,
        function: &ArrayRef<T, D>,
        axis: Axis,
    ) -> Result<Array<T, D>, HankelError>
    where
        Dim<[usize; 1]>: DimAdd<<D as Dimension>::Smaller>,
    {
        if let Some(r_grid) = self.original_radial_grid() {
            Ok(T::spline(&r_grid, function, &self.r, axis))
        } else {
            Err(HankelError::Interpolation(
                "Attempted to interpolate onto transform radial grid on HankelTransform \
                    object that was not constructed with a radial grid"
                    .to_string(),
            ))
        }
    }

    /// Interpolate a function, assumed to have been given at the Hankel transform points
    /// `self.r` (as returned by [`HankelTransform::iqdht`]) back onto the original grid
    /// used to construct the [`HankelTransform`] object.
    ///
    /// If the [`HankelTransform`] object was constructed with a (say) equally-spaced
    /// grid in radius, it may be useful to convert back to this grid after an IQDHT.
    /// This method provides a convenient way of doing this.
    ///
    /// # Arguments
    /// * `function` - The function to be interpolated. Specified at the radial points
    ///   `self.r`.
    /// * `axis` - Axis representing the radial dependence of `function`.
    ///
    /// # Returns
    /// Interpolated function at the points held in [`HankelTransform::original_radial_grid`].
    ///
    /// # Errors
    /// Returns [`HankelError::Interpolation`] if the [`HankelTransform`] object was not constructed
    /// with an original radial grid.
    pub fn to_original_r<T: HankelScalar>(
        &self,
        function: &ArrayRef<T, Ix1>,
    ) -> Result<Array1<T>, HankelError> {
        self.to_original_r_nd(function, Axis(0))
    }

    /// Multi-dimensional equivalent of [`HankelTransform::to_original_r`].
    ///
    /// Interpolates an N-dimensional function, assumed to have been given at the Hankel transform points,
    /// back onto the original radial grid used to construct the object along a specified axis.
    ///
    /// # Arguments
    /// * `function` - The N-dimensional function to be interpolated.
    /// * `axis` - Axis representing the radial dependence of `function`.
    ///
    /// # Returns
    /// Interpolated function at the points held in [`HankelTransform::original_radial_grid`].
    ///
    /// # Errors
    /// Returns [`HankelError::Interpolation`] if the [`HankelTransform`] object was not constructed
    /// with an original radial grid.
    pub fn to_original_r_nd<T: HankelScalar, D>(
        &self,
        function: &ArrayRef<T, D>,
        axis: Axis,
    ) -> Result<Array<T, D>, HankelError>
    where
        D: Dimension + RemoveAxis,
        Dim<[usize; 1]>: DimAdd<<D as Dimension>::Smaller>,
    {
        if let Some(r_grid) = self.original_radial_grid() {
            Ok(T::spline(&self.r, function, &r_grid, axis))
        } else {
            Err(HankelError::Interpolation(
                "Attempted to interpolate onto original_radial_grid on HankelTransform \
                    object that was not constructed with a radial grid"
                    .to_string(),
            ))
        }
    }

    /// Interpolate a function, assumed to have been given at the original k
    /// grid points used to construct the [`HankelTransform`] object onto the grid required
    /// for use in the IQDHT algorithm.
    ///
    /// If the [`HankelTransform`] object was constructed with a (say) equally-spaced
    /// grid in `k`, then it needs the function to transform to be sampled at a specific
    /// grid before it can be passed to [`HankelTransform::iqdht`]. This method provides
    /// a convenient way of doing this.
    ///
    /// # Arguments
    /// * `function` - The function to be interpolated. Specified at the k points
    ///   from [`HankelTransform::original_k_grid`].
    /// * `axis` - Axis representing the frequency dependence of `function`.
    ///
    /// # Returns
    /// Interpolated function suitable for passing to
    /// [`HankelTransform::iqdht`] (sampled at `self.kr`).
    ///
    /// # Errors
    /// Returns [`HankelError::Interpolation`] if the [`HankelTransform`] object was not constructed
    /// with an original `k`-space grid.
    pub fn to_transform_k<T: HankelScalar>(
        &self,
        function: &ArrayRef<T, Ix1>,
    ) -> Result<Array1<T>, HankelError> {
        self.to_transform_k_nd(function, Axis(0))
    }

    /// Multi-dimensional equivalent of [`HankelTransform::to_transform_k`].
    ///
    /// Interpolates an N-dimensional function, assumed to have been given at the original `k`-space
    /// grid points, onto the grid required for use in the IQDHT algorithm along a specified axis.
    ///
    /// # Arguments
    /// * `function` - The N-dimensional function to be interpolated.
    /// * `axis` - Axis representing the frequency dependence of `function`.
    ///
    /// # Returns
    /// Interpolated function suitable for passing to [`HankelTransform::iqdht`].
    ///
    /// # Errors
    /// Returns [`HankelError::Interpolation`] if the [`HankelTransform`] object was not constructed
    /// with an original `k`-space grid.
    pub fn to_transform_k_nd<T: HankelScalar, D>(
        &self,
        function: &ArrayRef<T, D>,
        axis: Axis,
    ) -> Result<Array<T, D>, HankelError>
    where
        Dim<[usize; 1]>: DimAdd<<D as Dimension>::Smaller>,
        D: Dimension + RemoveAxis,
    {
        if let Some(k_grid) = self.original_k_grid() {
            Ok(T::spline(&k_grid, function, &self.kr, axis))
        } else {
            Err(HankelError::Interpolation(
                "Attempted to interpolate onto transform k grid on HankelTransform \
                    object that was not constructed with a k_grid"
                    .to_string(),
            ))
        }
    }

    /// Interpolate a function, assumed to have been given at the Hankel transform points
    /// `self.kr` (as returned by [`HankelTransform::qdht`]) back onto the original grid
    /// used to construct the [`HankelTransform`] object.
    ///
    /// If the [`HankelTransform`] object was constructed with a (say) equally-spaced
    /// grid in `k`, it may be useful to convert back to this grid after a QDHT.
    /// This method provides a convenient way of doing this.
    ///
    /// # Arguments
    /// * `function` - The function to be interpolated. Specified at the wavenumber points
    ///   `self.kr`.
    /// * `axis` - Axis representing the frequency dependence of `function`.
    ///
    /// # Returns
    /// Interpolated function at the points held in [`HankelTransform::original_k_grid`].
    ///
    /// # Errors
    /// Returns [`HankelError::Interpolation`] if the [`HankelTransform`] object was not constructed
    /// with an original `k`-space grid.
    pub fn to_original_k<T: HankelScalar>(
        &self,
        function: &ArrayRef<T, Ix1>,
    ) -> Result<Array1<T>, HankelError> {
        self.to_original_k_nd(function, Axis(0))
    }

    /// Multi-dimensional equivalent of [`HankelTransform::to_original_k`].
    ///
    /// Interpolates an N-dimensional function, assumed to have been given at the Hankel transform points,
    /// back onto the original `k`-space grid used to construct the object along a specified axis.
    ///
    /// # Arguments
    /// * `function` - The N-dimensional function to be interpolated.
    /// * `axis` - Axis representing the frequency dependence of `function`.
    ///
    /// # Returns
    /// Interpolated function at the points held in [`HankelTransform::original_k_grid`].
    ///
    /// # Errors
    /// Returns [`HankelError::Interpolation`] if the [`HankelTransform`] object was not constructed
    /// with an original `k`-space grid.
    pub fn to_original_k_nd<T: HankelScalar, D>(
        &self,
        function: &ArrayRef<T, D>,
        axis: Axis,
    ) -> Result<Array<T, D>, HankelError>
    where
        Dim<[usize; 1]>: DimAdd<<D as Dimension>::Smaller>,
        D: Dimension + RemoveAxis,
    {
        if let Some(k_grid) = self.original_k_grid() {
            Ok(T::spline(&self.kr, function, &k_grid, axis))
        } else {
            Err(HankelError::Interpolation(
                "Attempted to interpolate onto original_k_grid on HankelTransform \
                    object that was not constructed with a k_grid"
                    .to_string(),
            ))
        }
    }

    /// QDHT: Quasi Discrete Hankel Transform
    ///
    /// Performs the Hankel transform of a function of radius, returning
    /// a function of frequency.
    ///
    /// Mathematically, it computes `F(v) = H{ f(r) }`.
    /// In terms of the discrete matrix operations, it evaluates:
    ///
    /// `F = J_V * ( T * (f / J_R) ) = M_qdht * f`
    ///
    /// where `T` is the symmetric transform matrix and `M_qdht[i, j] = T[i, j] * (J_V[i] / J_R[j])`
    /// is precomputed at initialization to allow direct dense matrix multiplication without
    /// separate vector scaling sweeps.
    ///
    /// # Warning
    /// The input function must be sampled at the points `self.r`, and the output
    /// will be sampled at the points `self.v` (or equivalently `self.kr`).
    ///
    /// # Arguments
    /// * `fr` - Function in real space as a function of radius (sampled at `self.r`).
    /// * `axis` - Axis over which to compute the Hankel transform.
    ///
    /// # Returns
    /// Function in frequency space (sampled at `self.v`).
    ///
    /// To reuse an existing output buffer and avoid allocating, see [`HankelTransform::qdht_into`].
    ///
    /// # Panics
    /// Panics if `axis` is out of bounds for `fr`, or if the length of `fr` along `axis`
    /// does not match [`HankelTransform::n_points`].
    #[must_use]
    pub fn qdht<T: HankelScalar, D: Dimension>(
        &self,
        fr: &ArrayRef<T, D>,
        axis: Axis,
    ) -> Array<T, D> {
        let mut out = Array::zeros(fr.raw_dim());
        self.qdht_into(fr, axis, &mut out);
        out
    }

    /// Non-allocating variant of [`HankelTransform::qdht`] that writes the transform directly
    /// into a pre-allocated output buffer `out`.
    ///
    /// Existing contents of `out` are overwritten without being read, so `out` does not need
    /// to be zeroed before reuse. For best performance and zero allocations (especially for
    /// `Complex<f64>` and N-D arrays), pass C-contiguous arrays.
    ///
    /// # Arguments
    /// * `fr` - Function in real space as a function of radius (sampled at `self.r`).
    /// * `axis` - Axis over which to compute the Hankel transform.
    /// * `out` - Pre-allocated output buffer with the same shape as `fr`, which will receive
    ///   the transformed function in frequency space (sampled at `self.v`).
    ///
    /// # Panics
    /// Panics if `axis` is out of bounds for `fr`, if the length of `fr` along `axis`
    /// does not match [`HankelTransform::n_points`], or if `out` does not have the same
    /// shape as `fr`.
    pub fn qdht_into<T: HankelScalar, D: Dimension>(
        &self,
        fr: &ArrayRef<T, D>,
        axis: Axis,
        out: &mut ArrayRef<T, D>,
    ) {
        self.transform_array_into(fr, axis, 1.0, out);
    }

    /// IQDHT: Inverse Quasi Discrete Hankel Transform
    ///
    /// Performs the inverse Hankel transform of a function of frequency, returning
    /// a function of radius.
    ///
    /// Mathematically, it computes `f(r) = H^{-1}{ F(v) }`.
    /// Because the QDHT transform matrix `T` is symmetric and its own inverse, the discrete
    /// matrix operation evaluates:
    ///
    /// `f = J_R * ( T * (F / J_V) ) = (v_max / r_max)^2 * (M_qdht * F)`
    ///
    /// Using the scalar conversion factor `iqdht_scale = (v_max / r_max)^2`, this is evaluated
    /// via the pre-scaled `M_qdht` matrix with fused scalar multiplication.
    ///
    /// # Arguments
    /// * `fv` - Function in frequency space (sampled at `self.v`).
    /// * `axis` - Axis over which to compute the Hankel transform.
    ///
    /// # Returns
    /// Radial function (sampled at `self.r`) = IHT(fv).
    ///
    /// To reuse an existing output buffer and avoid allocating, see [`HankelTransform::iqdht_into`].
    ///
    /// # Panics
    /// Panics if `axis` is out of bounds for `fv`, or if the length of `fv` along `axis`
    /// does not match [`HankelTransform::n_points`].
    #[must_use]
    pub fn iqdht<T: HankelScalar, D: Dimension>(
        &self,
        fv: &ArrayRef<T, D>,
        axis: Axis,
    ) -> Array<T, D> {
        let mut out = Array::zeros(fv.raw_dim());
        self.iqdht_into(fv, axis, &mut out);
        out
    }

    /// Non-allocating variant of [`HankelTransform::iqdht`] that writes the inverse transform
    /// directly into a pre-allocated output buffer `out`.
    ///
    /// Existing contents of `out` are overwritten without being read, so `out` does not need
    /// to be zeroed before reuse. For best performance and zero allocations (especially for
    /// `Complex<f64>` and N-D arrays), pass C-contiguous arrays.
    ///
    /// # Arguments
    /// * `fv` - Function in frequency space (sampled at `self.v`).
    /// * `axis` - Axis over which to compute the Hankel transform.
    /// * `out` - Pre-allocated output buffer with the same shape as `fv`, which will receive
    ///   the transformed radial function (sampled at `self.r`).
    ///
    /// # Panics
    /// Panics if `axis` is out of bounds for `fv`, if the length of `fv` along `axis`
    /// does not match [`HankelTransform::n_points`], or if `out` does not have the same
    /// shape as `fv`.
    pub fn iqdht_into<T: HankelScalar, D: Dimension>(
        &self,
        fv: &ArrayRef<T, D>,
        axis: Axis,
        out: &mut ArrayRef<T, D>,
    ) {
        self.transform_array_into(fv, axis, self.iqdht_scale, out);
    }

    fn transform_array_into<T: HankelScalar, D: Dimension>(
        &self,
        f: &ArrayRef<T, D>,
        axis: Axis,
        scaling: f64,
        out: &mut ArrayRef<T, D>,
    ) {
        assert_eq!(
            f.len_of(axis),
            self.n_points,
            "Input array length along axis {:?} ({}) does not match transformer n_points ({})",
            axis,
            f.len_of(axis),
            self.n_points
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

        let matrix = &self.m_qdht;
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

        Self::transform_by_2d_compaction_into(f, axis, matrix, scaling, out);
    }

    fn transform_by_2d_compaction_into<T: HankelScalar, D: Dimension>(
        f: &ArrayRef<T, D>,
        axis: Axis,
        matrix: &ArrayRef2<f64>,
        scaling: f64,
        out: &mut ArrayRef<T, D>,
    ) {
        // Fast path for contiguous arrays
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
                    for i in 0..outer {
                        T::transform_2d_into(
                            matrix,
                            &f_3d.slice(s![i, .., ..]),
                            Axis(0),
                            scaling,
                            &mut out_3d.slice_mut(s![i, .., ..]),
                        );
                    }
                }
            }
            return;
        }
        // Fallback for 3D/N-D: Rayon lane iteration
        Self::transform_by_lines_into(f, axis, matrix, scaling, out);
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

    /// Returns a view of the base transform matrix `T`.
    #[must_use]
    pub fn transform_matrix(&self) -> ArrayView2<'_, f64> {
        self.t.view()
    }

    /// Returns a view of the pre-scaled QDHT transform matrix.
    #[must_use]
    pub fn qdht_matrix(&self) -> ArrayView2<'_, f64> {
        self.m_qdht.view()
    }

    /// Returns the pre-scaled IQDHT transform matrix: `M_iqdht = iqdht_scale * M_qdht`.
    #[must_use]
    pub fn iqdht_matrix(&self) -> Array2<f64> {
        &self.m_qdht * self.iqdht_scale
    }

    /// Returns the scalar conversion factor relating IQDHT to QDHT: `M_iqdht = iqdht_scale * M_qdht`.
    #[must_use]
    pub fn iqdht_scale(&self) -> f64 {
        self.iqdht_scale
    }

    /// Returns a view of the radial coordinate vector `r`.
    #[must_use]
    pub fn radius(&self) -> ArrayView1<'_, f64> {
        self.r.view()
    }

    /// Returns a view of the frequency coordinate vector `v`.
    #[must_use]
    pub fn frequency(&self) -> ArrayView1<'_, f64> {
        self.v.view()
    }

    /// Returns a view of the radial wave number coordinate vector `kr`.
    #[must_use]
    pub fn kr(&self) -> ArrayView1<'_, f64> {
        self.kr.view()
    }

    /// Consumes the transform and returns the radial coordinate vector `r`.
    pub(crate) fn into_radius(self) -> Array1<f64> {
        self.r
    }

    /// Consumes the transform and returns the radial wave number coordinate vector `kr`.
    pub(crate) fn into_kr(self) -> Array1<f64> {
        self.kr
    }
}

fn perms<D: Dimension>(axis: Axis, ndim: usize) -> (D, D) {
    let mut forward_perm: Vec<usize> = (0..ndim).collect();
    forward_perm.remove(axis.index());
    forward_perm.insert(0, axis.index());

    let mut backward_perm: Vec<usize> = (0..ndim).collect();
    backward_perm.remove(0);
    backward_perm.insert(axis.index(), 0);

    let forward_dim = IxDyn(&forward_perm);
    let backward_dim = IxDyn(&backward_perm);
    let forward_d: D = D::from_dimension(&forward_dim).expect("Dimension conversion failed");
    let backward_d: D = D::from_dimension(&backward_dim).expect("Dimension conversion failed");
    (forward_d, backward_d)
}

fn spline_f64<D>(
    x0: &ArrayRef1<f64>,
    y0: &ArrayRef<f64, D>,
    x: &ArrayRef1<f64>,
    axis: Axis,
) -> Array<f64, D>
where
    D: Dimension + RemoveAxis,
    Dim<[usize; 1]>: DimAdd<<D as Dimension>::Smaller>,
{
    let (y0, inverse_perms) = if axis == Axis(0) {
        (y0.view(), None)
    } else {
        let (forward_perms, inverse_perms) = perms::<D>(axis, y0.ndim());
        let y0_ = y0.view().permuted_axes(forward_perms);

        (y0_, Some(inverse_perms))
    };
    let interpolator = Interp1DBuilder::new(y0.into_dyn())
        .x(x0.view())
        .strategy(CubicSpline::new().extrapolate(true))
        .build()
        .unwrap();
    let mut result = interpolator
        .interp_array(&x.view())
        .unwrap()
        .into_dimensionality::<D>()
        .unwrap();
    if axis != Axis(0) {
        result = result.permuted_axes(inverse_perms.unwrap()).to_owned();
    }
    result
}

/// An error that occurs during Hankel transform operations.
#[derive(Debug, Clone, Error, PartialEq, Eq)]
pub enum HankelError {
    /// Indicates that a supplied grid was empty.
    #[error("Grid must contain at least one point")]
    EmptyGrid,
    /// Indicates that the maximum radius derived or provided was zero or negative.
    #[error("Maximum radius must be greater than zero")]
    InvalidRadius,
    /// An error that occurs when trying to interpolate onto a transform grid (k or r)
    /// on a `HankelTransform` object that was not constructed with such a grid.
    #[error("Interpolation failed: {0}")]
    Interpolation(String),
    /// Indicates that the order of the Hankel transform is invalid.
    #[error("For a spherical Hankel transform, the order must be non-negative")]
    InvalidOrder,
}

/// Indicates the type of Hankel transform that a [`HankelTransform`] object will perform.
#[derive(Debug, Clone, PartialEq, Eq, Copy, Hash)]
pub enum TransformType {
    /// Indicates a polar Hankel transform.
    Polar,
    /// Indicates a spherical Hankel transform.
    Spherical,
}

impl TransformType {
    /// Returns the string slice representation of the transform type (`"polar"` or `"spherical"`).
    #[must_use]
    pub fn as_str(&self) -> &'static str {
        match self {
            TransformType::Polar => "polar",
            TransformType::Spherical => "spherical",
        }
    }
}

impl Display for TransformType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.as_str())
    }
}

// adapted from SciPy Cookbook https://scipy-cookbook.readthedocs.io/items/SphericalBesselZeros.html
pub(super) fn spherical_jn_zeros(order: u32, n_points: usize) -> Array1<f64> {
    let order_usize = order as usize;
    let mut zerosj = Array2::<f64>::zeros((order_usize + 1, n_points));
    #[allow(clippy::cast_precision_loss)]
    for (i, v) in zerosj.row_mut(0).iter_mut().enumerate() {
        *v = (i as f64 + 1.0) * PI;
    }
    if order == 0 {
        return zerosj.row(0).to_owned();
    }

    #[allow(clippy::cast_precision_loss)]
    let mut points = Array1::from_shape_fn(n_points + order_usize, |j| (j as f64 + 1.0) * PI);

    // Setup the exact same convergence tolerances as SciPy's default brentq
    // SciPy defaults: xtol=2e-12, maxiter=100
    let mut convergency = SimpleConvergency {
        eps: 2e-12,
        max_iter: 100,
    };

    for i in 1..=order_usize {
        for j in 0..(n_points + (order_usize) - i) {
            let a = points[j];
            let b = points[j + 1];

            // find_root_brent requires opposite signs at `a` and `b` (a valid bracket).
            #[allow(clippy::cast_precision_loss)]
            let root = find_root_brent(a, b, |r| spherical_jn(i as f64, r), &mut convergency)
                .expect("Failed to converge or bracket the root");

            // Update in-place! Because we read `points[j+1]` on the next loop,
            // overwriting `points[j]` here is perfectly safe and zero-allocation.
            points[j] = root;
        }
        zerosj
            .row_mut(i)
            .slice_mut(s![..n_points])
            .assign(&points.slice(s![..n_points]));
    }
    zerosj.row(order_usize).to_owned()
}

pub(super) fn spherical_jn(order: f64, z: f64) -> f64 {
    (FRAC_PI_2 / z).sqrt() * bessel_j(order + 0.5, z).unwrap()
}
