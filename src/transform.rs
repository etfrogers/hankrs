use std::fmt::Debug;

use approx::{AbsDiffEq, RelativeEq};
use ndarray::{
    Array, Array1, Array2, ArrayRef, ArrayView1, ArrayView2, Axis, Dim, DimAdd, Dimension, Ix1,
    RemoveAxis,
};

use crate::bessel::{GridSpec, build_qdht_grid_and_matrices};
use crate::compute::{HankelScalar, execute_transform_into};
use crate::types::{HankelError, TransformType};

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
/// > Manuel Guizar-Sicairos and Julio C. Gutiérrez-Vega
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
    /// Wavenumber extent of transform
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
        // `original_radial_grid` and `original_k_grid` are intentionally excluded so that
        // transformers representing the same QDHT mathematical operator compare approximately
        // equal regardless of which constructor created them.
        self.order == other.order
            && self.transform_type == other.transform_type
            && self.n_points == other.n_points
            && self
                .max_radius
                .relative_eq(&other.max_radius, epsilon, max_relative)
            && self.max_v.relative_eq(&other.max_v, epsilon, max_relative)
            && self
                .max_kr
                .relative_eq(&other.max_kr, epsilon, max_relative)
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
    }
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
    /// Returns [`HankelError::InvalidRadius`] if `max_radius` is non-positive or non-finite.
    pub fn new(order: i32, max_radius: f64, n_points: usize) -> Result<Self, HankelError> {
        Self::from_grid_spec(
            order,
            GridSpec::MaxRadius {
                max_radius,
                n_points,
            },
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
    /// Returns [`HankelError::InvalidRadius`] if `radial_grid` contains `NaN` or its maximum value is non-positive or non-finite.
    pub fn new_from_r_grid(order: i32, radial_grid: Array1<f64>) -> Result<Self, HankelError> {
        Self::from_grid_spec(
            order,
            GridSpec::RadialGrid(radial_grid),
            TransformType::Polar,
        )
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
    /// Returns [`HankelError::InvalidRadius`] if `k_grid` contains `NaN` or its maximum value produces a non-positive or non-finite maximum radius.
    pub fn new_from_k_grid(order: i32, k_grid: Array1<f64>) -> Result<Self, HankelError> {
        Self::from_grid_spec(order, GridSpec::KGrid(k_grid), TransformType::Polar)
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
    /// Returns [`HankelError::InvalidRadius`] if `max_radius` is non-positive or non-finite.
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
    /// Returns [`HankelError::InvalidRadius`] if `radial_grid` contains `NaN` or its maximum value is non-positive or non-finite.
    ///
    /// # See Also
    /// The [online `hankrs` book](https://etfrogers.github.io/hankrs/spherical_known_transforms.html)
    /// gives details of and demonstrates verified transform pairs (Gaussian and top-hat) for the spherical QDHT.
    pub fn new_spherical_from_r_grid(
        order: i32,
        radial_grid: Array1<f64>,
    ) -> Result<Self, HankelError> {
        Self::from_grid_spec(
            order,
            GridSpec::RadialGrid(radial_grid),
            TransformType::Spherical,
        )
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
    /// Returns [`HankelError::InvalidRadius`] if `k_grid` contains `NaN` or its maximum value produces a non-positive or non-finite maximum radius.
    ///
    /// # See Also
    /// The [online `hankrs` book](https://etfrogers.github.io/hankrs/spherical_known_transforms.html)
    /// gives details of and demonstrates verified transform pairs (Gaussian and top-hat) for the spherical QDHT.
    pub fn new_spherical_from_k_grid(order: i32, k_grid: Array1<f64>) -> Result<Self, HankelError> {
        Self::from_grid_spec(order, GridSpec::KGrid(k_grid), TransformType::Spherical)
    }

    fn from_grid_spec(
        order: i32,
        grid_spec: GridSpec,
        transform_type: TransformType,
    ) -> Result<Self, HankelError> {
        let kernel = build_qdht_grid_and_matrices(order, &grid_spec, transform_type)?;
        let (original_radial_grid, original_k_grid) = match grid_spec {
            GridSpec::MaxRadius { .. } => (None, None),
            GridSpec::RadialGrid(rg) => (Some(rg), None),
            GridSpec::KGrid(kg) => (None, Some(kg)),
        };
        Ok(Self {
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
            transform_type,
        })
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
    /// * `function` - The 1D function to be interpolated, specified at the radial points
    ///   from [`HankelTransform::original_radial_grid`].
    ///
    /// # Returns
    /// Interpolated function suitable for passing to
    /// [`HankelTransform::qdht`] (sampled at `self.r`).
    ///
    /// # Errors
    /// Returns [`HankelError::Interpolation`] if the [`HankelTransform`] object was not constructed
    /// with an original radial grid.
    ///
    /// # Panics
    /// Panics if `function.len()` does not match [`HankelTransform::n_points`], or if the original
    /// radial grid is not strictly increasing or has too few points for cubic spline interpolation.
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
    ///
    /// # Panics
    /// Panics if `axis` is out of bounds for `function`, if `function.len_of(axis)` does not match
    /// [`HankelTransform::n_points`], or if the original radial grid is not strictly increasing or
    /// has too few points for cubic spline interpolation.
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
    /// * `function` - The 1D function to be interpolated, specified at the radial points
    ///   `self.r`.
    ///
    /// # Returns
    /// Interpolated function at the points held in [`HankelTransform::original_radial_grid`].
    ///
    /// # Errors
    /// Returns [`HankelError::Interpolation`] if the [`HankelTransform`] object was not constructed
    /// with an original radial grid.
    ///
    /// # Panics
    /// Panics if `function.len()` does not match [`HankelTransform::n_points`], or if `n_points`
    /// is too small for cubic spline interpolation.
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
    ///
    /// # Panics
    /// Panics if `axis` is out of bounds for `function`, if `function.len_of(axis)` does not match
    /// [`HankelTransform::n_points`], or if `n_points` is too small for cubic spline interpolation.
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
    /// * `function` - The 1D function to be interpolated, specified at the `k` points
    ///   from [`HankelTransform::original_k_grid`].
    ///
    /// # Returns
    /// Interpolated function suitable for passing to
    /// [`HankelTransform::iqdht`] (sampled at `self.kr`).
    ///
    /// # Errors
    /// Returns [`HankelError::Interpolation`] if the [`HankelTransform`] object was not constructed
    /// with an original `k`-space grid.
    ///
    /// # Panics
    /// Panics if `function.len()` does not match [`HankelTransform::n_points`], or if the original
    /// `k`-space grid is not strictly increasing or has too few points for cubic spline interpolation.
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
    ///
    /// # Panics
    /// Panics if `axis` is out of bounds for `function`, if `function.len_of(axis)` does not match
    /// [`HankelTransform::n_points`], or if the original `k`-space grid is not strictly increasing or
    /// has too few points for cubic spline interpolation.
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
    /// * `function` - The 1D function to be interpolated, specified at the wavenumber points
    ///   `self.kr`.
    ///
    /// # Returns
    /// Interpolated function at the points held in [`HankelTransform::original_k_grid`].
    ///
    /// # Errors
    /// Returns [`HankelError::Interpolation`] if the [`HankelTransform`] object was not constructed
    /// with an original `k`-space grid.
    ///
    /// # Panics
    /// Panics if `function.len()` does not match [`HankelTransform::n_points`], or if `n_points`
    /// is too small for cubic spline interpolation.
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
    ///
    /// # Panics
    /// Panics if `axis` is out of bounds for `function`, if `function.len_of(axis)` does not match
    /// [`HankelTransform::n_points`], or if `n_points` is too small for cubic spline interpolation.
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
    /// to be zeroed before reuse. `f64` transforms never allocate temporary arrays. For
    /// `Complex<f64>` data, C-contiguous 2D and N-D arrays avoid temporary allocations along
    /// `Axis(0)` (and along `Axis(1)` without the `blas` feature); 1D, non-contiguous, and
    /// BLAS `Axis(1)` complex transforms still allocate temporary real/imaginary buffers.
    ///
    /// # Examples
    /// ```rust
    /// # #[cfg(feature = "blas")]
    /// # extern crate blas_src;
    /// use hankrs::HankelTransform;
    /// use ndarray::{Array1, Axis};
    ///
    /// let transformer = HankelTransform::new(0, 10.0, 256).unwrap();
    /// let mut r_buf = transformer.radius().mapv(|r| (-r * r).exp());
    /// let mut k_buf = Array1::<f64>::zeros(r_buf.raw_dim());
    ///
    /// // Reuse `k_buf` and `r_buf` across iterations without per-call output allocations
    /// transformer.qdht_into(&r_buf, Axis(0), &mut k_buf);
    /// transformer.iqdht_into(&k_buf, Axis(0), &mut r_buf);
    /// ```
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
        execute_transform_into(fr, axis, self.n_points, &self.m_qdht, 1.0, out);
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
    /// `f = J_R * ( T * (F / J_V) ) = iqdht_scale * (M_qdht * F)`
    ///
    /// where `iqdht_scale = (J_R / J_V)^2` (equal to `(v_max / r_max)^2` for polar transforms
    /// and `2 * alpha_{N+1}^3 / (pi * r_max^6)` for spherical transforms) is applied alongside
    /// the pre-scaled `M_qdht` matrix product.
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
    /// to be zeroed before reuse. `f64` transforms never allocate temporary arrays. For
    /// `Complex<f64>` data, C-contiguous 2D and N-D arrays avoid temporary allocations along
    /// `Axis(0)` (and along `Axis(1)` without the `blas` feature); 1D, non-contiguous, and
    /// BLAS `Axis(1)` complex transforms still allocate temporary real/imaginary buffers.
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
        execute_transform_into(fv, axis, self.n_points, &self.m_qdht, self.iqdht_scale, out);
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

    /// Returns the scalar conversion factor `iqdht_scale = (J_R / J_V)^2` relating IQDHT to QDHT
    /// (`M_iqdht = iqdht_scale * M_qdht`).
    ///
    /// For polar transforms this equals `(v_max / r_max)^2`; for spherical transforms it equals
    /// `2 * alpha_{N+1}^3 / (pi * r_max^6)`.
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
