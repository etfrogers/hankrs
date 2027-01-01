use ndarray::{Array, ArrayRef, ArrayRef1, Axis, Dim, DimAdd, Dimension, RemoveAxis};
use ndarray_interp::interp1d::{Interp1DBuilder, cubic_spline::CubicSpline};

/// Interpolates a real `f64` N-dimensional array along `axis` from `x0` onto `x` using a cubic spline.
///
/// Note: when `axis != Axis(0)`, the returned array has its axes swapped back in place (non-standard
/// strides) to avoid an intermediate copy; callers needing standard C-contiguous layout can call
/// `.as_standard_layout().into_owned()`.
pub(crate) fn spline_f64<D>(
    x0: &ArrayRef1<f64>,
    y0: &ArrayRef<f64, D>,
    x: &ArrayRef1<f64>,
    axis: Axis,
) -> Array<f64, D>
where
    D: Dimension + RemoveAxis,
    Dim<[usize; 1]>: DimAdd<<D as Dimension>::Smaller>,
{
    let mut y0 = y0.view();
    if axis != Axis(0) {
        y0.swap_axes(axis.index(), 0);
    }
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
        result.swap_axes(0, axis.index());
    }
    result
}
