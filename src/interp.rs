use ndarray::{Array, ArrayRef, ArrayRef1, Axis, Dim, DimAdd, Dimension, IxDyn, RemoveAxis};
use ndarray_interp::interp1d::{Interp1DBuilder, cubic_spline::CubicSpline};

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

/// Interpolates a real `f64` N-dimensional array along `axis` from `x0` onto `x` using a cubic spline.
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
