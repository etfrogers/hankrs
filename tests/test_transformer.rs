#![allow(clippy::used_underscore_binding)]
mod utils;

use amos_bessel_rs::bessel_k;
use approx::assert_relative_eq;
use hankrs::{HankelTransform, TransformType};
#[cfg(test)]
use ndarray::Zip;
use ndarray::{Array, Array1, Array2, ArrayRef, ArrayRef1, Axis, Dim, Dimension, Ix1};
use ndarray_stats::{DeviationExt, QuantileExt};
use num_complex::Complex64;
use num_traits::pow::Pow;
use rand::random;
use rstest::{fixture, rstest};
use rstest_reuse::{apply, template};
use std::{f64::consts::PI, fmt::Debug, mem::MaybeUninit, sync::LazyLock};
use utils::{
    assert_relative_eq_with_end_points, generalised_jinc, generalised_top_hat, outer,
    outer_complex, radius,
};

use crate::utils::assert_arrays_equal;

static TRANSFORMERS: LazyLock<[HankelTransform; 5]> = LazyLock::new(|| {
    [
        HankelTransform::new_from_r_grid(0, radius()).unwrap(),
        HankelTransform::new_from_r_grid(1, radius()).unwrap(),
        HankelTransform::new_from_r_grid(2, radius()).unwrap(),
        HankelTransform::new_from_r_grid(3, radius()).unwrap(),
        HankelTransform::new_from_r_grid(4, radius()).unwrap(),
    ]
});

static TRANSFORMERS_K: LazyLock<[HankelTransform; 5]> = LazyLock::new(|| {
    let k_grid = radius().mapv(|r| r / 10.0);
    [
        HankelTransform::new_from_k_grid(0, k_grid.clone()).unwrap(),
        HankelTransform::new_from_k_grid(1, k_grid.clone()).unwrap(),
        HankelTransform::new_from_k_grid(2, k_grid.clone()).unwrap(),
        HankelTransform::new_from_k_grid(3, k_grid.clone()).unwrap(),
        HankelTransform::new_from_k_grid(4, k_grid).unwrap(),
    ]
});

fn random_array_like<D: Dimension>(v: &ArrayRef<f64, D>) -> Array<f64, D> {
    random_array(v.raw_dim())
}

fn random_array<D: Dimension>(shape: D) -> Array<f64, D> {
    Array::uninit(shape).map(|_: &MaybeUninit<f64>| random::<f64>() * 10.0)
}

#[derive(Clone)]
struct Shape<'a> {
    name: String,
    f: &'a dyn Fn(f64) -> f64,
}

impl Debug for Shape<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Shape").field("name", &self.name).finish()
    }
}

impl<'a> Shape<'a> {
    fn new(name: &str, f: &'a (impl Fn(f64) -> f64 + 'static)) -> Self {
        Self {
            name: name.to_string(),
            f,
        }
    }
}

#[template]
#[rstest]
#[case(Shape::new("zeros", &|_| 0.0,))]
#[case(Shape::new("e^(-r^2)", &|r: f64| (-r.pow(2.0_f64)).exp(),))]
#[case(Shape::new("r",  &|r: f64| r ))]
#[case(Shape::new("r^2",  &|r: f64|  r.pow(2.0) ))]
#[case(Shape::new("1/(sqrt(r^2 + 0.1^2))",
                  &|r: f64|  1.0 / (r.pow(2.0_f64)+0.1.pow(2.0_f64)).sqrt() ))]
fn smooth_shapes(#[case] shape: Shape) {}

#[fixture]
#[once]
fn transformer_zero_order(radius: Array1<f64>) -> HankelTransform {
    let order = 0;
    HankelTransform::new_from_r_grid(order, radius).unwrap()
}

#[rstest]
fn test_getters(transformer_zero_order: &HankelTransform) {
    assert_relative_eq!(transformer_zero_order.max_radius(), 3.0);
    assert_eq!(transformer_zero_order.n_points(), 1024);
    assert_relative_eq!(
        transformer_zero_order.max_kr(),
        transformer_zero_order.max_frequency() * 2.0 * PI
    );
}

#[rstest]
fn test_transform_types_on_constructors() {
    let r = ndarray::Array1::linspace(0.1, 10.0, 64);
    let k = ndarray::Array1::linspace(0.1, 10.0, 64);

    assert_eq!(
        HankelTransform::new(0, 10.0, 64).unwrap().transform_type(),
        TransformType::Polar
    );
    assert_eq!(
        HankelTransform::new_from_r_grid(0, r.clone())
            .unwrap()
            .transform_type(),
        TransformType::Polar
    );
    assert_eq!(
        HankelTransform::new_from_k_grid(0, k.clone())
            .unwrap()
            .transform_type(),
        TransformType::Polar
    );

    assert_eq!(
        HankelTransform::new_spherical(0, 10.0, 64)
            .unwrap()
            .transform_type(),
        TransformType::Spherical
    );
    assert_eq!(
        HankelTransform::new_spherical_from_r_grid(0, r)
            .unwrap()
            .transform_type(),
        TransformType::Spherical
    );
    assert_eq!(
        HankelTransform::new_spherical_from_k_grid(0, k)
            .unwrap()
            .transform_type(),
        TransformType::Spherical
    );
}

#[rstest]
fn test_transform_type_display_and_to_string() {
    assert_eq!(TransformType::Polar.as_str(), "polar");
    assert_eq!(TransformType::Polar.to_string(), "polar");
    assert_eq!(format!("{}", TransformType::Polar), "polar");
    assert_eq!(format!("{:?}", TransformType::Polar), "Polar");

    assert_eq!(TransformType::Spherical.as_str(), "spherical");
    assert_eq!(TransformType::Spherical.to_string(), "spherical");
    assert_eq!(format!("{}", TransformType::Spherical), "spherical");
    assert_eq!(format!("{:?}", TransformType::Spherical), "Spherical");
}

#[rstest]
fn test_errors(radius: Array1<f64>) {
    let fun = random_array_like(&radius);

    let transformer = HankelTransform::new(0, 3.0, 256).unwrap();
    assert_eq!(transformer.transform_type(), TransformType::Polar);

    assert!(transformer.to_original_r(&fun).is_err());
    assert!(transformer.to_original_k(&fun).is_err());
    assert!(transformer.to_original_r_nd(&fun, Axis(0)).is_err());
    assert!(transformer.to_original_k_nd(&fun, Axis(0)).is_err());
    assert!(transformer.to_transform_r_nd(&fun, Axis(0)).is_err());
    assert!(transformer.to_transform_k_nd(&fun, Axis(0)).is_err());

    let transformer = HankelTransform::new_from_r_grid(0, radius.clone()).unwrap();
    assert!(transformer.to_original_r(&fun).is_ok());
    assert!(transformer.to_original_k(&fun).is_err());
    assert!(transformer.to_original_r_nd(&fun, Axis(0)).is_ok());
    assert!(transformer.to_original_k_nd(&fun, Axis(0)).is_err());
    assert!(transformer.to_transform_r_nd(&fun, Axis(0)).is_ok());
    assert!(transformer.to_transform_k_nd(&fun, Axis(0)).is_err());

    let transformer = HankelTransform::new_from_k_grid(0, radius).unwrap();
    assert!(transformer.to_original_r(&fun).is_err());
    assert!(transformer.to_original_k(&fun).is_ok());
    assert!(transformer.to_original_r_nd(&fun, Axis(0)).is_err());
    assert!(transformer.to_original_k_nd(&fun, Axis(0)).is_ok());
    assert!(transformer.to_transform_r_nd(&fun, Axis(0)).is_err());
    assert!(transformer.to_transform_k_nd(&fun, Axis(0)).is_ok());
}

#[rstest]
fn test_round_trip(transformer_zero_order: &HankelTransform) {
    let fun = random_array_like(&transformer_zero_order.radius());
    let ht = transformer_zero_order.qdht(&fun, Axis(0));
    let reconstructed = transformer_zero_order.iqdht(&ht, Axis(0));
    assert_relative_eq!(
        fun.as_slice().unwrap(),
        reconstructed.as_slice().unwrap(),
        max_relative = -1.0,
        epsilon = 1e-9
    );
}

// -------------------
// Test Interpolations
// -------------------
#[apply(smooth_shapes)]
#[rstest]
#[trace]
fn test_round_trip_r_interpolation(
    shape: Shape,
    radius: Array1<f64>,
    #[values(0, 1, 2, 3, 4)] order_ind: usize,
) {
    let transformer = &TRANSFORMERS[order_ind];
    // the function must be smoothish for interpolation
    // to work. Random every point doesn't work
    let fun = radius.mapv_into(shape.f);
    let transform_func = transformer.to_transform_r(&fun).unwrap();
    let reconstructed_func = transformer.to_original_r(&transform_func).unwrap();
    assert_relative_eq_with_end_points(&reconstructed_func, &fun, 1e-4, 1e-3, 0.0, 2e-5);
}

#[apply(smooth_shapes)]
#[rstest]
#[trace]
fn test_round_trip_k_interpolation(
    shape: Shape,
    radius: Array1<f64>,
    #[values(0, 1, 2, 3, 4)] order: i32,
) {
    // the function must be smoothish for interpolation
    // to work. Random every point doesn't work
    let transformer = &TRANSFORMERS_K[usize::try_from(order).unwrap()];

    let fun = radius.mapv_into(shape.f);
    let transform_func = transformer.to_transform_k(&fun).unwrap();
    let reconstructed_func = transformer.to_original_k(&transform_func).unwrap();
    assert_relative_eq_with_end_points(&reconstructed_func, &fun, 1e-4, 1e-3, 0.0, 2e-7);
}

#[apply(smooth_shapes)]
#[rstest]
fn test_round_trip_with_interpolation(
    shape: Shape,
    radius: Array1<f64>,
    #[values(0, 1, 2, 3, 4)] order_ind: usize,
) {
    let transformer = &TRANSFORMERS[order_ind]; // the function must be smoothish for interpolation
    // to work. Random every point doesn't work
    let fun = radius.mapv_into(shape.f);
    let fun_hr = transformer.to_transform_r(&fun).unwrap();
    let ht = transformer.qdht(&fun_hr, Axis(0));
    let reconstructed_hr = transformer.iqdht(&ht, Axis(0));
    let reconstructed = transformer.to_original_r(&reconstructed_hr).unwrap();

    let a_tol_end = 1e-3;
    let mut r_tol_body = 2e-4;
    let mut a_tol_body = -1.;
    let mut r_tol_end = -1.;
    if shape.name == "1/(sqrt(r^2 + 0.1^2))" {
        r_tol_end = 3e-2;
        r_tol_body = 2e-3;
    }
    if shape.name == "r^2" {
        r_tol_body = -1.0;
        a_tol_body = 2e-4;
    }
    assert_relative_eq_with_end_points(
        &fun,
        &reconstructed,
        r_tol_body,
        r_tol_end,
        a_tol_body,
        a_tol_end,
    );
}

#[rstest]
fn test_original_rk_grid() {
    let r_1d = Array1::linspace(0.0, 1.0, 10);
    let k_1d = r_1d.clone();
    let transformer = HankelTransform::new(0, 1., 10).unwrap();
    assert!(transformer.original_radial_grid().is_none());
    assert!(transformer.original_k_grid().is_none());

    let transformer_r = HankelTransform::new_from_r_grid(0, r_1d).unwrap();
    // no error
    assert!(transformer_r.original_radial_grid().is_some());
    assert!(transformer_r.original_k_grid().is_none());

    let transformer_k = HankelTransform::new_from_k_grid(0, k_1d).unwrap();
    // no error
    assert!(transformer_k.original_k_grid().is_some());
    assert!(transformer_k.original_radial_grid().is_none());
}

// ---------------
// Test Invariants
// ---------------
#[apply(smooth_shapes)]
#[case(Shape::new("random", &|_| random::<f64>()*10.0))]
#[rstest]
fn test_parsevals_theorem(
    shape: Shape,
    radius: Array1<f64>,
    #[values(0, 1, 2, 3, 4)] order_ind: usize,
) {
    let transformer = &TRANSFORMERS[order_ind];
    // As per equation 11 of Guizar-Sicairos, the UNSCALED transform is unitary,
    // i.e. if we pass in the unscaled fr (=Fr), the unscaled fv (=Fv)should have the
    // same sum of abs val^2. Here the unscaled transform is simply given by
    // ht = transformer.T @ func
    let fun = radius.mapv(shape.f); // shape.f, nil, &t.radius)
    let intensity_before = fun.mapv(intensity);
    let energy_before = intensity_before.sum();
    let ht = &transformer.transform_matrix() * fun;
    let intensity_after = ht.mapv(intensity);
    let energy_after = intensity_after.sum();
    assert_relative_eq!(energy_before, energy_after, max_relative = 1e-10);
}

fn intensity(v: f64) -> f64 {
    v.abs().powf(2.0)
}

type TransformFunc = dyn Fn(&ArrayRef1<f64>, f64, i32) -> Array1<f64>;

#[rstest]
#[case("Jinc", &generalised_jinc)]
#[case("Top Hat", &generalised_top_hat)]
fn test_energy_conservation(
    #[case] _shape_name: &str,
    #[case] func: &TransformFunc,
    #[values(0, 1, 2, 3, 4)] order: i32,
) {
    let integrate_over_r = |r: &ArrayRef1<f64>, y| -> f64 {
        let integrand: Array1<f64> = 2.0 * PI * r * y;
        (0..(r.len() - 1))
            .map(|i| (r[i + 1] - r[i]) * (integrand[i + 1] + integrand[i]) / 2.0)
            .sum()
    };

    let transformer = HankelTransform::new(order, 10.0, 1024).unwrap();
    let fun = func(&transformer.radius(), 0.5, order);

    let intensity_before = fun.mapv(intensity);
    let energy_before = integrate_over_r(&transformer.radius(), intensity_before);

    let ht = transformer.qdht(&fun, Axis(0));
    let intensity_after = ht.mapv(intensity);
    let energy_after = integrate_over_r(&transformer.frequency(), intensity_after);

    assert_relative_eq!(energy_before, energy_after, epsilon = 0.006);
}

// -------------------
// Test known HT pairs
// -------------------

#[rstest]
fn test_jinc(#[values(1.0, 0.7, 0.1)] a: f64, #[values(0, 1, 2, 3, 4)] order_ind: usize) {
    let transformer = &TRANSFORMERS[order_ind];
    // let transformer = HankelTransform::new_from_r_grid(order, radius).unwrap();
    let order = transformer.order();
    let f = generalised_jinc(&transformer.radius(), a, order);
    let expected_ht = generalised_top_hat(&transformer.frequency(), a, order);
    let actual_ht = transformer.qdht(&f, Axis(0));
    let err = expected_ht.mean_abs_err(&actual_ht).unwrap();
    assert!(err < 1e-3);
}

#[rstest]
fn test_top_hat(#[values(1.0, 1.5, 0.1)] a: f64, #[values(0, 1, 2, 3, 4)] order_ind: usize) {
    let transformer = &TRANSFORMERS[order_ind];
    let order = transformer.order();
    let f = generalised_top_hat(&transformer.radius(), a, order);
    let expected_ht = generalised_jinc(&transformer.frequency(), a, order);
    let actual_ht = transformer.qdht(&f.into_dyn(), Axis(0));
    let err = expected_ht
        .mean_abs_err(&actual_ht.into_dimensionality::<Ix1>().unwrap())
        .unwrap();
    assert!(err < 1e-3);
}

#[rstest]
fn test_gaussian(transformer_zero_order: &HankelTransform, #[values(2.0, 5.0, 10.0)] a: f64) {
    // Note the definition in Guizar-Sicairos varies by 2*pi in
    // both scaling of the argument (so use kr rather than v) and
    // scaling of the magnitude.
    let a2 = a.powi(2);
    let f = transformer_zero_order
        .radius()
        .mapv(|r| (-a2 * r.powi(2)).exp());
    let expected_ht = transformer_zero_order
        .kr()
        .mapv(|k| 2.0 * PI * (1.0 / (2.0 * a2)) * (-(k.powi(2) / (4.0 * a2))).exp());
    let actual_ht = transformer_zero_order.qdht(&f.into_dyn(), Axis(0));
    assert_arrays_equal(&expected_ht, &actual_ht, 1e-9, 0.0);
}

#[rstest]
fn test_gaussian_complex(
    transformer_zero_order: &HankelTransform,
    #[values(2.0, 5.0, 10.0)] a: f64,
) {
    // Note the definition in Guizar-Sicairos varies by 2*pi in
    // both scaling of the argument (so use kr rather than v) and
    // scaling of the magnitude.

    let a2 = a.powi(2);
    let f = transformer_zero_order
        .radius()
        .mapv(|r| Complex64::new((-a2 * r.powi(2)).exp(), 0.0));
    let expected_ht = transformer_zero_order
        .kr()
        .mapv(|k| 2.0 * PI * (1.0 / (2.0 * a2)) * (-(k.powi(2) / (4.0 * a2))).exp());
    let actual_ht = transformer_zero_order.qdht(&f.into_dyn(), Axis(0));
    assert_arrays_equal(&expected_ht, &actual_ht.map(|c| c.re), 1e-9, 0.0);
    let n = transformer_zero_order.n_points();
    assert_arrays_equal(&vec![0.0; n], &actual_ht.map(|c| c.im), 1e-9, 0.0);
}

#[rstest]
fn test_inverse_gaussian(
    transformer_zero_order: &HankelTransform,
    #[values(2.0, 5.0, 10.0)] a: f64,
) {
    // Note the definition in Guizar-Sicairos varies by 2*pi in
    // both scaling of the argument (so use kr rather than v) and
    // scaling of the magnitude.

    let a2 = a.powi(2);
    let expected_f = transformer_zero_order
        .radius()
        .mapv(|r| (-a2 * r.powi(2)).exp());
    let ht = transformer_zero_order
        .kr()
        .mapv(|k| 2.0 * PI * (1.0 / (2.0 * a2)) * (-(k.powi(2) / (4.0 * a2))).exp());
    let actual_f = transformer_zero_order.iqdht(&ht.into_dyn(), Axis(0));
    assert_arrays_equal(&actual_f, &expected_f, 1e-9, 0.0);
}

#[rstest]
fn test_gaussian_2d(#[values(0, 1)] axis: usize, transformer_zero_order: &HankelTransform) {
    // Note the definition in Guizar-Sicairos varies by 2*pi in
    // both scaling of the argument (so use kr rather than v) and
    // scaling of the magnitude.
    let a = Array1::linspace(2.0, 10.0, 50);
    let mut dims_a = Array1::ones(2);
    dims_a[1 - axis] = a.len();
    let mut dims_r = Array1::ones(2);
    dims_r[axis] = transformer_zero_order.radius().len();
    let a_reshaped = a.to_shape(dims_a.as_slice().unwrap()).unwrap();
    let r = transformer_zero_order.radius();
    let r_reshaped = r.to_shape(dims_r.as_slice().unwrap()).unwrap();
    let kr = transformer_zero_order.kr();
    let kr_reshaped = kr.to_shape(dims_r.as_slice().unwrap()).unwrap();
    let f = (-a_reshaped.powi(2) * r_reshaped.powi(2)).exp();
    let expected_ht = 2.0
        * PI
        * (1.0 / (2.0 * a_reshaped.powi(2)))
        * (-kr_reshaped.powi(2) / (4.0 * a_reshaped.powi(2))).exp();
    let actual_ht = transformer_zero_order.qdht(&f, Axis(axis));
    assert_arrays_equal(&expected_ht, &actual_ht, 1e-8, 1e-5);
}

#[rstest]
fn test_inverse_gaussian_2d(#[values(0, 1)] axis: usize, transformer_zero_order: &HankelTransform) {
    // Note the definition in Guizar-Sicairos varies by 2*pi in
    // both scaling of the argument (so use kr rather than v) and
    // scaling of the magnitude.
    let a = Array1::linspace(2.0, 10.0, 50);
    let mut dims_a = Array1::ones(2);
    dims_a[1 - axis] = a.len();
    let mut dims_r = Array1::ones(2);
    dims_r[axis] = transformer_zero_order.radius().len();
    let a_reshaped: ndarray::ArrayBase<ndarray::CowRepr<'_, f64>, _> =
        a.to_shape(dims_a.as_slice().unwrap()).unwrap();
    let r = transformer_zero_order.radius();
    let r_reshaped = r.to_shape(dims_r.as_slice().unwrap()).unwrap();
    let kr = transformer_zero_order.kr();
    let kr_reshaped = kr.to_shape(dims_r.as_slice().unwrap()).unwrap();
    let ht = 2.0
        * PI
        * (1.0 / (2.0 * a_reshaped.powi(2)))
        * (-kr_reshaped.powi(2) / (4.0 * a_reshaped.powi(2))).exp();
    let actual_f = transformer_zero_order.iqdht(&ht, Axis(axis));
    let expected_f = (-a_reshaped.powi(2) * r_reshaped.powi(2)).exp();
    assert_arrays_equal(&expected_f, &actual_f, 1e-8, 1e-5);
}

#[rstest]
fn test1_over_r2_plus_z2(#[values(2.0, 1.0, 0.1)] a: f64) {
    // Note the definition in Guizar-Sicairos varies by 2*pi in
    // both scaling of the argument (so use kr rather than v) and
    // scaling of the magnitude.
    let transformer = HankelTransform::new(0, 50.0, 1024).unwrap();
    let f = transformer.radius().mapv(|r| 1.0 / (r.powi(2) + a.powi(2)));
    let expected_ht = transformer
        .kr()
        .mapv(|k| 2.0 * PI * bessel_k(0, a * k).unwrap());
    let actual_ht = transformer.qdht(&f, Axis(0));

    // These tolerances are pretty loose, but there seems to be large
    // error here
    assert_arrays_equal(&actual_ht, &expected_ht, 0.01, 0.1);
    let err = expected_ht.mean_abs_err(&actual_ht).unwrap();
    assert!(err < 4e-3);
}

fn sinc(x: f64) -> f64 {
    x.sin() / x
}

#[rstest]
fn test_sinc(#[values(1, 4)] p: i32) {
    /*Tests from figure 1 of
      *"Computation of quasi-discrete Hankel transforms of the integer
      order for propagating optical wave fields"*
      Manuel Guizar-Sicairos and Julio C. Guitierrez-Vega
      J. Opt. Soc. Am. A **21** (1) 53-58 (2004)
    */
    let transformer = HankelTransform::new(p, 3.0, 256).unwrap();

    let frequency = transformer.frequency();
    let gamma = 5.0;
    let fun = transformer.radius().mapv(|r| sinc(2.0 * PI * gamma * r));

    let pf = f64::from(p);
    let expected_ht = frequency.mapv(|v| {
        let norm_gamma_v = (gamma.powi(2) - v.powi(2)).sqrt();
        let norm_v_gamma = (v.powi(2) - gamma.powi(2)).sqrt();

        if v < gamma {
            (v.powf(pf) * (pf * PI / 2.0).cos())
                / (2.0 * PI * gamma * norm_gamma_v * (gamma + norm_gamma_v).powf(pf))
        } else {
            (pf * (gamma / v).asin()).sin() / (2.0 * PI * gamma * norm_v_gamma)
        }
    });
    let ht = transformer.qdht(&fun, Axis(0));
    let max_ht = ht.max().unwrap();
    // use the same error measure as the paper
    let dynamical_error = 20.0 * ((&expected_ht - &ht).abs() / *max_ht).log10();

    dynamical_error.iter().zip(frequency).for_each(|(de, v)| {
        // threshold is lower for areas not close to gamma
        let threshold = if *v > gamma * 1.25 || *v < gamma * 0.75 {
            -35.0
        } else {
            -10.0
        };
        assert!(*de < threshold);
    });
}

#[rstest]
fn test_debug_impl() {
    let transformer = HankelTransform::new(1, 3.0, 256).unwrap();
    let debug_str = format!("{transformer:?}");
    assert_ne!(debug_str, "");
}

/*
fn _plot_stuff(x: &ArrayRef1<f64>, y1: &ArrayRef1<f64>, y2: &ArrayRef1<f64>, p: i32) {
    let out_file_name = format!("graph{p}.png");
    use plotters::prelude::*;
    let root = BitMapBackend::new(&out_file_name, (1024, 768)).into_drawing_area();
    root.fill(&WHITE).unwrap();

    let mut chart = ChartBuilder::on(&root)
        .x_label_area_size(35)
        .y_label_area_size(40)
        .right_y_label_area_size(40)
        .margin(5)
        .caption("Dual Y-Axis Example", ("sans-serif", 50.0).into_font())
        .build_cartesian_2d(
            0.0..(*x.max().unwrap()),
            (*y1.min().unwrap())..(*y1.max().unwrap() / 1.0),
        )
        .unwrap();

    chart
        .configure_mesh()
        .disable_x_mesh()
        .disable_y_mesh()
        // .y_label_formatter(&|x| format!("{:e}", x))
        .draw()
        .unwrap();

    chart
        .draw_series(LineSeries::new(
            x.clone().into_iter().zip(y1.clone().into_iter()),
            &BLUE,
        ))
        .unwrap()
        .label("y1")
        .legend(|(x, y)| PathElement::new(vec![(x, y), (x + 20, y)], BLUE));

    chart
        .draw_series(LineSeries::new(
            x.clone().into_iter().zip(y2.clone().into_iter()),
            &RED,
        ))
        .unwrap()
        .label("y2")
        .legend(|(x, y)| PathElement::new(vec![(x, y), (x + 20, y)], RED));

    chart
        .configure_series_labels()
        .background_style(RGBColor(128, 128, 128))
        .draw()
        .unwrap();

    // To avoid the IO failure being ignored silently, we manually call the present function
    root.present().expect("Unable to write result to file, please make sure 'plotters-doc-data' dir exists under current dir");
    println!("Result has been saved to {}", out_file_name);
}
*/
// ------------------------
// End Known Transform pairs
// ------------------------

#[rstest]
fn test_round_trip_2d(
    #[values(0, 1)] axis: usize,
    #[values(1, 100, 27)] two_d_size: usize,
    #[values(0, 1, 2, 3, 4)] order_ind: usize,
) {
    let transformer = &TRANSFORMERS[order_ind];

    let mut dims = [two_d_size, two_d_size];
    dims[axis] = transformer.radius().len();
    let func = random_array(Dim(dims));
    let ht = transformer.qdht(&func, Axis(axis));
    let reconstructed = transformer.iqdht(&ht, Axis(axis));
    assert_arrays_equal(&func, &reconstructed, 1e-8, 1e-8);
}

#[rstest]
fn test_round_trip_3d(
    #[values(0, 1)] axis: usize,
    #[values(1, 100, 27)] two_d_size: usize,
    #[values(0, 1, 2, 3, 4)] order_ind: usize,
) {
    let transformer = &TRANSFORMERS[order_ind];
    let mut dims = [two_d_size, two_d_size, two_d_size];
    dims[axis] = transformer.radius().len();
    let func = random_array(Dim(dims));
    let ht = transformer.qdht(&func, Axis(axis));
    let reconstructed = transformer.iqdht(&ht, Axis(axis));
    assert_arrays_equal(&func, &reconstructed, 1e-8, 1e-8);
}

#[rstest]
fn test_round_trip_2d_complex(
    #[values(0, 1)] axis: usize,
    #[values(1, 100, 27)] two_d_size: usize,
    #[values(0, 1, 2, 3, 4)] order_ind: usize,
) {
    let transformer = &TRANSFORMERS[order_ind];

    let mut dims = [two_d_size, two_d_size];
    dims[axis] = transformer.radius().len();
    let re = random_array(Dim(dims));
    let im = random_array(Dim(dims));
    let func = Zip::from(&re)
        .and(&im)
        .map_collect(|&r, &i| Complex64::new(r, i));

    let ht = transformer.qdht(&func, Axis(axis));
    let reconstructed = transformer.iqdht(&ht, Axis(axis));

    assert_arrays_equal(
        &func.mapv(|c| c.re),
        &reconstructed.mapv(|c| c.re),
        1e-8,
        1e-8,
    );
    assert_arrays_equal(
        &func.mapv(|c| c.im),
        &reconstructed.mapv(|c| c.im),
        1e-8,
        1e-8,
    );
}

#[rstest]
fn test_2d_vs_1d_consistency_complex(
    #[values(0, 1)] axis: usize,
    #[values(0, 1, 2)] order_ind: usize,
) {
    let transformer = &TRANSFORMERS[order_ind];
    let mut dims = [16, 16];
    dims[axis] = transformer.radius().len();
    let re = random_array(Dim(dims));
    let im = random_array(Dim(dims));
    let func_2d = Zip::from(&re)
        .and(&im)
        .map_collect(|&r, &i| Complex64::new(r, i));

    // 2D fast path
    let ht_2d = transformer.qdht(&func_2d, Axis(axis));
    let iht_2d = transformer.iqdht(&func_2d, Axis(axis));

    // 1D line-by-line reference
    let mut expected_ht = Array2::<Complex64>::zeros(func_2d.raw_dim());
    let mut expected_iht = Array2::<Complex64>::zeros(func_2d.raw_dim());
    for (line_in, mut line_out) in func_2d
        .lanes(Axis(axis))
        .into_iter()
        .zip(expected_ht.lanes_mut(Axis(axis)))
    {
        line_out.assign(&transformer.qdht(&line_in.to_owned(), Axis(0)));
    }
    for (line_in, mut line_out) in func_2d
        .lanes(Axis(axis))
        .into_iter()
        .zip(expected_iht.lanes_mut(Axis(axis)))
    {
        line_out.assign(&transformer.iqdht(&line_in.to_owned(), Axis(0)));
    }

    assert_arrays_equal(
        &ht_2d.mapv(|c| c.re),
        &expected_ht.mapv(|c| c.re),
        1e-10,
        1e-10,
    );
    assert_arrays_equal(
        &ht_2d.mapv(|c| c.im),
        &expected_ht.mapv(|c| c.im),
        1e-10,
        1e-10,
    );
    assert_arrays_equal(
        &iht_2d.mapv(|c| c.re),
        &expected_iht.mapv(|c| c.re),
        1e-10,
        1e-10,
    );
    assert_arrays_equal(
        &iht_2d.mapv(|c| c.im),
        &expected_iht.mapv(|c| c.im),
        1e-10,
        1e-10,
    );
}

#[rstest]
fn test_round_trip_3d_complex(
    #[values(0, 1, 2)] axis: usize,
    #[values(1, 10)] size: usize,
    #[values(0, 1)] order_ind: usize,
) {
    let transformer = &TRANSFORMERS[order_ind];
    let mut dims = [size, size, size];
    dims[axis] = transformer.radius().len();
    let re = random_array(Dim(dims));
    let im = random_array(Dim(dims));
    let func = Zip::from(&re)
        .and(&im)
        .map_collect(|&r, &i| Complex64::new(r, i));
    let ht = transformer.qdht(&func, Axis(axis));
    let reconstructed = transformer.iqdht(&ht, Axis(axis));
    assert_arrays_equal(
        &func.mapv(|c| c.re),
        &reconstructed.mapv(|c| c.re),
        1e-8,
        1e-8,
    );
    assert_arrays_equal(
        &func.mapv(|c| c.im),
        &reconstructed.mapv(|c| c.im),
        1e-8,
        1e-8,
    );
}

#[rstest]
fn test_matrix_getters(#[values(0, 1, 2, 3, 4)] order_ind: usize) {
    let transformer = &TRANSFORMERS[order_ind];
    let n = transformer.n_points();

    // 1. Dimensions
    let t = transformer.transform_matrix();
    assert_eq!(t.dim(), (n, n));

    let m_qdht = transformer.qdht_matrix();
    assert_eq!(m_qdht.dim(), (n, n));

    let m_iqdht = transformer.iqdht_matrix();
    assert_eq!(m_iqdht.dim(), (n, n));

    let scale = transformer.iqdht_scale();
    assert!(scale > 0.0);

    // 2. Mathematical relation: M_iqdht = scale * M_qdht
    let expected_m_iqdht = &m_qdht * scale;
    assert_arrays_equal(m_iqdht.iter(), expected_m_iqdht.iter(), 1e-14, 1e-14);

    // 3. Mathematical relation: scale = (v_max / r_max)^2
    let expected_scale = (transformer.max_frequency() / transformer.max_radius()).powi(2);
    assert_relative_eq!(scale, expected_scale, max_relative = 1e-12);

    // 4. Matrix multiplication vs transform API equivalence:
    // qdht_matrix.dot(&f) == transformer.qdht(&f, Axis(0))
    let f = random_array(Dim(n));
    let qdht_from_matrix = m_qdht.dot(&f);
    let qdht_from_transformer = transformer.qdht(&f, Axis(0));
    assert_arrays_equal(
        qdht_from_matrix.iter(),
        qdht_from_transformer.iter(),
        1e-12,
        1e-12,
    );

    // iqdht_matrix.dot(&F) == transformer.iqdht(&F, Axis(0))
    let iqdht_from_matrix = m_iqdht.dot(&qdht_from_transformer);
    let iqdht_from_transformer = transformer.iqdht(&qdht_from_transformer, Axis(0));
    assert_arrays_equal(
        iqdht_from_matrix.iter(),
        iqdht_from_transformer.iter(),
        1e-12,
        1e-12,
    );
}

#[rstest]
fn test_r_creation_equivalence(
    #[values(10, 100, 512, 1024)] n_points: usize,
    #[values(0.1, 10.0, 20.0, 1e6)] max_radius: f64,
) {
    let transformer1 = HankelTransform::new(0, max_radius, n_points).unwrap();
    let r = Array1::linspace(0.0, max_radius, n_points);
    let transformer2 = HankelTransform::new_from_r_grid(0, r).unwrap();

    assert_relative_eq!(
        transformer1,
        transformer2,
        max_relative = 1e-8,
        epsilon = 1e-8
    );
}

#[apply(smooth_shapes)]
#[rstest]
fn test_round_trip_r_interpolation_2d(
    shape: Shape,
    radius: Array1<f64>,
    #[values(0, 1, 2, 3, 4)] order_ind: usize,
    #[values(0, 1)] axis: usize,
) {
    let transformer = &TRANSFORMERS[order_ind];

    // the function must be smoothish for interpolation
    // to work. Random every point doesn't work
    let amplitude = &random_array(Dim(10));
    let func_1d = &radius.mapv(shape.f);
    let func = if axis == 0 {
        outer(func_1d, amplitude)
    } else {
        outer(amplitude, func_1d)
    };
    let transform_func = transformer.to_transform_r_nd(&func, Axis(axis)).unwrap();
    let reconstructed_func = transformer
        .to_original_r_nd(&transform_func, Axis(axis))
        .unwrap();
    assert_arrays_equal(&func, &reconstructed_func, 1e-8, 1e-4);
}

#[apply(smooth_shapes)]
#[rstest]
fn test_round_trip_r_interpolation_2d_complex(
    shape: Shape,
    radius: Array1<f64>,
    #[values(0, 1, 2, 3, 4)] order_ind: usize,
    #[values(0, 1)] axis: usize,
) {
    let transformer = &TRANSFORMERS[order_ind];

    // the function must be smoothish for interpolation
    // to work. Random every point doesn't work
    let amplitude = &random_array(Dim(10)).mapv(|v| Complex64::new(v, 0.0));
    let func_1d = &radius.mapv(shape.f).mapv(|v| Complex64::new(v, v));
    let func = if axis == 0 {
        outer_complex(func_1d, amplitude)
    } else {
        outer_complex(amplitude, func_1d)
    };
    let transform_func = transformer.to_transform_r_nd(&func, Axis(axis)).unwrap();
    let reconstructed_func = transformer
        .to_original_r_nd(&transform_func, Axis(axis))
        .unwrap();
    assert_arrays_equal(
        &func.mapv(|v| v.re),
        &reconstructed_func.mapv(|v| v.re),
        1e-8,
        1e-4,
    );
    assert_arrays_equal(
        &func.mapv(|v| v.im),
        &reconstructed_func.mapv(|v| v.im),
        1e-8,
        1e-4,
    );
}

#[apply(smooth_shapes)]
#[rstest]
fn test_round_trip_k_interpolation_2d(
    shape: Shape,
    #[values(0, 1, 2, 3, 4)] order: i32,
    #[values(0, 1)] axis: usize,
) {
    let transformer = &TRANSFORMERS_K[usize::try_from(order).unwrap()];
    let k_grid = transformer.original_k_grid().unwrap();

    // the function must be smoothish for interpolation
    // to work. Random every point doesn't work
    let amplitude = &random_array(Dim(10));
    let func_1d = &k_grid.mapv(shape.f);
    let func = if axis == 0 {
        outer(func_1d, amplitude)
    } else {
        outer(amplitude, func_1d)
    };
    let transform_func = transformer.to_transform_k_nd(&func, Axis(axis)).unwrap();
    let reconstructed_func = transformer
        .to_original_k_nd(&transform_func, Axis(axis))
        .unwrap();
    assert_arrays_equal(&func, &reconstructed_func, 1e-8, 1e-4);
}

#[rstest]
fn test_jinc2d(
    #[values(1.0, 0.7, 0.1)] a: f64,
    #[values(0, 1)] axis: usize,
    #[values(1, 100, 27)] two_d_size: usize,
    #[values(0, 1, 2, 3, 4)] order_ind: usize,
) {
    let transformer = &TRANSFORMERS[order_ind];
    let f = &generalised_jinc(&transformer.radius(), a, transformer.order());
    // using a range up to 2.0 to make error magnitude the same as 1D case.
    let second_axis = &Array1::linspace(0.0, 2.0, two_d_size);
    let expected_ht = generalised_top_hat(&transformer.frequency(), a, transformer.order());
    let (f_array, expected_ht_array) = if axis == 0 {
        (outer(f, second_axis), outer(&expected_ht, second_axis))
    } else {
        (outer(second_axis, f), outer(second_axis, &expected_ht))
    };
    let actual_ht = transformer.qdht(&f_array, Axis(axis));
    let error = (expected_ht_array).mean_abs_err(&actual_ht).unwrap();
    assert!(error < 1e-3, "Error was {error}");
}

// test spherical Hankel transform
#[rstest]
fn test_spherical() {
    let r = Array1::<f64>::linspace(0.0, 10.0, 100);
    let function = r.mapv(|r| (-(r * r) / 2.0).exp());
    let analytical_laplacian = r.mapv(|r| (-(r * r) / 2.0).exp() * (r * r - 3.0));

    let transformer = HankelTransform::new_spherical_from_r_grid(0, r).unwrap();
    assert_eq!(transformer.transform_type(), TransformType::Spherical);
    let resampled_r = transformer.to_transform_r(&function).unwrap();
    let laplacian = transformer.qdht(&resampled_r, Axis(0));
    let laplacian = -laplacian * transformer.kr().mapv(|kr| kr * kr);
    let laplacian = transformer.iqdht(&laplacian, Axis(0));
    let resmampled_laplacian = transformer.to_original_r(&laplacian).unwrap();

    assert_relative_eq!(
        analytical_laplacian,
        resmampled_laplacian,
        max_relative = 0.1,
        epsilon = 0.001
    );
}

#[rstest]

fn test_spherical_gaussian(#[values(0.5, 1.0, 2.0)] a: f64) {
    let r_max = 20.0;
    let n_points = 250;

    let transformer = HankelTransform::new_spherical(0, r_max, n_points).unwrap();

    let function: Array1<f64> = transformer
        .radius()
        .iter()
        .map(|&r| (-a * r.powi(2)).exp())
        .collect();

    let kr = transformer.kr();

    let expected_transform: Array1<f64> = kr
        .iter()
        .map(|&k| {
            let prefactor = PI.sqrt() / (4.0 * a.powf(1.5));
            prefactor * (-(k.powi(2)) / (4.0 * a)).exp()
        })
        .collect();

    let actual_transform = transformer.qdht(&function, Axis(0));

    for (actual, expected) in actual_transform.iter().zip(expected_transform.iter()) {
        assert_relative_eq!(*actual, *expected, epsilon = 0.001, max_relative = 0.1);
    }
}

#[rstest]
fn test_top_hat_spherical(#[values(0.5, 1.0, 2.0)] mut a: f64) {
    let r_max = 20.0;
    let n_points = 1000;

    let transformer = HankelTransform::new_spherical(0, r_max, n_points).unwrap();

    // function = (transformer.r < a).astype(float)
    let function: Array1<f64> = transformer
        .radius()
        .iter()
        .map(|&r| if r < a { 1.0 } else { 0.0 })
        .collect();

    // actual_a_index = np.where(function > 0.5)[0][-1]
    // actual_a = transformer.r[actual_a_index]
    if let Some(actual_a_index) = function.iter().rposition(|&val| val > 0.5) {
        a = transformer.radius()[actual_a_index];
    }

    let kr = transformer.kr();

    // expected_transform = (np.sin(kr * a) - kr * a * np.cos(kr * a)) / kr**3
    let expected_transform: Vec<f64> = kr
        .iter()
        .map(|&k| {
            // Guarding against exactly 0.0 just in case, though roots usually aren't 0
            if k == 0.0 {
                a.powi(3) / 3.0
            } else {
                ((k * a).sin() - k * a * (k * a).cos()) / k.powi(3)
            }
        })
        .collect();

    let actual_transform = transformer.qdht(&function, Axis(0));

    for (actual, expected) in actual_transform.iter().zip(expected_transform.iter()) {
        assert_relative_eq!(*actual, *expected, epsilon = 0.05, max_relative = 0.1);
    }
}

#[test]
fn test_qdht_iqdht_into_overwrites_nan_f64() {
    let transformer = HankelTransform::new(0, 10.0, 64).unwrap();
    let r = transformer.radius();
    let f1d = r.mapv(|rad| (-rad * rad).exp());

    // 1D: pre-fill output buffers with NaN to ensure beta = 0.0 overwrites cleanly
    let mut fv1d = Array1::from_elem(f1d.raw_dim(), f64::NAN);
    let mut fr1d = Array1::from_elem(f1d.raw_dim(), f64::NAN);
    transformer.qdht_into(&f1d, Axis(0), &mut fv1d);
    transformer.iqdht_into(&fv1d, Axis(0), &mut fr1d);

    let expected_fv1d = transformer.qdht(&f1d, Axis(0));
    assert_arrays_equal(&expected_fv1d, &fv1d, 1e-12, 1e-12);
    assert_arrays_equal(&f1d, &fr1d, 1e-10, 1e-10);

    // 2D along both Axis(0) and Axis(1)
    let scale = Array1::linspace(0.5, 2.0, 7);
    for (axis, f2d) in [
        (Axis(0), outer(&f1d, &scale)),
        (Axis(1), outer(&scale, &f1d)),
    ] {
        let mut fv2d = Array2::from_elem(f2d.raw_dim(), f64::NAN);
        let mut fr2d = Array2::from_elem(f2d.raw_dim(), f64::NAN);
        transformer.qdht_into(&f2d, axis, &mut fv2d);
        transformer.iqdht_into(&fv2d, axis, &mut fr2d);

        let expected_fv2d = transformer.qdht(&f2d, axis);
        assert_arrays_equal(&expected_fv2d, &fv2d, 1e-12, 1e-12);
        assert_arrays_equal(&f2d, &fr2d, 1e-10, 1e-10);
    }
}

#[test]
fn test_qdht_iqdht_into_overwrites_nan_complex() {
    let transformer = HankelTransform::new(0, 10.0, 64).unwrap();
    let r = transformer.radius();
    let f1d = r.mapv(|rad| Complex64::new((-rad * rad).exp(), 0.5 * (-0.5 * rad * rad).exp()));
    let nan = Complex64::new(f64::NAN, f64::NAN);

    // 1D
    let mut fv1d = Array1::from_elem(f1d.raw_dim(), nan);
    let mut fr1d = Array1::from_elem(f1d.raw_dim(), nan);
    transformer.qdht_into(&f1d, Axis(0), &mut fv1d);
    transformer.iqdht_into(&fv1d, Axis(0), &mut fr1d);

    let expected_fv1d = transformer.qdht(&f1d, Axis(0));
    assert_arrays_equal(
        &expected_fv1d.mapv(|c| c.re),
        &fv1d.mapv(|c| c.re),
        1e-12,
        1e-12,
    );
    assert_arrays_equal(
        &expected_fv1d.mapv(|c| c.im),
        &fv1d.mapv(|c| c.im),
        1e-12,
        1e-12,
    );
    assert_arrays_equal(&f1d.mapv(|c| c.re), &fr1d.mapv(|c| c.re), 1e-10, 1e-10);
    assert_arrays_equal(&f1d.mapv(|c| c.im), &fr1d.mapv(|c| c.im), 1e-10, 1e-10);

    // 2D along both Axis(0) and Axis(1)
    let scale = Array1::linspace(0.5, 2.0, 7).mapv(|x| Complex64::new(x, -0.25 * x));
    for (axis, f2d) in [
        (Axis(0), outer_complex(&f1d, &scale)),
        (Axis(1), outer_complex(&scale, &f1d)),
    ] {
        let mut fv2d = Array2::from_elem(f2d.raw_dim(), nan);
        let mut fr2d = Array2::from_elem(f2d.raw_dim(), nan);
        transformer.qdht_into(&f2d, axis, &mut fv2d);
        transformer.iqdht_into(&fv2d, axis, &mut fr2d);

        let expected_fv2d = transformer.qdht(&f2d, axis);
        assert_arrays_equal(
            &expected_fv2d.mapv(|c| c.re),
            &fv2d.mapv(|c| c.re),
            1e-12,
            1e-12,
        );
        assert_arrays_equal(
            &expected_fv2d.mapv(|c| c.im),
            &fv2d.mapv(|c| c.im),
            1e-12,
            1e-12,
        );
        assert_arrays_equal(&f2d.mapv(|c| c.re), &fr2d.mapv(|c| c.re), 1e-10, 1e-10);
        assert_arrays_equal(&f2d.mapv(|c| c.im), &fr2d.mapv(|c| c.im), 1e-10, 1e-10);
    }
}

#[test]
fn test_qdht_into_non_contiguous_complex() {
    use ndarray::s;

    let transformer = HankelTransform::new(0, 10.0, 64).unwrap();
    let r = transformer.radius();
    let f1d = r.mapv(|rad| Complex64::new((-rad * rad).exp(), 0.3 * (-0.5 * rad * rad).exp()));
    let scale = Array1::linspace(0.5, 2.0, 10).mapv(|x| Complex64::new(x, -0.2 * x));
    let nan = Complex64::new(f64::NAN, f64::NAN);

    // 1. Transposed (F-order, non-C-contiguous) 2D input and output along both Axis(0) and Axis(1)
    let base_axis0 = outer_complex(&f1d, &scale).as_standard_layout().into_owned(); // (64, 10) C-order
    let expected_ax0_fv = transformer.qdht(&base_axis0, Axis(0));

    // Transpose of a C-order (10, 64) array gives an F-order (64, 10) view
    let f_transposed_backing = outer_complex(&scale, &f1d).as_standard_layout().into_owned();
    let f_f_order = f_transposed_backing.t(); // (64, 10), as_slice() == None
    assert!(f_f_order.as_slice().is_none());

    let mut out_backing = Array2::from_elem((10, 64), nan);
    let mut out_f_order = out_backing.view_mut().reversed_axes(); // (64, 10), as_slice_mut() == None
    assert!(out_f_order.as_slice_mut().is_none());

    transformer.qdht_into(&f_f_order, Axis(0), &mut out_f_order);
    assert_arrays_equal(
        &expected_ax0_fv.mapv(|c| c.re),
        &out_f_order.mapv(|c| c.re),
        1e-12,
        1e-12,
    );
    assert_arrays_equal(
        &expected_ax0_fv.mapv(|c| c.im),
        &out_f_order.mapv(|c| c.im),
        1e-12,
        1e-12,
    );

    let mut roundtrip_backing = Array2::from_elem((10, 64), nan);
    let mut roundtrip_f_order = roundtrip_backing.view_mut().reversed_axes();
    transformer.iqdht_into(&out_f_order, Axis(0), &mut roundtrip_f_order);
    assert_arrays_equal(
        &base_axis0.mapv(|c| c.re),
        &roundtrip_f_order.mapv(|c| c.re),
        1e-10,
        1e-10,
    );
    assert_arrays_equal(
        &base_axis0.mapv(|c| c.im),
        &roundtrip_f_order.mapv(|c| c.im),
        1e-10,
        1e-10,
    );

    // 2. Strided-sliced 2D along Axis(1): (5, 64) taking every 2nd row of (10, 64)
    let f_strided_ax1 = f_transposed_backing.slice(s![..;2, ..]);
    assert!(f_strided_ax1.as_slice().is_none());
    let expected_ax1_fv = transformer.qdht(&f_strided_ax1.to_owned(), Axis(1));

    let mut out_strided_backing = Array2::from_elem((10, 64), nan);
    let mut out_strided_ax1 = out_strided_backing.slice_mut(s![..;2, ..]);
    transformer.qdht_into(&f_strided_ax1, Axis(1), &mut out_strided_ax1);
    assert_arrays_equal(
        &expected_ax1_fv.mapv(|c| c.re),
        &out_strided_ax1.mapv(|c| c.re),
        1e-12,
        1e-12,
    );
    assert_arrays_equal(
        &expected_ax1_fv.mapv(|c| c.im),
        &out_strided_ax1.mapv(|c| c.im),
        1e-12,
        1e-12,
    );

    let mut rt_strided_backing = Array2::from_elem((10, 64), nan);
    let mut rt_strided_ax1 = rt_strided_backing.slice_mut(s![..;2, ..]);
    transformer.iqdht_into(&out_strided_ax1, Axis(1), &mut rt_strided_ax1);
    assert_arrays_equal(
        &f_strided_ax1.mapv(|c| c.re),
        &rt_strided_ax1.mapv(|c| c.re),
        1e-10,
        1e-10,
    );
    assert_arrays_equal(
        &f_strided_ax1.mapv(|c| c.im),
        &rt_strided_ax1.mapv(|c| c.im),
        1e-10,
        1e-10,
    );

    // 3. Strided 1D complex view (column of a C-order 2D array)
    let col_view = base_axis0.column(3);
    assert!(col_view.as_slice().is_none());
    let mut col_out_backing = Array2::from_elem((64, 10), nan);
    let mut col_out = col_out_backing.column_mut(3);
    transformer.qdht_into(&col_view, Axis(0), &mut col_out);
    let expected_col = transformer.qdht(&col_view.to_owned(), Axis(0));
    assert_arrays_equal(
        &expected_col.mapv(|c| c.re),
        &col_out.mapv(|c| c.re),
        1e-12,
        1e-12,
    );
    assert_arrays_equal(
        &expected_col.mapv(|c| c.im),
        &col_out.mapv(|c| c.im),
        1e-12,
        1e-12,
    );
}

#[rstest]
fn test_qdht_into_3d_all_axes(#[values(0, 1, 2)] axis: usize) {
    let n = 64;
    let transformer = HankelTransform::new(0, 10.0, n).unwrap();
    let r = transformer.radius();
    let f1d = r.mapv(|rad| (-rad * rad).exp());
    let f1d_c = r.mapv(|rad| Complex64::new((-rad * rad).exp(), 0.4 * (-0.5 * rad * rad).exp()));

    let shape = match axis {
        0 => (n, 3, 4),
        1 => (3, n, 4),
        2 => (3, 4, n),
        _ => unreachable!(),
    };

    // Build C-contiguous 3D f64 and Complex64 arrays
    let mut f3d_real = ndarray::Array3::<f64>::zeros(shape);
    for (idx, mut lane) in f3d_real.lanes_mut(Axis(axis)).into_iter().enumerate() {
        let factor = 0.5 + 0.1 * idx as f64;
        lane.assign(&(&f1d * factor));
    }

    let mut f3d_complex = ndarray::Array3::<Complex64>::zeros(shape);
    for (idx, mut lane) in f3d_complex.lanes_mut(Axis(axis)).into_iter().enumerate() {
        let factor = Complex64::new(0.5 + 0.1 * idx as f64, -0.05 * idx as f64);
        lane.assign(&f1d_c.mapv(|c| c * factor));
    }

    // C-contiguous 3D f64 (exercises outer==1, middle axis, and inner==1 in 2D compaction)
    let mut fv_real = ndarray::Array3::from_elem(shape, f64::NAN);
    let mut fr_real = ndarray::Array3::from_elem(shape, f64::NAN);
    transformer.qdht_into(&f3d_real, Axis(axis), &mut fv_real);
    transformer.iqdht_into(&fv_real, Axis(axis), &mut fr_real);
    assert_arrays_equal(&f3d_real, &fr_real, 1e-10, 1e-10);

    // C-contiguous 3D Complex64
    let nan = Complex64::new(f64::NAN, f64::NAN);
    let mut fv_c = ndarray::Array3::from_elem(shape, nan);
    let mut fr_c = ndarray::Array3::from_elem(shape, nan);
    transformer.qdht_into(&f3d_complex, Axis(axis), &mut fv_c);
    transformer.iqdht_into(&fv_c, Axis(axis), &mut fr_c);
    assert_arrays_equal(
        &f3d_complex.mapv(|c| c.re),
        &fr_c.mapv(|c| c.re),
        1e-10,
        1e-10,
    );
    assert_arrays_equal(
        &f3d_complex.mapv(|c| c.im),
        &fr_c.mapv(|c| c.im),
        1e-10,
        1e-10,
    );

    // Non-contiguous (reversed-axes / F-order) 3D Complex64 (exercises transform_by_lines_into)
    let rev_shape = (shape.2, shape.1, shape.0);
    let f3d_c_rev_backing = f3d_complex
        .view()
        .reversed_axes()
        .as_standard_layout()
        .into_owned();
    let f3d_c_f_order = f3d_c_rev_backing.view().reversed_axes();
    assert!(f3d_c_f_order.as_slice().is_none());

    let mut fv_c_backing = ndarray::Array3::from_elem(rev_shape, nan);
    let mut fv_c_f_order = fv_c_backing.view_mut().reversed_axes();
    transformer.qdht_into(&f3d_c_f_order, Axis(axis), &mut fv_c_f_order);
    assert_arrays_equal(
        &fv_c.mapv(|c| c.re),
        &fv_c_f_order.mapv(|c| c.re),
        1e-12,
        1e-12,
    );
    assert_arrays_equal(
        &fv_c.mapv(|c| c.im),
        &fv_c_f_order.mapv(|c| c.im),
        1e-12,
        1e-12,
    );
}
