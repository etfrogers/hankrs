use amos_bessel_rs::bessel_k;
use approx::assert_abs_diff_eq;
use ndarray_stats::{DeviationExt, QuantileExt};

use super::*;

fn intensity(v: f64) -> f64 {
    v.abs().powf(2.0)
}

type TransformFunc = dyn Fn(&ArrayRef1<f64>, f64, i32) -> Array1<f64>;

#[apply(smooth_shapes)]
#[case(Shape::new("random", &|_| random::<f64>() * 10.0))]
#[rstest]
fn test_parsevals_theorem(
    shape: Shape,
    radius: Array1<f64>,
    #[values(0, 1, 2, 3, 4)] order_ind: usize,
) {
    let transformer = &TRANSFORMERS[order_ind];
    // As per equation 11 of Guizar-Sicairos, the UNSCALED transform is unitary,
    // i.e. if we pass in the unscaled fr (=Fr), the unscaled fv (=Fv) should have the
    // same sum of abs val^2. Here the unscaled transform is simply given by
    // ht = transformer.T @ func
    let fun = radius.mapv(shape.f);
    let intensity_before = fun.mapv(intensity);
    let energy_before = intensity_before.sum();
    let ht = &transformer.transform_matrix() * fun;
    let intensity_after = ht.mapv(intensity);
    let energy_after = intensity_after.sum();
    assert_relative_eq!(energy_before, energy_after, max_relative = 1e-10);
}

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

#[rstest]
fn test_jinc(#[values(1.0, 0.7, 0.1)] a: f64, #[values(0, 1, 2, 3, 4)] order_ind: usize) {
    let transformer = &TRANSFORMERS[order_ind];
    let order = transformer.order();
    let f = generalised_jinc(&transformer.radius(), a, order);
    let expected_ht = generalised_top_hat(&transformer.frequency(), a, order);
    let actual_ht = transformer.qdht(&f, Axis(0));
    let err = expected_ht.mean_abs_err(&actual_ht).unwrap();
    assert!(err < 1e-3);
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
    let transformer = HankelTransform::new(0, 50.0, 1024).unwrap();
    let f = transformer.radius().mapv(|r| 1.0 / (r.powi(2) + a.powi(2)));
    let expected_ht = transformer
        .kr()
        .mapv(|k| 2.0 * PI * bessel_k(0, a * k).unwrap());
    let actual_ht = transformer.qdht(&f, Axis(0));

    // These tolerances are pretty loose, but there seems to be large error here
    assert_arrays_equal(&actual_ht, &expected_ht, 0.01, 0.1);
    let err = expected_ht.mean_abs_err(&actual_ht).unwrap();
    assert!(err < 4e-3);
}

fn sinc(x: f64) -> f64 {
    x.sin() / x
}

#[rstest]
fn test_sinc(#[values(1, 4)] p: i32) {
    /* Tests from figure 1 of
       "Computation of quasi-discrete Hankel transforms of the integer
       order for propagating optical wave fields"
       Manuel Guizar-Sicairos and Julio C. Guitierrez-Vega
       J. Opt. Soc. Am. A 21 (1) 53-58 (2004)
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

// Sanity check of generalised_jinc test helper at v = 0 (moved out of utils/mod.rs so it runs once)
#[rstest]
fn test_generalised_jinc_zero(
    #[values(1.0, 0.7, 0.1, 136., 1e-6)] a: f64,
    #[values(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10)] p: i32,
) {
    let eps = if p == -2 { 1e-5 / a } else { 1e-200 };
    let val = generalised_jinc(&ndarray::arr1(&[0.0, eps]), a, p);

    let tolerance = 2e-9;
    assert_abs_diff_eq!(val[0], val[1], epsilon = tolerance);
}
