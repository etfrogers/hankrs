#[cfg(feature = "blas")]
extern crate blas_src;

use std::f64::consts::PI;

use amos_bessel_rs::bessel_j;
use approx::{assert_relative_eq, relative_eq};
use ndarray::{Array1, Array2, ArrayRef1, s};
use num_complex::Complex64;
use rstest::fixture;

#[fixture]
pub fn radius() -> Array1<f64> {
    Array1::linspace(0.0, 3.0, 1024)
}

// ----------------
// HELPER FUNCTIONS
// ----------------

pub fn outer(x: &ArrayRef1<f64>, y: &ArrayRef1<f64>) -> Array2<f64> {
    let (size_x, size_y) = (x.shape()[0], y.shape()[0]);
    let x_reshaped = x.to_shape((size_x, 1)).unwrap();
    let y_reshaped = y.to_shape((1, size_y)).unwrap();
    x_reshaped.dot(&y_reshaped)
}

#[allow(dead_code)]
pub fn outer_complex(x: &ArrayRef1<Complex64>, y: &ArrayRef1<Complex64>) -> Array2<Complex64> {
    let (size_x, size_y) = (x.shape()[0], y.shape()[0]);
    let x_reshaped = x.to_shape((size_x, 1)).unwrap();
    let y_reshaped = y.to_shape((1, size_y)).unwrap();
    x_reshaped.dot(&y_reshaped)
}

#[allow(dead_code)]
pub fn assert_relative_eq_with_end_points(
    expected: &ArrayRef1<f64>,
    actual: &ArrayRef1<f64>,
    max_rel_body: f64,
    max_rel_end: f64,
    eps_body: f64,
    eps_end: f64,
) {
    let n = expected.len();
    assert_relative_eq!(
        expected[0],
        actual[0],
        epsilon = eps_end,
        max_relative = max_rel_end
    );

    assert_relative_eq!(
        expected[n - 1],
        actual[n - 1],
        epsilon = eps_end,
        max_relative = max_rel_end
    );

    // NOTE: `s![1..n - 2]` intentionally preserved during refactor; check `s![1..n - 1]` separately.
    assert_arrays_equal(
        expected.slice(s![1..n - 2]),
        actual.slice(s![1..n - 2]),
        eps_body,
        max_rel_body,
    );
}

fn abs_rel_errors(a: f64, b: f64) -> (f64, f64) {
    let abs_e = (a - b).abs();
    let rel_e = abs_e / a.abs().max(b.abs());
    (abs_e, rel_e)
}

pub(crate) fn assert_arrays_equal<'a>(
    actual: impl IntoIterator<Item = &'a f64>,
    expected: impl IntoIterator<Item = &'a f64>,
    eps: f64,
    max_rel: f64,
) {
    for (i, (&act, exp)) in actual.into_iter().zip(expected).enumerate() {
        if !relative_eq!(act, exp, epsilon = eps, max_relative = max_rel) {
            let (actual_error, relative_error) = abs_rel_errors(act, *exp);
            panic!(
                "Failed on matching values at index {i}\n\
                Actual: {act:e}\n\
                Expected: {exp:e}\n\
                \n\
                Absolute tolerance: {eps:e}\n\
                Relative tolerance: {max_rel:e}\n\
                Absolute error: {actual_error:e}\n\
                Relative error: {relative_error:e}\n\
                "
            );
        }
    }
}

// ---------------
// MATHS FUNCTIONS
// ---------------

pub fn generalised_top_hat(r: &ArrayRef1<f64>, a: f64, p: i32) -> Array1<f64> {
    r.mapv(|r| generalised_top_hat_f(r, a, p))
}

fn generalised_top_hat_f(r: f64, a: f64, p: i32) -> f64 {
    if r <= a { r.powi(p) } else { 0.0 }
}

pub fn generalised_jinc(v: &ArrayRef1<f64>, a: f64, p: i32) -> Array1<f64> {
    v.mapv(|v| generalised_jinc_f(v, a, p))
}

#[allow(clippy::many_single_char_names)]
fn generalised_jinc_f(v: f64, a: f64, p: i32) -> f64 {
    if v == 0. {
        match p {
            -1 => f64::INFINITY,
            -2 => -PI,
            0 => PI * a.powi(2),
            _ => 0.0,
        }
    } else {
        let prefactor = a.powi(p + 1);
        let x = 2.0 * PI * a * v;
        let j = bessel_j(p + 1, x).unwrap();
        prefactor * j / v
    }
}
