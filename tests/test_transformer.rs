#![allow(clippy::used_underscore_binding)]
mod utils;

use std::{f64::consts::PI, fmt::Debug, mem::MaybeUninit, sync::LazyLock};

use approx::assert_relative_eq;
use hankrs::{HankelTransform, TransformType};
use ndarray::{Array, Array1, Array2, ArrayRef, ArrayRef1, Axis, Dim, Dimension, Ix1, Zip};
use num_complex::Complex64;
use num_traits::pow::Pow;
use rand::random;
use rstest::{fixture, rstest};
use rstest_reuse::{apply, template};
use utils::{
    assert_arrays_equal, assert_relative_eq_with_end_points, generalised_jinc, generalised_top_hat,
    outer, outer_complex, radius,
};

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
#[case(Shape::new("zeros", &|_| 0.0))]
#[case(Shape::new("e^(-r^2)", &|r: f64| (-r.pow(2.0_f64)).exp()))]
#[case(Shape::new("r", &|r: f64| r))]
#[case(Shape::new("r^2", &|r: f64| r.pow(2.0)))]
#[case(Shape::new(
    "1/(sqrt(r^2 + 0.1^2))",
    &|r: f64| 1.0 / (r.pow(2.0_f64) + 0.1.pow(2.0_f64)).sqrt(),
))]
fn smooth_shapes(#[case] shape: Shape) {}

#[fixture]
#[once]
fn transformer_zero_order(radius: Array1<f64>) -> HankelTransform {
    HankelTransform::new_from_r_grid(0, radius).unwrap()
}

#[path = "transformer/analytical_polar.rs"]
mod analytical_polar;
#[path = "transformer/analytical_spherical.rs"]
mod analytical_spherical;
#[path = "transformer/api.rs"]
mod api;
#[path = "transformer/interpolation.rs"]
mod interpolation;
#[path = "transformer/round_trip.rs"]
mod round_trip;
