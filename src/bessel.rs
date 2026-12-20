use std::f64::consts::{FRAC_PI_2, PI};

use amos_bessel_rs::bessel_j;
use bessel_zeros::{BesselFunType, fast::bessel_zeros};
use ndarray::{Array1, Array2, Zip, s};
use ndarray_stats::QuantileExt;
use real_bessel::jn as bessel_j_real;
use roots::{SimpleConvergency, find_root_brent};

use crate::types::{HankelError, TransformType};

/// How the radial/frequency extent of a [`crate::HankelTransform`] is specified at construction.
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
        TransformType::Polar => {
            |ord: i32, n| Array1::from_vec(bessel_zeros(BesselFunType::J, ord, n, 1e-6))
        }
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

// Adapted from SciPy Cookbook https://scipy-cookbook.readthedocs.io/items/SphericalBesselZeros.html
pub(crate) fn spherical_jn_zeros(order: u32, n_points: usize) -> Array1<f64> {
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
        for j in 0..(n_points + order_usize - i) {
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

pub(crate) fn spherical_jn(order: f64, z: f64) -> f64 {
    (FRAC_PI_2 / z).sqrt() * bessel_j(order + 0.5, z).unwrap()
}

#[cfg(test)]
mod tests {
    use std::f64::consts::PI;

    use approx::assert_relative_eq;
    use ndarray::{Array1, array};
    use rstest::rstest;

    use super::{spherical_jn, spherical_jn_zeros};

    #[rstest]
    #[allow(clippy::approx_constant)]
    fn test_jn_spherical_zeros() {
        let order = 0;
        // zeros are n*pi for n = 0
        let zs = spherical_jn_zeros(order, 10);
        assert_relative_eq!(zs, PI * Array1::range(1.0, 11.0, 1.0));

        // https://www.researchgate.net/figure/Zeros-of-the-spherical-Bessel-functions_tbl1_348819348
        // n, j0(x),   j1(x),   j2(x),   j3(x),   j4(x)
        // 1, 3.14159, 4.49341, 5.76346, 6.98793, 8.18256
        // 2, 6.28319, 7.72525, 9.09501, 10.4171, 11.7049
        // 3, 9.42478, 10.9041, 12.3229, 13.6980, 15.0397
        // 4, 12.5664, 14.0662, 15.5146, 16.9236, 18.3013
        // 5, 15.7080, 17.2208, 18.6890, 20.1218, 21.5254

        let expected_zeros = array![
            [3.14159, 4.49341, 5.76346, 6.98793, 8.18256],
            [6.28319, 7.72525, 9.09501, 10.4171, 11.7049],
            [9.42478, 10.9041, 12.3229, 13.6980, 15.0397],
            [12.5664, 14.0662, 15.5146, 16.9236, 18.3013],
            [15.7080, 17.2208, 18.6890, 20.1218, 21.5254],
        ];

        for order in 0..5u32 {
            let zs = spherical_jn_zeros(order, 5);
            assert_relative_eq!(zs, expected_zeros.column(order as usize), epsilon = 1e-4);
        }

        // test that the zeros are actually zeros of the spherical Bessel function
        for order in 0..10 {
            let zs = spherical_jn_zeros(order, 10);
            for z in &zs {
                assert_relative_eq!(spherical_jn(f64::from(order), *z), 0.0, epsilon = 2e-12);
            }
        }
    }
}
