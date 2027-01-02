mod helper;
use hankrs::one_shot::{iqdht, qdht};
use hankrs::{HankelScalar, HankelTransform};
use ndarray::{Array1, Array2, ArrayRef1, Axis};
use num_complex::Complex64;
use std::f64::consts::PI;
use std::time::Instant;

use crate::helper::imagesc;

// Speed comparison: single-shot vs reusable HankelTransform vs vectorised 2D & `_into` reuse
//
// Here we use the same radially-symmetric Gaussian beam-propagation example as `usage_example`
// to compare three propagation strategies, plus a buffer-reusing `qdht_into` / `iqdht_into`
// ping-pong loop for iterative algorithms.
fn propagate_using_object(
    r: &ArrayRef1<f64>,
    field: &ArrayRef1<Complex64>,
    nr: usize,
    nz: usize,
    z: &ArrayRef1<f64>,
    k0: f64,
) -> Array2<f64> {
    let transformer = HankelTransform::new_from_r_grid(0, r.to_owned()).unwrap();
    let field_for_transform = transformer.to_transform_r(field).unwrap(); // Resampled field
    let hankel_transform = transformer.qdht(&field_for_transform, Axis(0));

    let mut propagated_field = Array2::<Complex64>::zeros((nr, nz));
    let kz = transformer
        .kr()
        .mapv(|kr_val| (k0 * k0 - kr_val * kr_val).sqrt());

    for (n, &z_loop) in z.iter().enumerate() {
        let phi_z = kz.mapv(|kz_val| kz_val * z_loop); // Propagation phase
        let hankel_transform_at_z = ndarray::Zip::from(&hankel_transform)
            .and(&phi_z)
            .map_collect(|&ekr, &phi| ekr * Complex64::new(0.0, phi).exp()); // Apply propagation
        let field_at_z = transformer.iqdht(&hankel_transform_at_z, Axis(0)); // iQDHT
        let field_slice = transformer.to_original_r(&field_at_z).unwrap(); // Interpolate output
        propagated_field.column_mut(n).assign(&field_slice);
    }
    propagated_field.mapv(|c| c.norm_sqr())
}

fn propagate_using_object_vectorised(
    r: &ArrayRef1<f64>,
    field: &ArrayRef1<Complex64>,
    nr: usize,
    nz: usize,
    z: &ArrayRef1<f64>,
    k0: f64,
) -> Array2<f64> {
    let transformer = HankelTransform::new_from_r_grid(0, r.to_owned()).unwrap();
    let field_for_transform = transformer.to_transform_r(field).unwrap();
    let hankel_transform = transformer.qdht(&field_for_transform, Axis(0));

    let kz = transformer
        .kr()
        .mapv(|kr_val| (k0 * k0 - kr_val * kr_val).sqrt());
    // C-contiguous (nr, nz) along Axis(0): real/imag pairs stay contiguous across z
    // for single-pass GEMM and cubic spline kernels.
    let hankel_transform_2d = Array2::from_shape_fn((nr, nz), |(i, j)| {
        hankel_transform[i] * Complex64::new(0.0, kz[i] * z[j]).exp()
    });
    let field_2d = transformer.iqdht(&hankel_transform_2d, Axis(0));
    let propagated_field = transformer.to_original_r_nd(&field_2d, Axis(0)).unwrap();
    propagated_field.mapv(|c| c.norm_sqr())
}

/// Demonstrates zero-allocation buffer reuse with `qdht_into` / `iqdht_into`
/// for iterative sequential loops (e.g. nonlinear split-step BPM or phase retrieval)
/// where each step depends on the previous step and cannot be batched in one call.
fn iterative_roundtrip_into(
    transformer: &HankelTransform,
    initial: &Array2<Complex64>,
    steps: usize,
) -> Array2<Complex64> {
    let mut r_buf = initial.clone();
    let mut k_buf = Array2::<Complex64>::zeros(initial.raw_dim());
    for _ in 0..steps {
        transformer.qdht_into(&r_buf, Axis(0), &mut k_buf);
        transformer.iqdht_into(&k_buf, Axis(0), &mut r_buf);
    }
    r_buf
}

fn propagate_using_single_shot(
    r: &ArrayRef1<f64>,
    field: &ArrayRef1<Complex64>,
    nr: usize,
    nz: usize,
    z: &ArrayRef1<f64>,
    k0: f64,
) -> Array2<f64> {
    let (kr, hankel_transform) = qdht(r.to_owned(), field, 0, Axis(0)).unwrap();

    let mut propagated_field = Array2::<Complex64>::zeros((nr, nz));
    let kz = kr.mapv(|kr_val| (k0 * k0 - kr_val * kr_val).sqrt());

    for (n, &z_loop) in z.iter().enumerate() {
        let phi_z = kz.mapv(|kz_val| kz_val * z_loop);
        let hankel_transform_at_z = ndarray::Zip::from(&hankel_transform)
            .and(&phi_z)
            .map_collect(|&ekr, &phi| ekr * Complex64::new(0.0, phi).exp());
        let (r_transform, field_at_z) =
            iqdht(kr.clone(), &hankel_transform_at_z, 0, Axis(0)).unwrap();

        let field_slice = Complex64::spline(&r_transform, &field_at_z, r, Axis(0));
        propagated_field.column_mut(n).assign(&field_slice);
    }
    propagated_field.mapv(|c| c.norm_sqr())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let nr = 1024;
    let r_max = 5e-3;
    let r = Array1::linspace(0.0, r_max, nr);

    let nz = 500;
    let z_max = 0.1;
    let z = Array1::linspace(0.0, z_max, nz);

    let dr = 100e-6;
    let lambda_ = 488e-9;
    let k0 = 2.0 * PI / lambda_;

    let field_real = helper::gauss1d(&r, 0.0, dr); // Initial field
    let field: Array1<Complex64> = field_real.mapv(|v| Complex64::new(v, 0.0));

    // Run and time all three beam-propagation approaches:
    let start = Instant::now();
    let single_shot_intensity = propagate_using_single_shot(&r, &field, nr, nz, &z, k0);
    let t_single_shot = start.elapsed().as_secs_f64();

    let start = Instant::now();
    let object_intensity = propagate_using_object(&r, &field, nr, nz, &z, k0);
    let t_object_loop = start.elapsed().as_secs_f64();

    let start = Instant::now();
    let vectorised_intensity = propagate_using_object_vectorised(&r, &field, nr, nz, &z, k0);
    let t_vectorised = start.elapsed().as_secs_f64();

    println!("- **Single-shot (loop):** {t_single_shot:.3} s");
    println!(
        "- **Reusable `HankelTransform` (loop):** {t_object_loop:.3} s ({:.1}x faster than single-shot)",
        t_single_shot / t_object_loop
    );
    println!(
        "- **Reusable `HankelTransform` (vectorised 2D, `Axis(0)`):** {t_vectorised:.3} s ({:.1}x faster than single-shot, {:.1}x faster than loop)",
        t_single_shot / t_vectorised,
        t_object_loop / t_vectorised
    );

    // Verify the vectorised and looped object outputs match
    let max_diff = object_intensity
        .iter()
        .zip(vectorised_intensity.iter())
        .map(|(&a, &b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    assert!(max_diff < 1e-10, "Max diff too large: {max_diff:.2e}");

    // Demonstrate buffer reuse with `qdht_into` / `iqdht_into` over 20 sequential 2D round-trips
    let transformer = HankelTransform::new(0, r_max, 512).unwrap();
    let profile = helper::gauss1d(&transformer.radius(), 0.0, dr);
    let initial_2d = Array2::from_shape_fn((512, 64), |(i, _)| Complex64::new(profile[i], 0.0));
    let start = Instant::now();
    let final_2d = iterative_roundtrip_into(&transformer, &initial_2d, 20);
    let t_into = start.elapsed().as_secs_f64();
    let roundtrip_diff = initial_2d
        .iter()
        .zip(final_2d.iter())
        .map(|(a, b)| (a - b).norm())
        .fold(0.0_f64, f64::max);
    assert!(roundtrip_diff < 1e-10);
    println!(
        "- **Iterative 20× 2D round-trip (`512 × 64`, `qdht_into` / `iqdht_into`):** {:.2} ms",
        t_into * 1e3
    );

    // Plot the results to verify they match:

    let z_mm = z.mapv(|val| val * 1e3);
    let r_mm = r.mapv(|val| val * 1e3);

    imagesc(
        "speed_usage_single_shot.svg",
        &z_mm,
        &r_mm,
        &single_shot_intensity,
        "Single Shot Output",
        "Propagation distance (z) /mm",
        "Radial position (r) /mm",
        0.0..1.0,
    )?;

    imagesc(
        "speed_usage_object.svg",
        &z_mm,
        &r_mm,
        &vectorised_intensity,
        "Reusable Object Output (Vectorised 2D)",
        "Propagation distance (z) /mm",
        "Radial position (r) /mm",
        0.0..1.0,
    )?;

    Ok(())
}
