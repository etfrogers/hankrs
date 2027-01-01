#[cfg(feature = "blas")]
extern crate blas_src;

use std::f64::consts::PI;
use std::hint::black_box;

use criterion::{Criterion, criterion_group, criterion_main};
use hankrs::HankelTransform;
use ndarray::{Array1, Array2, Array3, Axis, ShapeBuilder, Zip};
use num_complex::Complex64;

fn make_f_order_2d<T: Clone + num_traits::Zero>(c_arr: &Array2<T>) -> Array2<T> {
    let mut f_arr = Array2::<T>::zeros(c_arr.dim().f());
    f_arr.assign(c_arr);
    assert!(c_arr.is_standard_layout());
    assert!(f_arr.as_slice().is_none());
    f_arr
}

fn make_f_order_3d<T: Clone + num_traits::Zero>(c_arr: &Array3<T>) -> Array3<T> {
    let mut f_arr = Array3::<T>::zeros(c_arr.dim().f());
    f_arr.assign(c_arr);
    assert!(c_arr.is_standard_layout());
    assert!(f_arr.as_slice().is_none());
    f_arr
}

/// (a.1) 1D pure spline interpolation (`to_transform_r`) for `f64` and `Complex64`.
fn bench_spline_1d(c: &mut Criterion) {
    let mut group = c.benchmark_group("spline_1d");
    let nr = 1024;
    let r_uniform = Array1::linspace(0.0, 5e-3, nr);
    let transformer = HankelTransform::new_from_r_grid(0, r_uniform.clone()).unwrap();

    let f_real = r_uniform.mapv(|r| (-r * r / 1e-6).exp());
    let f_cplx = r_uniform.mapv(|r| {
        let amp = (-r * r / 1e-6).exp();
        Complex64::new(amp * (1e3 * r).cos(), amp * (1e3 * r).sin())
    });

    group.bench_function("f64_1024", |b| {
        b.iter(|| transformer.to_transform_r(black_box(&f_real)).unwrap());
    });
    group.bench_function("complex_1024", |b| {
        b.iter(|| transformer.to_transform_r(black_box(&f_cplx)).unwrap());
    });

    group.finish();
}

/// (a.2) 2D pure spline interpolation (`to_transform_r_nd`) across `{Axis(0), Axis(1)} x {C, F}` for `f64`.
fn bench_spline_2d_f64(c: &mut Criterion) {
    let mut group = c.benchmark_group("spline_2d_f64");
    let (nr, nz) = (1024, 64);
    let r_uniform = Array1::linspace(0.0, 5e-3, nr);
    let transformer = HankelTransform::new_from_r_grid(0, r_uniform.clone()).unwrap();
    let profile = r_uniform.mapv(|r| (-r * r / 1e-6).exp());

    #[allow(clippy::cast_precision_loss)]
    let ax0_c = Array2::from_shape_fn((nr, nz), |(i, j)| profile[i] * (1.0 + 0.01 * j as f64));
    let ax0_f = make_f_order_2d(&ax0_c);

    #[allow(clippy::cast_precision_loss)]
    let ax1_c = Array2::from_shape_fn((nz, nr), |(j, i)| profile[i] * (1.0 + 0.01 * j as f64));
    let ax1_f = make_f_order_2d(&ax1_c);

    group.bench_function("axis0_c_1024x64", |b| {
        b.iter(|| {
            transformer
                .to_transform_r_nd(black_box(&ax0_c), Axis(0))
                .unwrap()
        });
    });
    group.bench_function("axis0_f_1024x64", |b| {
        b.iter(|| {
            transformer
                .to_transform_r_nd(black_box(&ax0_f), Axis(0))
                .unwrap()
        });
    });
    group.bench_function("axis1_c_64x1024", |b| {
        b.iter(|| {
            transformer
                .to_transform_r_nd(black_box(&ax1_c), Axis(1))
                .unwrap()
        });
    });
    group.bench_function("axis1_f_64x1024", |b| {
        b.iter(|| {
            transformer
                .to_transform_r_nd(black_box(&ax1_f), Axis(1))
                .unwrap()
        });
    });

    group.finish();
}

/// (a.3) 2D pure spline interpolation (`to_transform_r_nd`) across `{Axis(0), Axis(1)} x {C, F}` for `Complex64`.
fn bench_spline_2d_complex(c: &mut Criterion) {
    let mut group = c.benchmark_group("spline_2d_complex");
    let (nr, nz) = (1024, 64);
    let r_uniform = Array1::linspace(0.0, 5e-3, nr);
    let transformer = HankelTransform::new_from_r_grid(0, r_uniform.clone()).unwrap();
    let profile = r_uniform.mapv(|r| {
        let amp = (-r * r / 1e-6).exp();
        Complex64::new(amp * (1e3 * r).cos(), amp * (1e3 * r).sin())
    });

    #[allow(clippy::cast_precision_loss)]
    let ax0_c = Array2::from_shape_fn((nr, nz), |(i, j)| profile[i] * (1.0 + 0.01 * j as f64));
    let ax0_f = make_f_order_2d(&ax0_c);

    #[allow(clippy::cast_precision_loss)]
    let ax1_c = Array2::from_shape_fn((nz, nr), |(j, i)| profile[i] * (1.0 + 0.01 * j as f64));
    let ax1_f = make_f_order_2d(&ax1_c);

    group.bench_function("axis0_c_1024x64", |b| {
        b.iter(|| {
            transformer
                .to_transform_r_nd(black_box(&ax0_c), Axis(0))
                .unwrap()
        });
    });
    group.bench_function("axis0_f_1024x64", |b| {
        b.iter(|| {
            transformer
                .to_transform_r_nd(black_box(&ax0_f), Axis(0))
                .unwrap()
        });
    });
    group.bench_function("axis1_c_64x1024", |b| {
        b.iter(|| {
            transformer
                .to_transform_r_nd(black_box(&ax1_c), Axis(1))
                .unwrap()
        });
    });
    group.bench_function("axis1_f_64x1024", |b| {
        b.iter(|| {
            transformer
                .to_transform_r_nd(black_box(&ax1_f), Axis(1))
                .unwrap()
        });
    });

    group.finish();
}

/// (a.4) 3D `Axis(2)` pure spline interpolation (`16 x 16 x 256`, C & F order), where `perms`
/// (`[2, 0, 1]`) and `swap_axes(0, 2)` (`[2, 1, 0]`) differ in outer-lane stride order.
fn bench_spline_3d_axis2(c: &mut Criterion) {
    let mut group = c.benchmark_group("spline_3d_axis2");
    let (nx, ny, nr) = (16, 16, 256);
    let r_uniform = Array1::linspace(0.0, 5e-3, nr);
    let transformer = HankelTransform::new_from_r_grid(0, r_uniform.clone()).unwrap();
    let profile = r_uniform.mapv(|r| (-r * r / 1e-6).exp());

    #[allow(clippy::cast_precision_loss)]
    let f64_c = Array3::from_shape_fn((nx, ny, nr), |(x, y, i)| {
        profile[i] * (1.0 + 0.01 * (x + y) as f64)
    });
    let f64_f = make_f_order_3d(&f64_c);

    let cplx_c = f64_c.mapv(|v| Complex64::new(v, 0.25 * v));
    let cplx_f = make_f_order_3d(&cplx_c);

    group.bench_function("f64_c_16x16x256", |b| {
        b.iter(|| {
            transformer
                .to_transform_r_nd(black_box(&f64_c), Axis(2))
                .unwrap()
        });
    });
    group.bench_function("f64_f_16x16x256", |b| {
        b.iter(|| {
            transformer
                .to_transform_r_nd(black_box(&f64_f), Axis(2))
                .unwrap()
        });
    });
    group.bench_function("complex_c_16x16x256", |b| {
        b.iter(|| {
            transformer
                .to_transform_r_nd(black_box(&cplx_c), Axis(2))
                .unwrap()
        });
    });
    group.bench_function("complex_f_16x16x256", |b| {
        b.iter(|| {
            transformer
                .to_transform_r_nd(black_box(&cplx_f), Axis(2))
                .unwrap()
        });
    });

    group.finish();
}

/// (b) Full 2D optical beam-propagation step (`Complex64`, `nr = 1024, nz = 64`):
/// uniform `r` -> `to_transform_r_nd` -> `qdht[_into]` -> phase multiply `exp(i * kz * z)`
/// -> `iqdht[_into]` -> `to_original_r_nd` back onto uniform `r`, for `{Axis(0), Axis(1)} x {C, F}`.
#[allow(clippy::too_many_lines)]
fn bench_optics_pipeline_2d(c: &mut Criterion) {
    let mut group = c.benchmark_group("optics_pipeline_2d");
    let (nr, nz) = (1024, 64);
    let r_uniform = Array1::linspace(0.0, 5e-3, nr);
    let z_planes = Array1::linspace(0.0, 0.1, nz);
    let lambda = 488e-9;
    let k0 = 2.0 * PI / lambda;
    let w0 = 100e-6;

    let transformer = HankelTransform::new_from_r_grid(0, r_uniform.clone()).unwrap();
    let kz = transformer
        .kr()
        .mapv(|kr_val| (k0 * k0 - kr_val * kr_val).sqrt());
    let profile = r_uniform.mapv(|r| Complex64::new((-r * r / (w0 * w0)).exp(), 0.0));

    // Axis(0): shape (nr, nz)
    #[allow(clippy::cast_precision_loss)]
    let field_ax0_c =
        Array2::from_shape_fn((nr, nz), |(i, j)| profile[i] * (1.0 + 0.005 * j as f64));
    let field_ax0_f = make_f_order_2d(&field_ax0_c);
    let phase_ax0_c = Array2::from_shape_fn((nr, nz), |(i, j)| {
        Complex64::new(0.0, kz[i] * z_planes[j]).exp()
    });
    let phase_ax0_f = make_f_order_2d(&phase_ax0_c);

    let mut buf_k_ax0_c = Array2::<Complex64>::zeros((nr, nz));
    let mut buf_r_ax0_c = Array2::<Complex64>::zeros((nr, nz));
    let mut buf_k_ax0_f = Array2::<Complex64>::zeros((nr, nz).f());
    let mut buf_r_ax0_f = Array2::<Complex64>::zeros((nr, nz).f());

    // Axis(1): shape (nz, nr)
    #[allow(clippy::cast_precision_loss)]
    let field_ax1_c =
        Array2::from_shape_fn((nz, nr), |(j, i)| profile[i] * (1.0 + 0.005 * j as f64));
    let field_ax1_f = make_f_order_2d(&field_ax1_c);
    let phase_ax1_c = Array2::from_shape_fn((nz, nr), |(j, i)| {
        Complex64::new(0.0, kz[i] * z_planes[j]).exp()
    });
    let phase_ax1_f = make_f_order_2d(&phase_ax1_c);

    let mut buf_k_ax1_c = Array2::<Complex64>::zeros((nz, nr));
    let mut buf_r_ax1_c = Array2::<Complex64>::zeros((nz, nr));
    let mut buf_k_ax1_f = Array2::<Complex64>::zeros((nz, nr).f());
    let mut buf_r_ax1_f = Array2::<Complex64>::zeros((nz, nr).f());

    // --- Axis(0), C-order ---
    group.bench_function("axis0_c_alloc", |b| {
        b.iter(|| {
            let f_h = transformer
                .to_transform_r_nd(black_box(&field_ax0_c), Axis(0))
                .unwrap();
            let mut fk = transformer.qdht(&f_h, Axis(0));
            Zip::from(&mut fk)
                .and(&phase_ax0_c)
                .for_each(|ek, &ph| *ek *= ph);
            let fr_h = transformer.iqdht(&fk, Axis(0));
            transformer.to_original_r_nd(&fr_h, Axis(0)).unwrap()
        });
    });
    group.bench_function("axis0_c_into", |b| {
        b.iter(|| {
            let f_h = transformer
                .to_transform_r_nd(black_box(&field_ax0_c), Axis(0))
                .unwrap();
            transformer.qdht_into(&f_h, Axis(0), &mut buf_k_ax0_c);
            Zip::from(&mut buf_k_ax0_c)
                .and(&phase_ax0_c)
                .for_each(|ek, &ph| *ek *= ph);
            transformer.iqdht_into(&buf_k_ax0_c, Axis(0), &mut buf_r_ax0_c);
            transformer.to_original_r_nd(&buf_r_ax0_c, Axis(0)).unwrap()
        });
    });

    // --- Axis(0), F-order ---
    group.bench_function("axis0_f_alloc", |b| {
        b.iter(|| {
            let f_h = transformer
                .to_transform_r_nd(black_box(&field_ax0_f), Axis(0))
                .unwrap();
            let mut fk = transformer.qdht(&f_h, Axis(0));
            Zip::from(&mut fk)
                .and(&phase_ax0_f)
                .for_each(|ek, &ph| *ek *= ph);
            let fr_h = transformer.iqdht(&fk, Axis(0));
            transformer.to_original_r_nd(&fr_h, Axis(0)).unwrap()
        });
    });
    group.bench_function("axis0_f_into", |b| {
        b.iter(|| {
            let f_h = transformer
                .to_transform_r_nd(black_box(&field_ax0_f), Axis(0))
                .unwrap();
            transformer.qdht_into(&f_h, Axis(0), &mut buf_k_ax0_f);
            Zip::from(&mut buf_k_ax0_f)
                .and(&phase_ax0_f)
                .for_each(|ek, &ph| *ek *= ph);
            transformer.iqdht_into(&buf_k_ax0_f, Axis(0), &mut buf_r_ax0_f);
            transformer.to_original_r_nd(&buf_r_ax0_f, Axis(0)).unwrap()
        });
    });

    // --- Axis(1), C-order ---
    group.bench_function("axis1_c_alloc", |b| {
        b.iter(|| {
            let f_h = transformer
                .to_transform_r_nd(black_box(&field_ax1_c), Axis(1))
                .unwrap();
            let mut fk = transformer.qdht(&f_h, Axis(1));
            Zip::from(&mut fk)
                .and(&phase_ax1_c)
                .for_each(|ek, &ph| *ek *= ph);
            let fr_h = transformer.iqdht(&fk, Axis(1));
            transformer.to_original_r_nd(&fr_h, Axis(1)).unwrap()
        });
    });
    group.bench_function("axis1_c_into", |b| {
        b.iter(|| {
            let f_h = transformer
                .to_transform_r_nd(black_box(&field_ax1_c), Axis(1))
                .unwrap();
            transformer.qdht_into(&f_h, Axis(1), &mut buf_k_ax1_c);
            Zip::from(&mut buf_k_ax1_c)
                .and(&phase_ax1_c)
                .for_each(|ek, &ph| *ek *= ph);
            transformer.iqdht_into(&buf_k_ax1_c, Axis(1), &mut buf_r_ax1_c);
            transformer.to_original_r_nd(&buf_r_ax1_c, Axis(1)).unwrap()
        });
    });

    // --- Axis(1), F-order ---
    group.bench_function("axis1_f_alloc", |b| {
        b.iter(|| {
            let f_h = transformer
                .to_transform_r_nd(black_box(&field_ax1_f), Axis(1))
                .unwrap();
            let mut fk = transformer.qdht(&f_h, Axis(1));
            Zip::from(&mut fk)
                .and(&phase_ax1_f)
                .for_each(|ek, &ph| *ek *= ph);
            let fr_h = transformer.iqdht(&fk, Axis(1));
            transformer.to_original_r_nd(&fr_h, Axis(1)).unwrap()
        });
    });
    group.bench_function("axis1_f_into", |b| {
        b.iter(|| {
            let f_h = transformer
                .to_transform_r_nd(black_box(&field_ax1_f), Axis(1))
                .unwrap();
            transformer.qdht_into(&f_h, Axis(1), &mut buf_k_ax1_f);
            Zip::from(&mut buf_k_ax1_f)
                .and(&phase_ax1_f)
                .for_each(|ek, &ph| *ek *= ph);
            transformer.iqdht_into(&buf_k_ax1_f, Axis(1), &mut buf_r_ax1_f);
            transformer.to_original_r_nd(&buf_r_ax1_f, Axis(1)).unwrap()
        });
    });

    group.finish();
}

criterion_group!(
    spline_benches,
    bench_spline_1d,
    bench_spline_2d_f64,
    bench_spline_2d_complex,
    bench_spline_3d_axis2,
    bench_optics_pipeline_2d,
);
criterion_main!(spline_benches);
