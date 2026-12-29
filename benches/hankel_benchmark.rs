#[cfg(feature = "blas")]
extern crate blas_src;

use criterion::{Criterion, criterion_group, criterion_main};
use hankrs::HankelTransform;
use ndarray::Axis;
use std::hint::black_box;

fn bench_creation(c: &mut Criterion) {
    let mut group = c.benchmark_group("creation");

    for size in &[256, 1024] {
        group.bench_with_input(
            criterion::BenchmarkId::from_parameter(size),
            size,
            |b, &n| {
                b.iter(|| {
                    HankelTransform::new(black_box(0), black_box(10.0), black_box(n)).unwrap()
                });
            },
        );
        // Use order = 1 so spherical_jn_zeros exercises iterative Brent root-finding
        // rather than the order = 0 analytical (n * pi) shortcut.
        group.bench_with_input(
            criterion::BenchmarkId::new("spherical", size),
            size,
            |b, &n| {
                b.iter(|| {
                    HankelTransform::new_spherical(black_box(1), black_box(10.0), black_box(n))
                        .unwrap()
                });
            },
        );
    }
    group.finish();
}

fn bench_transforming(c: &mut Criterion) {
    let mut group = c.benchmark_group("qdht1d");

    for size in &[256, 1024] {
        let transformer = HankelTransform::new(0, 10.0, *size).unwrap();
        let r = transformer.radius();
        let f = r.mapv(|rad| (-rad * rad).exp());
        let mut out = ndarray::Array1::<f64>::zeros(f.raw_dim());

        group.bench_with_input(
            criterion::BenchmarkId::from_parameter(size),
            size,
            |b, &_n| b.iter(|| transformer.qdht(black_box(&f), Axis(0))),
        );
        group.bench_with_input(criterion::BenchmarkId::new("into", size), size, |b, &_n| {
            b.iter(|| {
                transformer.qdht_into(black_box(&f), Axis(0), black_box(&mut out));
            });
        });
    }
    group.finish();
}

fn bench_transforming1d_complex(c: &mut Criterion) {
    use num_complex::Complex;

    let mut group = c.benchmark_group("qdht1d_complex");

    for size in &[256, 1024] {
        let transformer = HankelTransform::new(0, 10.0, *size).unwrap();
        let r = transformer.radius();
        let f = r.mapv(|rad| Complex::new((-rad * rad).exp(), 0.1));
        let mut out = ndarray::Array1::<Complex<f64>>::zeros(f.raw_dim());

        group.bench_with_input(
            criterion::BenchmarkId::from_parameter(size),
            size,
            |b, &_n| b.iter(|| transformer.qdht(black_box(&f), Axis(0))),
        );
        group.bench_with_input(criterion::BenchmarkId::new("into", size), size, |b, &_n| {
            b.iter(|| {
                transformer.qdht_into(black_box(&f), Axis(0), black_box(&mut out));
            });
        });
    }
    group.finish();
}

fn bench_transforming2d(c: &mut Criterion) {
    let mut group = c.benchmark_group("qdht2d");

    for size in &[256, 1024] {
        let transformer = HankelTransform::new(0, 10.0, *size).unwrap();
        let r = transformer.radius();
        let mut f = ndarray::Array2::<f64>::zeros((100, *size));
        for mut row in f.rows_mut() {
            row.assign(&r.mapv(|rad| (-rad * rad).exp()));
        }
        let mut out = ndarray::Array2::<f64>::zeros(f.raw_dim());

        group.bench_with_input(
            criterion::BenchmarkId::from_parameter(size),
            size,
            |b, &_n| b.iter(|| transformer.qdht(black_box(&f), Axis(1))),
        );
        group.bench_with_input(criterion::BenchmarkId::new("into", size), size, |b, &_n| {
            b.iter(|| {
                transformer.qdht_into(black_box(&f), Axis(1), black_box(&mut out));
            });
        });
    }
    group.finish();
}

fn bench_transforming3d(c: &mut Criterion) {
    let mut group = c.benchmark_group("qdht3d");

    for size in &[256] {
        let transformer = HankelTransform::new(0, 10.0, *size).unwrap();
        let r = transformer.radius();
        let mut f = ndarray::Array3::<f64>::zeros((10, 10, *size));
        // Fill all rows along the last axis with the same function
        for mut row in f.rows_mut() {
            row.assign(&r.mapv(|rad| (-rad * rad).exp()));
        }
        let mut out = ndarray::Array3::<f64>::zeros(f.raw_dim());

        group.bench_with_input(
            criterion::BenchmarkId::from_parameter(size),
            size,
            |b, &_n| b.iter(|| transformer.qdht(black_box(&f), Axis(2))),
        );
        group.bench_with_input(criterion::BenchmarkId::new("into", size), size, |b, &_n| {
            b.iter(|| {
                transformer.qdht_into(black_box(&f), Axis(2), black_box(&mut out));
            });
        });
    }
    group.finish();
}

fn bench_transforming3d_middle_axis(c: &mut Criterion) {
    let mut group = c.benchmark_group("qdht3d_middle_axis");

    for size in &[256] {
        let transformer = HankelTransform::new(0, 10.0, *size).unwrap();
        let r = transformer.radius();
        let mut f = ndarray::Array3::<f64>::zeros((10, *size, 10));
        let profile = r.mapv(|rad| (-rad * rad).exp());
        for mut lane in f.lanes_mut(Axis(1)) {
            lane.assign(&profile);
        }
        let mut out = ndarray::Array3::<f64>::zeros(f.raw_dim());

        group.bench_with_input(
            criterion::BenchmarkId::from_parameter(size),
            size,
            |b, &_n| b.iter(|| transformer.qdht(black_box(&f), Axis(1))),
        );
        group.bench_with_input(criterion::BenchmarkId::new("into", size), size, |b, &_n| {
            b.iter(|| {
                transformer.qdht_into(black_box(&f), Axis(1), black_box(&mut out));
            });
        });
    }
    group.finish();
}

fn bench_roundtrip_f64(c: &mut Criterion) {
    let mut group = c.benchmark_group("roundtrip_10x");
    const STEPS: usize = 10;

    // 1D ping-pong (small buffer: tests allocation overhead vs compute)
    {
        let transformer = HankelTransform::new(0, 10.0, 256).unwrap();
        let r = transformer.radius();
        let f0 = r.mapv(|rad| (-rad * rad).exp());

        group.bench_function("1d_256_alloc", |b| {
            b.iter(|| {
                let mut cur = f0.clone();
                for _ in 0..STEPS {
                    let fv = transformer.qdht(black_box(&cur), Axis(0));
                    cur = transformer.iqdht(black_box(&fv), Axis(0));
                }
                cur
            });
        });

        let mut buf_r = ndarray::Array1::<f64>::zeros(f0.raw_dim());
        let mut buf_v = ndarray::Array1::<f64>::zeros(f0.raw_dim());
        group.bench_function("1d_256_into", |b| {
            b.iter(|| {
                buf_r.assign(&f0);
                for _ in 0..STEPS {
                    transformer.qdht_into(black_box(&buf_r), Axis(0), black_box(&mut buf_v));
                    transformer.iqdht_into(black_box(&buf_v), Axis(0), black_box(&mut buf_r));
                }
                black_box(&buf_r);
            });
        });
    }

    // 2D ping-pong (larger buffer: 100 x 1024 = ~800 KB per buffer)
    {
        let transformer = HankelTransform::new(0, 10.0, 1024).unwrap();
        let r = transformer.radius();
        let mut f0 = ndarray::Array2::<f64>::zeros((100, 1024));
        for mut row in f0.rows_mut() {
            row.assign(&r.mapv(|rad| (-rad * rad).exp()));
        }

        group.bench_function("2d_100x1024_alloc", |b| {
            b.iter(|| {
                let mut cur = f0.clone();
                for _ in 0..STEPS {
                    let fv = transformer.qdht(black_box(&cur), Axis(1));
                    cur = transformer.iqdht(black_box(&fv), Axis(1));
                }
                cur
            });
        });

        let mut buf_r = ndarray::Array2::<f64>::zeros(f0.raw_dim());
        let mut buf_v = ndarray::Array2::<f64>::zeros(f0.raw_dim());
        group.bench_function("2d_100x1024_into", |b| {
            b.iter(|| {
                buf_r.assign(&f0);
                for _ in 0..STEPS {
                    transformer.qdht_into(black_box(&buf_r), Axis(1), black_box(&mut buf_v));
                    transformer.iqdht_into(black_box(&buf_v), Axis(1), black_box(&mut buf_r));
                }
                black_box(&buf_r);
            });
        });
    }

    group.finish();
}

fn bench_transforming2d_complex_axis1(c: &mut Criterion) {
    use num_complex::Complex;

    let mut group = c.benchmark_group("qdht2d_complex_axis1");

    for size in &[256, 1024] {
        let transformer = HankelTransform::new(0, 10.0, *size).unwrap();
        let r = transformer.radius();
        let mut f = ndarray::Array2::<Complex<f64>>::zeros((100, *size));
        for mut row in f.rows_mut() {
            row.assign(&r.mapv(|rad| Complex::new((-rad * rad).exp(), 0.1)));
        }
        let mut out = ndarray::Array2::<Complex<f64>>::zeros(f.raw_dim());

        group.bench_with_input(
            criterion::BenchmarkId::from_parameter(size),
            size,
            |b, &_n| b.iter(|| transformer.qdht(black_box(&f), Axis(1))),
        );
        group.bench_with_input(criterion::BenchmarkId::new("into", size), size, |b, &_n| {
            b.iter(|| {
                transformer.qdht_into(black_box(&f), Axis(1), black_box(&mut out));
            });
        });
    }
    group.finish();
}

fn bench_beam_batch(c: &mut Criterion) {
    use num_complex::Complex;

    let mut group = c.benchmark_group("beam_batch_2048x128");
    let transformer = HankelTransform::new(0, 10.0, 2048).unwrap();
    let r = transformer.radius();
    let mut f = ndarray::Array2::<Complex<f64>>::zeros((2048, 128));
    for mut col in f.columns_mut() {
        col.assign(&r.mapv(|rad| Complex::new((-rad * rad).exp(), 0.1)));
    }
    let mut out = ndarray::Array2::<Complex<f64>>::zeros(f.raw_dim());

    group.bench_function("iqdht_2d", |b| {
        b.iter(|| transformer.iqdht(black_box(&f), Axis(0)));
    });
    group.bench_function("iqdht_2d_into", |b| {
        b.iter(|| {
            transformer.iqdht_into(black_box(&f), Axis(0), black_box(&mut out));
        });
    });

    group.finish();
}

criterion_group!(
    benches,
    bench_creation,
    bench_transforming,
    bench_transforming1d_complex,
    bench_transforming2d,
    bench_transforming2d_complex_axis1,
    bench_transforming3d,
    bench_transforming3d_middle_axis,
    bench_roundtrip_f64,
    bench_beam_batch
);
criterion_main!(benches);
