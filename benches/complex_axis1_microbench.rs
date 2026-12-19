#[cfg(feature = "blas")]
extern crate blas_src;

use criterion::{BenchmarkId, Criterion, criterion_group, criterion_main};
use hankrs::HankelTransform;
use ndarray::linalg::general_mat_mul;
use ndarray::{Array2, ArrayRef2, ArrayView3, ArrayViewMut3, Axis, Zip};
use num_complex::Complex64;
use std::hint::black_box;

/// Candidate 1: Zero-allocation strided `(m, n, 2)` bytemuck views, sequential `general_mat_mul`.
fn axis1_strided_seq(
    matrix: &ArrayRef2<f64>,
    input: &ArrayRef2<Complex64>,
    scaling: f64,
    out: &mut ArrayRef2<Complex64>,
) {
    let in_slice = input.as_slice().expect("C-contiguous input");
    let out_slice = out.as_slice_mut().expect("C-contiguous output");
    let (m, n) = input.dim();

    let in_3d = ArrayView3::from_shape((m, n, 2), bytemuck::cast_slice(in_slice)).unwrap();
    let in_re = in_3d.index_axis(Axis(2), 0);
    let in_im = in_3d.index_axis(Axis(2), 1);

    let out_3d =
        ArrayViewMut3::from_shape((m, n, 2), bytemuck::cast_slice_mut(out_slice)).unwrap();
    let (out_re_3d, out_im_3d) = out_3d.split_at(Axis(2), 1);
    let mut out_re = out_re_3d.index_axis_move(Axis(2), 0);
    let mut out_im = out_im_3d.index_axis_move(Axis(2), 0);

    let matrix_t = matrix.t();
    general_mat_mul(scaling, &in_re, &matrix_t, 0.0, &mut out_re);
    general_mat_mul(scaling, &in_im, &matrix_t, 0.0, &mut out_im);
}

/// Candidate 2: Zero-allocation strided `(m, n, 2)` bytemuck views, parallelized with `rayon::join`.
fn axis1_strided_rayon(
    matrix: &ArrayRef2<f64>,
    input: &ArrayRef2<Complex64>,
    scaling: f64,
    out: &mut ArrayRef2<Complex64>,
) {
    let in_slice = input.as_slice().expect("C-contiguous input");
    let out_slice = out.as_slice_mut().expect("C-contiguous output");
    let (m, n) = input.dim();

    let in_3d = ArrayView3::from_shape((m, n, 2), bytemuck::cast_slice(in_slice)).unwrap();
    let in_re = in_3d.index_axis(Axis(2), 0);
    let in_im = in_3d.index_axis(Axis(2), 1);

    let out_3d =
        ArrayViewMut3::from_shape((m, n, 2), bytemuck::cast_slice_mut(out_slice)).unwrap();
    let (out_re_3d, out_im_3d) = out_3d.split_at(Axis(2), 1);
    let mut out_re = out_re_3d.index_axis_move(Axis(2), 0);
    let mut out_im = out_im_3d.index_axis_move(Axis(2), 0);

    let matrix_t = matrix.t();
    rayon::join(
        || general_mat_mul(scaling, &in_re, &matrix_t, 0.0, &mut out_re),
        || general_mat_mul(scaling, &in_im, &matrix_t, 0.0, &mut out_im),
    );
}

/// Candidate 3: Allocating contiguous unpack + parallel `.dot()` + scaling in `Zip` (current fallback).
fn axis1_unpack_dot_rayon(
    matrix: &ArrayRef2<f64>,
    input: &ArrayRef2<Complex64>,
    scaling: f64,
    out: &mut ArrayRef2<Complex64>,
) {
    let (re_in, im_in) = rayon::join(|| input.mapv(|c| c.re), || input.mapv(|c| c.im));
    let matrix_t = matrix.t();
    let (re_out, im_out) = rayon::join(|| re_in.dot(&matrix_t), || im_in.dot(&matrix_t));
    Zip::from(&re_out)
        .and(&im_out)
        .and(out)
        .for_each(|&re, &im, o| *o = Complex64::new(re * scaling, im * scaling));
}

/// Candidate 4: Allocating contiguous unpack + parallel `general_mat_mul` with fused `scaling`.
fn axis1_unpack_gemm_rayon(
    matrix: &ArrayRef2<f64>,
    input: &ArrayRef2<Complex64>,
    scaling: f64,
    out: &mut ArrayRef2<Complex64>,
) {
    let (re_in, im_in) = rayon::join(|| input.mapv(|c| c.re), || input.mapv(|c| c.im));
    let matrix_t = matrix.t();
    let (mut re_out, mut im_out) = (Array2::zeros(input.raw_dim()), Array2::zeros(input.raw_dim()));
    rayon::join(
        || general_mat_mul(scaling, &re_in, &matrix_t, 0.0, &mut re_out),
        || general_mat_mul(scaling, &im_in, &matrix_t, 0.0, &mut im_out),
    );
    Zip::from(&re_out)
        .and(&im_out)
        .and(out)
        .for_each(|&re, &im, o| *o = Complex64::new(re, im));
}

fn verify_equivalent(matrix: &ArrayRef2<f64>, input: &ArrayRef2<Complex64>, scaling: f64) {
    let mut ref_out = Array2::zeros(input.raw_dim());
    axis1_unpack_dot_rayon(matrix, input, scaling, &mut ref_out);

    for (name, f) in [
        (
            "strided_seq",
            axis1_strided_seq as fn(&ArrayRef2<f64>, &ArrayRef2<Complex64>, f64, &mut ArrayRef2<Complex64>),
        ),
        ("strided_rayon", axis1_strided_rayon),
        ("unpack_gemm_rayon", axis1_unpack_gemm_rayon),
    ] {
        let mut out = Array2::from_elem(input.raw_dim(), Complex64::new(f64::NAN, f64::NAN));
        f(matrix, input, scaling, &mut out);
        for (a, b) in out.iter().zip(ref_out.iter()) {
            assert!(
                (a - b).norm() < 1e-10,
                "Candidate {name} disagreed with reference: {a} vs {b}"
            );
        }
    }
}

fn bench_complex_axis1(c: &mut Criterion) {
    let mut group = c.benchmark_group("complex_axis1");
    let scaling = 0.75;

    for &(m, n) in &[(10, 256), (100, 256), (100, 1024), (128, 2048)] {
        let transformer = HankelTransform::new(0, 10.0, n).unwrap();
        let matrix = transformer.qdht_matrix();
        let r = transformer.radius();

        let mut input = Array2::<Complex64>::zeros((m, n));
        for (i, mut row) in input.rows_mut().into_iter().enumerate() {
            let phase = 0.1 * (i as f64);
            row.assign(&r.mapv(|rad| Complex64::new((-rad * rad).exp(), phase * (-0.5 * rad * rad).exp())));
        }

        // Sanity-check that all candidates agree before benchmarking
        verify_equivalent(&matrix, &input, scaling);

        let label = format!("{m}x{n}");
        let mut out = Array2::<Complex64>::zeros((m, n));

        group.bench_with_input(
            BenchmarkId::new("strided_seq", &label),
            &label,
            |b, _| {
                b.iter(|| {
                    axis1_strided_seq(
                        black_box(&matrix),
                        black_box(&input),
                        scaling,
                        black_box(&mut out),
                    );
                });
            },
        );

        group.bench_with_input(
            BenchmarkId::new("strided_rayon", &label),
            &label,
            |b, _| {
                b.iter(|| {
                    axis1_strided_rayon(
                        black_box(&matrix),
                        black_box(&input),
                        scaling,
                        black_box(&mut out),
                    );
                });
            },
        );

        group.bench_with_input(
            BenchmarkId::new("unpack_dot_rayon", &label),
            &label,
            |b, _| {
                b.iter(|| {
                    axis1_unpack_dot_rayon(
                        black_box(&matrix),
                        black_box(&input),
                        scaling,
                        black_box(&mut out),
                    );
                });
            },
        );

        group.bench_with_input(
            BenchmarkId::new("unpack_gemm_rayon", &label),
            &label,
            |b, _| {
                b.iter(|| {
                    axis1_unpack_gemm_rayon(
                        black_box(&matrix),
                        black_box(&input),
                        scaling,
                        black_box(&mut out),
                    );
                });
            },
        );
    }

    group.finish();
}

criterion_group!(benches, bench_complex_axis1);
criterion_main!(benches);
