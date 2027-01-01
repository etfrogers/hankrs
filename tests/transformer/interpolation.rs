use super::*;

#[apply(smooth_shapes)]
#[rstest]
#[trace]
fn test_round_trip_r_interpolation(
    shape: Shape,
    radius: Array1<f64>,
    #[values(0, 1, 2, 3, 4)] order_ind: usize,
) {
    let transformer = &TRANSFORMERS[order_ind];
    // the function must be smoothish for interpolation to work. Random every point doesn't work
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
    let transformer = &TRANSFORMERS[order_ind];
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

#[apply(smooth_shapes)]
#[rstest]
fn test_round_trip_r_interpolation_2d(
    shape: Shape,
    radius: Array1<f64>,
    #[values(0, 1, 2, 3, 4)] order_ind: usize,
    #[values(0, 1)] axis: usize,
) {
    let transformer = &TRANSFORMERS[order_ind];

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

#[test]
fn test_complex_spline_layouts_match_real_imag() {
    use hankrs::HankelScalar;
    use ndarray::{Array3, ShapeBuilder, s};

    let x0 = Array1::<f64>::linspace(0.0, 5.0, 64);
    let x = Array1::<f64>::linspace(0.05, 4.95, 48);

    // 1D
    let c1 = x0.mapv(|r| Complex64::new(r.sin(), (2.0 * r).cos()));
    let out1 = Complex64::spline(&x0, &c1, &x, Axis(0));
    let exp1_re = f64::spline(&x0, &c1.mapv(|c| c.re), &x, Axis(0));
    let exp1_im = f64::spline(&x0, &c1.mapv(|c| c.im), &x, Axis(0));
    assert_arrays_equal(out1.mapv(|c| c.re).iter(), exp1_re.iter(), 1e-14, 1e-14);
    assert_arrays_equal(out1.mapv(|c| c.im).iter(), exp1_im.iter(), 1e-14, 1e-14);

    // 2D C-order, F-order, and strided view across Axis(0) and Axis(1)
    for axis in [Axis(0), Axis(1)] {
        let shape = if axis == Axis(0) { (64, 12) } else { (12, 64) };
        #[allow(clippy::cast_precision_loss)]
        let c2_c = Array2::from_shape_fn(shape, |(i, j)| {
            Complex64::new(
                (i as f64 * 0.1).sin() + j as f64,
                (i as f64 * 0.2).cos() - j as f64,
            )
        });
        let mut c2_f = Array2::zeros(shape.f());
        c2_f.assign(&c2_c);

        let exp_re = f64::spline(&x0, &c2_c.mapv(|c| c.re), &x, axis);
        let exp_im = f64::spline(&x0, &c2_c.mapv(|c| c.im), &x, axis);

        for arr in [&c2_c, &c2_f] {
            let out = Complex64::spline(&x0, arr, &x, axis);
            assert_arrays_equal(out.mapv(|c| c.re).iter(), exp_re.iter(), 1e-14, 1e-14);
            assert_arrays_equal(out.mapv(|c| c.im).iter(), exp_im.iter(), 1e-14, 1e-14);
        }

        // Non-contiguous strided slice (exercises fallback path)
        let sliced = if axis == Axis(0) {
            c2_c.slice(s![.., ..;2])
        } else {
            c2_c.slice(s![..;2, ..])
        };
        assert!(sliced.as_slice().is_none() && sliced.t().as_slice().is_none());
        let out_s = Complex64::spline(&x0, &sliced, &x, axis);
        let exp_s_re = f64::spline(&x0, &sliced.mapv(|c| c.re), &x, axis);
        let exp_s_im = f64::spline(&x0, &sliced.mapv(|c| c.im), &x, axis);
        assert_arrays_equal(out_s.mapv(|c| c.re).iter(), exp_s_re.iter(), 1e-14, 1e-14);
        assert_arrays_equal(out_s.mapv(|c| c.im).iter(), exp_s_im.iter(), 1e-14, 1e-14);
    }

    // 3D C-order and F-order across Axis(0), Axis(1), Axis(2)
    for (ax_idx, shape) in [(0, (64, 5, 4)), (1, (5, 64, 4)), (2, (5, 4, 64))] {
        let axis = Axis(ax_idx);
        #[allow(clippy::cast_precision_loss)]
        let c3_c = Array3::from_shape_fn(shape, |(i, j, k)| {
            Complex64::new(
                (i + 2 * j + 3 * k) as f64 * 0.05,
                ((i * j + k) as f64 * 0.07).cos(),
            )
        });
        let mut c3_f = Array3::zeros(shape.f());
        c3_f.assign(&c3_c);

        let exp_re = f64::spline(&x0, &c3_c.mapv(|c| c.re), &x, axis);
        let exp_im = f64::spline(&x0, &c3_c.mapv(|c| c.im), &x, axis);

        for arr in [&c3_c, &c3_f] {
            let out = Complex64::spline(&x0, arr, &x, axis);
            assert!(out.is_standard_layout());
            assert_arrays_equal(out.mapv(|c| c.re).iter(), exp_re.iter(), 1e-14, 1e-14);
            assert_arrays_equal(out.mapv(|c| c.im).iter(), exp_im.iter(), 1e-14, 1e-14);
        }
    }
}
