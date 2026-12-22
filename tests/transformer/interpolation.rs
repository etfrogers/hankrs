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
