use super::*;

#[rstest]
fn test_round_trip(transformer_zero_order: &HankelTransform) {
    let fun = random_array_like(&transformer_zero_order.radius());
    let ht = transformer_zero_order.qdht(&fun, Axis(0));
    let reconstructed = transformer_zero_order.iqdht(&ht, Axis(0));
    assert_relative_eq!(
        fun.as_slice().unwrap(),
        reconstructed.as_slice().unwrap(),
        max_relative = -1.0,
        epsilon = 1e-9
    );
}

#[rstest]
fn test_round_trip_2d(
    #[values(0, 1)] axis: usize,
    #[values(1, 100, 27)] two_d_size: usize,
    #[values(0, 1, 2, 3, 4)] order_ind: usize,
) {
    let transformer = &TRANSFORMERS[order_ind];

    let mut dims = [two_d_size, two_d_size];
    dims[axis] = transformer.radius().len();
    let func = random_array(Dim(dims));
    let ht = transformer.qdht(&func, Axis(axis));
    let reconstructed = transformer.iqdht(&ht, Axis(axis));
    assert_arrays_equal(&func, &reconstructed, 1e-8, 1e-8);
}

#[rstest]
fn test_round_trip_3d(
    #[values(0, 1)] axis: usize,
    #[values(1, 100, 27)] two_d_size: usize,
    #[values(0, 1, 2, 3, 4)] order_ind: usize,
) {
    let transformer = &TRANSFORMERS[order_ind];
    let mut dims = [two_d_size, two_d_size, two_d_size];
    dims[axis] = transformer.radius().len();
    let func = random_array(Dim(dims));
    let ht = transformer.qdht(&func, Axis(axis));
    let reconstructed = transformer.iqdht(&ht, Axis(axis));
    assert_arrays_equal(&func, &reconstructed, 1e-8, 1e-8);
}

#[rstest]
fn test_round_trip_2d_complex(
    #[values(0, 1)] axis: usize,
    #[values(1, 100, 27)] two_d_size: usize,
    #[values(0, 1, 2, 3, 4)] order_ind: usize,
) {
    let transformer = &TRANSFORMERS[order_ind];

    let mut dims = [two_d_size, two_d_size];
    dims[axis] = transformer.radius().len();
    let re = random_array(Dim(dims));
    let im = random_array(Dim(dims));
    let func = Zip::from(&re)
        .and(&im)
        .map_collect(|&r, &i| Complex64::new(r, i));

    let ht = transformer.qdht(&func, Axis(axis));
    let reconstructed = transformer.iqdht(&ht, Axis(axis));

    assert_arrays_equal(
        &func.mapv(|c| c.re),
        &reconstructed.mapv(|c| c.re),
        1e-8,
        1e-8,
    );
    assert_arrays_equal(
        &func.mapv(|c| c.im),
        &reconstructed.mapv(|c| c.im),
        1e-8,
        1e-8,
    );
}

#[rstest]
fn test_2d_vs_1d_consistency_complex(
    #[values(0, 1)] axis: usize,
    #[values(0, 1, 2)] order_ind: usize,
) {
    let transformer = &TRANSFORMERS[order_ind];
    let mut dims = [16, 16];
    dims[axis] = transformer.radius().len();
    let re = random_array(Dim(dims));
    let im = random_array(Dim(dims));
    let func_2d = Zip::from(&re)
        .and(&im)
        .map_collect(|&r, &i| Complex64::new(r, i));

    // 2D fast path
    let ht_2d = transformer.qdht(&func_2d, Axis(axis));
    let iht_2d = transformer.iqdht(&func_2d, Axis(axis));

    // 1D line-by-line reference
    let mut expected_ht = Array2::<Complex64>::zeros(func_2d.raw_dim());
    let mut expected_iht = Array2::<Complex64>::zeros(func_2d.raw_dim());
    for (line_in, mut line_out) in func_2d
        .lanes(Axis(axis))
        .into_iter()
        .zip(expected_ht.lanes_mut(Axis(axis)))
    {
        line_out.assign(&transformer.qdht(&line_in.to_owned(), Axis(0)));
    }
    for (line_in, mut line_out) in func_2d
        .lanes(Axis(axis))
        .into_iter()
        .zip(expected_iht.lanes_mut(Axis(axis)))
    {
        line_out.assign(&transformer.iqdht(&line_in.to_owned(), Axis(0)));
    }

    assert_arrays_equal(
        &ht_2d.mapv(|c| c.re),
        &expected_ht.mapv(|c| c.re),
        1e-10,
        1e-10,
    );
    assert_arrays_equal(
        &ht_2d.mapv(|c| c.im),
        &expected_ht.mapv(|c| c.im),
        1e-10,
        1e-10,
    );
    assert_arrays_equal(
        &iht_2d.mapv(|c| c.re),
        &expected_iht.mapv(|c| c.re),
        1e-10,
        1e-10,
    );
    assert_arrays_equal(
        &iht_2d.mapv(|c| c.im),
        &expected_iht.mapv(|c| c.im),
        1e-10,
        1e-10,
    );
}

#[rstest]
fn test_round_trip_3d_complex(
    #[values(0, 1, 2)] axis: usize,
    #[values(1, 10)] size: usize,
    #[values(0, 1)] order_ind: usize,
) {
    let transformer = &TRANSFORMERS[order_ind];
    let mut dims = [size, size, size];
    dims[axis] = transformer.radius().len();
    let re = random_array(Dim(dims));
    let im = random_array(Dim(dims));
    let func = Zip::from(&re)
        .and(&im)
        .map_collect(|&r, &i| Complex64::new(r, i));
    let ht = transformer.qdht(&func, Axis(axis));
    let reconstructed = transformer.iqdht(&ht, Axis(axis));
    assert_arrays_equal(
        &func.mapv(|c| c.re),
        &reconstructed.mapv(|c| c.re),
        1e-8,
        1e-8,
    );
    assert_arrays_equal(
        &func.mapv(|c| c.im),
        &reconstructed.mapv(|c| c.im),
        1e-8,
        1e-8,
    );
}

#[test]
fn test_qdht_iqdht_into_overwrites_nan_f64() {
    let transformer = HankelTransform::new(0, 10.0, 64).unwrap();
    let r = transformer.radius();
    let f1d = r.mapv(|rad| (-rad * rad).exp());

    // 1D: pre-fill output buffers with NaN to ensure beta = 0.0 overwrites cleanly
    let mut fv1d = Array1::from_elem(f1d.raw_dim(), f64::NAN);
    let mut fr1d = Array1::from_elem(f1d.raw_dim(), f64::NAN);
    transformer.qdht_into(&f1d, Axis(0), &mut fv1d);
    transformer.iqdht_into(&fv1d, Axis(0), &mut fr1d);

    let expected_fv1d = transformer.qdht(&f1d, Axis(0));
    assert_arrays_equal(&expected_fv1d, &fv1d, 1e-12, 1e-12);
    assert_arrays_equal(&f1d, &fr1d, 1e-10, 1e-10);

    // 2D along both Axis(0) and Axis(1)
    let scale = Array1::linspace(0.5, 2.0, 7);
    for (axis, f2d) in [
        (Axis(0), outer(&f1d, &scale)),
        (Axis(1), outer(&scale, &f1d)),
    ] {
        let mut fv2d = Array2::from_elem(f2d.raw_dim(), f64::NAN);
        let mut fr2d = Array2::from_elem(f2d.raw_dim(), f64::NAN);
        transformer.qdht_into(&f2d, axis, &mut fv2d);
        transformer.iqdht_into(&fv2d, axis, &mut fr2d);

        let expected_fv2d = transformer.qdht(&f2d, axis);
        assert_arrays_equal(&expected_fv2d, &fv2d, 1e-12, 1e-12);
        assert_arrays_equal(&f2d, &fr2d, 1e-10, 1e-10);
    }
}

#[test]
fn test_qdht_iqdht_into_overwrites_nan_complex() {
    let transformer = HankelTransform::new(0, 10.0, 64).unwrap();
    let r = transformer.radius();
    let f1d = r.mapv(|rad| Complex64::new((-rad * rad).exp(), 0.5 * (-0.5 * rad * rad).exp()));
    let nan = Complex64::new(f64::NAN, f64::NAN);

    // 1D
    let mut fv1d = Array1::from_elem(f1d.raw_dim(), nan);
    let mut fr1d = Array1::from_elem(f1d.raw_dim(), nan);
    transformer.qdht_into(&f1d, Axis(0), &mut fv1d);
    transformer.iqdht_into(&fv1d, Axis(0), &mut fr1d);

    let expected_fv1d = transformer.qdht(&f1d, Axis(0));
    assert_arrays_equal(
        &expected_fv1d.mapv(|c| c.re),
        &fv1d.mapv(|c| c.re),
        1e-12,
        1e-12,
    );
    assert_arrays_equal(
        &expected_fv1d.mapv(|c| c.im),
        &fv1d.mapv(|c| c.im),
        1e-12,
        1e-12,
    );
    assert_arrays_equal(&f1d.mapv(|c| c.re), &fr1d.mapv(|c| c.re), 1e-10, 1e-10);
    assert_arrays_equal(&f1d.mapv(|c| c.im), &fr1d.mapv(|c| c.im), 1e-10, 1e-10);

    // 2D along both Axis(0) and Axis(1)
    let scale = Array1::linspace(0.5, 2.0, 7).mapv(|x| Complex64::new(x, -0.25 * x));
    for (axis, f2d) in [
        (Axis(0), outer_complex(&f1d, &scale)),
        (Axis(1), outer_complex(&scale, &f1d)),
    ] {
        let mut fv2d = Array2::from_elem(f2d.raw_dim(), nan);
        let mut fr2d = Array2::from_elem(f2d.raw_dim(), nan);
        transformer.qdht_into(&f2d, axis, &mut fv2d);
        transformer.iqdht_into(&fv2d, axis, &mut fr2d);

        let expected_fv2d = transformer.qdht(&f2d, axis);
        assert_arrays_equal(
            &expected_fv2d.mapv(|c| c.re),
            &fv2d.mapv(|c| c.re),
            1e-12,
            1e-12,
        );
        assert_arrays_equal(
            &expected_fv2d.mapv(|c| c.im),
            &fv2d.mapv(|c| c.im),
            1e-12,
            1e-12,
        );
        assert_arrays_equal(&f2d.mapv(|c| c.re), &fr2d.mapv(|c| c.re), 1e-10, 1e-10);
        assert_arrays_equal(&f2d.mapv(|c| c.im), &fr2d.mapv(|c| c.im), 1e-10, 1e-10);
    }
}

#[test]
fn test_qdht_into_non_contiguous_complex() {
    use ndarray::s;

    let transformer = HankelTransform::new(0, 10.0, 64).unwrap();
    let r = transformer.radius();
    let f1d = r.mapv(|rad| Complex64::new((-rad * rad).exp(), 0.3 * (-0.5 * rad * rad).exp()));
    let scale = Array1::linspace(0.5, 2.0, 10).mapv(|x| Complex64::new(x, -0.2 * x));
    let nan = Complex64::new(f64::NAN, f64::NAN);

    // 1. Transposed (F-order, non-C-contiguous) 2D input and output along Axis(0)
    let base_axis0 = outer_complex(&f1d, &scale)
        .as_standard_layout()
        .into_owned(); // (64, 10) C-order
    let expected_ax0_fv = transformer.qdht(&base_axis0, Axis(0));

    let f_transposed_backing = outer_complex(&scale, &f1d)
        .as_standard_layout()
        .into_owned();
    let f_f_order = f_transposed_backing.t(); // (64, 10), as_slice() == None
    assert!(f_f_order.as_slice().is_none());

    let mut out_backing = Array2::from_elem((10, 64), nan);
    let mut out_f_order = out_backing.view_mut().reversed_axes(); // (64, 10), as_slice_mut() == None
    assert!(out_f_order.as_slice_mut().is_none());

    transformer.qdht_into(&f_f_order, Axis(0), &mut out_f_order);
    assert_arrays_equal(
        &expected_ax0_fv.mapv(|c| c.re),
        &out_f_order.mapv(|c| c.re),
        1e-12,
        1e-12,
    );
    assert_arrays_equal(
        &expected_ax0_fv.mapv(|c| c.im),
        &out_f_order.mapv(|c| c.im),
        1e-12,
        1e-12,
    );

    let mut roundtrip_backing = Array2::from_elem((10, 64), nan);
    let mut roundtrip_f_order = roundtrip_backing.view_mut().reversed_axes();
    transformer.iqdht_into(&out_f_order, Axis(0), &mut roundtrip_f_order);
    assert_arrays_equal(
        &base_axis0.mapv(|c| c.re),
        &roundtrip_f_order.mapv(|c| c.re),
        1e-10,
        1e-10,
    );
    assert_arrays_equal(
        &base_axis0.mapv(|c| c.im),
        &roundtrip_f_order.mapv(|c| c.im),
        1e-10,
        1e-10,
    );

    // 2. Strided-sliced 2D along Axis(1): (5, 64) taking every 2nd row of (10, 64)
    let f_strided_ax1 = f_transposed_backing.slice(s![..;2, ..]);
    assert!(f_strided_ax1.as_slice().is_none());
    let expected_ax1_fv = transformer.qdht(&f_strided_ax1.to_owned(), Axis(1));

    let mut out_strided_backing = Array2::from_elem((10, 64), nan);
    let mut out_strided_ax1 = out_strided_backing.slice_mut(s![..;2, ..]);
    transformer.qdht_into(&f_strided_ax1, Axis(1), &mut out_strided_ax1);
    assert_arrays_equal(
        &expected_ax1_fv.mapv(|c| c.re),
        &out_strided_ax1.mapv(|c| c.re),
        1e-12,
        1e-12,
    );
    assert_arrays_equal(
        &expected_ax1_fv.mapv(|c| c.im),
        &out_strided_ax1.mapv(|c| c.im),
        1e-12,
        1e-12,
    );

    let mut rt_strided_backing = Array2::from_elem((10, 64), nan);
    let mut rt_strided_ax1 = rt_strided_backing.slice_mut(s![..;2, ..]);
    transformer.iqdht_into(&out_strided_ax1, Axis(1), &mut rt_strided_ax1);
    assert_arrays_equal(
        &f_strided_ax1.mapv(|c| c.re),
        &rt_strided_ax1.mapv(|c| c.re),
        1e-10,
        1e-10,
    );
    assert_arrays_equal(
        &f_strided_ax1.mapv(|c| c.im),
        &rt_strided_ax1.mapv(|c| c.im),
        1e-10,
        1e-10,
    );

    // 3. Strided 1D complex view (column of a C-order 2D array)
    let col_view = base_axis0.column(3);
    assert!(col_view.as_slice().is_none());
    let mut col_out_backing = Array2::from_elem((64, 10), nan);
    let mut col_out = col_out_backing.column_mut(3);
    transformer.qdht_into(&col_view, Axis(0), &mut col_out);
    let expected_col = transformer.qdht(&col_view.to_owned(), Axis(0));
    assert_arrays_equal(
        &expected_col.mapv(|c| c.re),
        &col_out.mapv(|c| c.re),
        1e-12,
        1e-12,
    );
    assert_arrays_equal(
        &expected_col.mapv(|c| c.im),
        &col_out.mapv(|c| c.im),
        1e-12,
        1e-12,
    );
}

#[rstest]
fn test_qdht_into_3d_all_axes(#[values(0, 1, 2)] axis: usize) {
    let n = 64;
    let transformer = HankelTransform::new(0, 10.0, n).unwrap();
    let r = transformer.radius();
    let f1d = r.mapv(|rad| (-rad * rad).exp());
    let f1d_c = r.mapv(|rad| Complex64::new((-rad * rad).exp(), 0.4 * (-0.5 * rad * rad).exp()));

    let shape = match axis {
        0 => (n, 3, 4),
        1 => (3, n, 4),
        2 => (3, 4, n),
        _ => unreachable!(),
    };

    // Build C-contiguous 3D f64 and Complex64 arrays
    let mut f3d_real = ndarray::Array3::<f64>::zeros(shape);
    for (idx, mut lane) in f3d_real.lanes_mut(Axis(axis)).into_iter().enumerate() {
        let factor = 0.5 + 0.1 * idx as f64;
        lane.assign(&(&f1d * factor));
    }

    let mut f3d_complex = ndarray::Array3::<Complex64>::zeros(shape);
    for (idx, mut lane) in f3d_complex.lanes_mut(Axis(axis)).into_iter().enumerate() {
        let factor = Complex64::new(0.5 + 0.1 * idx as f64, -0.05 * idx as f64);
        lane.assign(&f1d_c.mapv(|c| c * factor));
    }

    // C-contiguous 3D f64 (exercises outer==1, middle axis, and inner==1 in 2D compaction)
    let mut fv_real = ndarray::Array3::from_elem(shape, f64::NAN);
    let mut fr_real = ndarray::Array3::from_elem(shape, f64::NAN);
    transformer.qdht_into(&f3d_real, Axis(axis), &mut fv_real);
    transformer.iqdht_into(&fv_real, Axis(axis), &mut fr_real);
    assert_arrays_equal(&f3d_real, &fr_real, 1e-10, 1e-10);

    // C-contiguous 3D Complex64
    let nan = Complex64::new(f64::NAN, f64::NAN);
    let mut fv_c = ndarray::Array3::from_elem(shape, nan);
    let mut fr_c = ndarray::Array3::from_elem(shape, nan);
    transformer.qdht_into(&f3d_complex, Axis(axis), &mut fv_c);
    transformer.iqdht_into(&fv_c, Axis(axis), &mut fr_c);
    assert_arrays_equal(
        &f3d_complex.mapv(|c| c.re),
        &fr_c.mapv(|c| c.re),
        1e-10,
        1e-10,
    );
    assert_arrays_equal(
        &f3d_complex.mapv(|c| c.im),
        &fr_c.mapv(|c| c.im),
        1e-10,
        1e-10,
    );

    // Non-contiguous (reversed-axes / F-order) 3D Complex64 (exercises transform_by_lines_into)
    let rev_shape = (shape.2, shape.1, shape.0);
    let f3d_c_rev_backing = f3d_complex
        .view()
        .reversed_axes()
        .as_standard_layout()
        .into_owned();
    let f3d_c_f_order = f3d_c_rev_backing.view().reversed_axes();
    assert!(f3d_c_f_order.as_slice().is_none());

    let mut fv_c_backing = ndarray::Array3::from_elem(rev_shape, nan);
    let mut fv_c_f_order = fv_c_backing.view_mut().reversed_axes();
    transformer.qdht_into(&f3d_c_f_order, Axis(axis), &mut fv_c_f_order);
    assert_arrays_equal(
        &fv_c.mapv(|c| c.re),
        &fv_c_f_order.mapv(|c| c.re),
        1e-12,
        1e-12,
    );
    assert_arrays_equal(
        &fv_c.mapv(|c| c.im),
        &fv_c_f_order.mapv(|c| c.im),
        1e-12,
        1e-12,
    );
}
