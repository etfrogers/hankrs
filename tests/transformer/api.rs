use super::*;

#[rstest]
fn test_getters(transformer_zero_order: &HankelTransform) {
    assert_relative_eq!(transformer_zero_order.max_radius(), 3.0);
    assert_eq!(transformer_zero_order.n_points(), 1024);
    assert_relative_eq!(
        transformer_zero_order.max_kr(),
        transformer_zero_order.max_frequency() * 2.0 * PI
    );
}

#[rstest]
fn test_transform_types_on_constructors() {
    let r = Array1::linspace(0.1, 10.0, 64);
    let k = Array1::linspace(0.1, 10.0, 64);

    assert_eq!(
        HankelTransform::new(0, 10.0, 64).unwrap().transform_type(),
        TransformType::Polar
    );
    assert_eq!(
        HankelTransform::new_from_r_grid(0, r.clone())
            .unwrap()
            .transform_type(),
        TransformType::Polar
    );
    assert_eq!(
        HankelTransform::new_from_k_grid(0, k.clone())
            .unwrap()
            .transform_type(),
        TransformType::Polar
    );

    assert_eq!(
        HankelTransform::new_spherical(0, 10.0, 64)
            .unwrap()
            .transform_type(),
        TransformType::Spherical
    );
    assert_eq!(
        HankelTransform::new_spherical_from_r_grid(0, r)
            .unwrap()
            .transform_type(),
        TransformType::Spherical
    );
    assert_eq!(
        HankelTransform::new_spherical_from_k_grid(0, k)
            .unwrap()
            .transform_type(),
        TransformType::Spherical
    );
}

#[rstest]
fn test_transform_type_display_and_to_string() {
    assert_eq!(TransformType::Polar.as_str(), "polar");
    assert_eq!(TransformType::Polar.to_string(), "polar");
    assert_eq!(format!("{}", TransformType::Polar), "polar");
    assert_eq!(format!("{:?}", TransformType::Polar), "Polar");

    assert_eq!(TransformType::Spherical.as_str(), "spherical");
    assert_eq!(TransformType::Spherical.to_string(), "spherical");
    assert_eq!(format!("{}", TransformType::Spherical), "spherical");
    assert_eq!(format!("{:?}", TransformType::Spherical), "Spherical");
}

#[rstest]
fn test_original_rk_grid() {
    let r_1d = Array1::linspace(0.0, 1.0, 10);
    let k_1d = r_1d.clone();
    let transformer = HankelTransform::new(0, 1., 10).unwrap();
    assert!(transformer.original_radial_grid().is_none());
    assert!(transformer.original_k_grid().is_none());

    let transformer_r = HankelTransform::new_from_r_grid(0, r_1d).unwrap();
    assert!(transformer_r.original_radial_grid().is_some());
    assert!(transformer_r.original_k_grid().is_none());

    let transformer_k = HankelTransform::new_from_k_grid(0, k_1d).unwrap();
    assert!(transformer_k.original_k_grid().is_some());
    assert!(transformer_k.original_radial_grid().is_none());
}

#[rstest]
fn test_debug_impl() {
    let transformer = HankelTransform::new(1, 3.0, 256).unwrap();
    let debug_str = format!("{transformer:?}");
    assert_ne!(debug_str, "");
}

#[rstest]
fn test_matrix_getters(#[values(0, 1, 2, 3, 4)] order_ind: usize) {
    let transformer = &TRANSFORMERS[order_ind];
    let n = transformer.n_points();

    // 1. Dimensions
    let t = transformer.transform_matrix();
    assert_eq!(t.dim(), (n, n));

    let m_qdht = transformer.qdht_matrix();
    assert_eq!(m_qdht.dim(), (n, n));

    let m_iqdht = transformer.iqdht_matrix();
    assert_eq!(m_iqdht.dim(), (n, n));

    let scale = transformer.iqdht_scale();
    assert!(scale > 0.0);

    // 2. Mathematical relation: M_iqdht = scale * M_qdht
    let expected_m_iqdht = &m_qdht * scale;
    assert_arrays_equal(m_iqdht.iter(), expected_m_iqdht.iter(), 1e-14, 1e-14);

    // 3. Mathematical relation: scale = (v_max / r_max)^2
    let expected_scale = (transformer.max_frequency() / transformer.max_radius()).powi(2);
    assert_relative_eq!(scale, expected_scale, max_relative = 1e-12);

    // 4. Matrix multiplication vs transform API equivalence:
    // qdht_matrix.dot(&f) == transformer.qdht(&f, Axis(0))
    let f = random_array(Dim(n));
    let qdht_from_matrix = m_qdht.dot(&f);
    let qdht_from_transformer = transformer.qdht(&f, Axis(0));
    assert_arrays_equal(
        qdht_from_matrix.iter(),
        qdht_from_transformer.iter(),
        1e-12,
        1e-12,
    );

    // iqdht_matrix.dot(&F) == transformer.iqdht(&F, Axis(0))
    let iqdht_from_matrix = m_iqdht.dot(&qdht_from_transformer);
    let iqdht_from_transformer = transformer.iqdht(&qdht_from_transformer, Axis(0));
    assert_arrays_equal(
        iqdht_from_matrix.iter(),
        iqdht_from_transformer.iter(),
        1e-12,
        1e-12,
    );
}

#[rstest]
fn test_r_creation_equivalence(
    #[values(10, 100, 512, 1024)] n_points: usize,
    #[values(0.1, 10.0, 20.0, 1e6)] max_radius: f64,
) {
    let transformer1 = HankelTransform::new(0, max_radius, n_points).unwrap();
    let r = Array1::linspace(0.0, max_radius, n_points);
    let transformer2 = HankelTransform::new_from_r_grid(0, r).unwrap();

    assert_relative_eq!(
        transformer1,
        transformer2,
        max_relative = 1e-8,
        epsilon = 1e-8
    );
}
