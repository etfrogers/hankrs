#[cfg(feature = "blas")]
extern crate blas_src;

use std::assert_matches;

use hankrs::{HankelError, HankelTransform};
use ndarray::array;

#[test]
fn test_error_empty_grid() {
    // Zero points should return EmptyGrid
    let result = HankelTransform::new(0, 10.0, 0);
    assert_matches!(result, Err(HankelError::EmptyGrid));

    // Empty original r grid should also return EmptyGrid
    let empty_grid = array![];
    let result2 = HankelTransform::new_from_r_grid(0, empty_grid);
    assert_matches!(result2, Err(HankelError::EmptyGrid));
}

#[test]
fn test_error_invalid_radius() {
    // Zero radius should return InvalidRadius
    let result = HankelTransform::new(0, 0.0, 256);
    assert_matches!(result, Err(HankelError::InvalidRadius));

    // Negative radius should return InvalidRadius
    let result = HankelTransform::new(0, -10.0, 256);
    assert_matches!(result, Err(HankelError::InvalidRadius));

    // NaN radius should return InvalidRadius
    let result = HankelTransform::new(0, f64::NAN, 256);
    assert_matches!(result, Err(HankelError::InvalidRadius));

    // Infinite radii (+inf and -inf) should return InvalidRadius
    let result = HankelTransform::new(0, f64::INFINITY, 256);
    assert_matches!(result, Err(HankelError::InvalidRadius));

    let result = HankelTransform::new(0, f64::NEG_INFINITY, 256);
    assert_matches!(result, Err(HankelError::InvalidRadius));

    // NaN-containing r_grid and k_grid should return InvalidRadius (not EmptyGrid)
    let result = HankelTransform::new_from_r_grid(0, array![0.0, 1.0, f64::NAN]);
    assert_matches!(result, Err(HankelError::InvalidRadius));

    let result = HankelTransform::new_from_k_grid(0, array![0.0, 1.0, f64::NAN]);
    assert_matches!(result, Err(HankelError::InvalidRadius));

    // All-zero k_grid (which produces max_radius = +inf) should return InvalidRadius
    let result = HankelTransform::new_from_k_grid(0, array![0.0, 0.0]);
    assert_matches!(result, Err(HankelError::InvalidRadius));
}

#[test]
fn test_error_interpolation_missing_grid() {
    // Construct without providing original_k_grid
    let transformer = HankelTransform::new(0, 10.0, 256).unwrap();

    let some_data = array![1.0, 2.0, 3.0];

    // Attempting to interpolate onto transform k grid should fail
    // because no original_k_grid was provided during construction
    let result = transformer.to_transform_k(&some_data);
    assert_matches!(result, Err(HankelError::Interpolation(_)));

    // Attempting to interpolate onto original r grid should fail
    // because no original_r_grid was provided during construction
    let result2 = transformer.to_original_r(&some_data);
    assert_matches!(result2, Err(HankelError::Interpolation(_)));
}

#[test]
fn test_interpolation_grid_availability() {
    use hankrs::TransformType;
    use ndarray::{Array1, Axis};

    let grid = Array1::linspace(0.0, 3.0, 256);
    let fun = Array1::<f64>::ones(256);

    let transformer = HankelTransform::new(0, 3.0, 256).unwrap();
    assert_eq!(transformer.transform_type(), TransformType::Polar);
    assert!(transformer.to_original_r(&fun).is_err());
    assert!(transformer.to_original_k(&fun).is_err());
    assert!(transformer.to_original_r_nd(&fun, Axis(0)).is_err());
    assert!(transformer.to_original_k_nd(&fun, Axis(0)).is_err());
    assert!(transformer.to_transform_r_nd(&fun, Axis(0)).is_err());
    assert!(transformer.to_transform_k_nd(&fun, Axis(0)).is_err());

    let transformer = HankelTransform::new_from_r_grid(0, grid.clone()).unwrap();
    assert!(transformer.to_original_r(&fun).is_ok());
    assert!(transformer.to_original_k(&fun).is_err());
    assert!(transformer.to_original_r_nd(&fun, Axis(0)).is_ok());
    assert!(transformer.to_original_k_nd(&fun, Axis(0)).is_err());
    assert!(transformer.to_transform_r_nd(&fun, Axis(0)).is_ok());
    assert!(transformer.to_transform_k_nd(&fun, Axis(0)).is_err());

    let transformer = HankelTransform::new_from_k_grid(0, grid).unwrap();
    assert!(transformer.to_original_r(&fun).is_err());
    assert!(transformer.to_original_k(&fun).is_ok());
    assert!(transformer.to_original_r_nd(&fun, Axis(0)).is_err());
    assert!(transformer.to_original_k_nd(&fun, Axis(0)).is_ok());
    assert!(transformer.to_transform_r_nd(&fun, Axis(0)).is_err());
    assert!(transformer.to_transform_k_nd(&fun, Axis(0)).is_ok());
}

#[test]
fn test_error_invalid_order() {
    // Negative order for spherical transform should return InvalidOrder
    let result = HankelTransform::new_spherical(-1, 10.0, 256);
    assert_eq!(result, Err(HankelError::InvalidOrder));
}

#[test]
#[should_panic(expected = "does not match transformer n_points")]
fn test_panic_qdht_dimension_mismatch() {
    let transformer = HankelTransform::new(0, 10.0, 256).unwrap();
    let wrong_size_data = array![1.0, 2.0, 3.0]; // len 3 != 256
    let _ = transformer.qdht(&wrong_size_data, ndarray::Axis(0));
}

#[test]
#[should_panic(expected = "does not match transformer n_points")]
fn test_panic_iqdht_dimension_mismatch() {
    let transformer = HankelTransform::new(0, 10.0, 256).unwrap();
    let wrong_size_data = array![1.0, 2.0, 3.0]; // len 3 != 256
    let _ = transformer.iqdht(&wrong_size_data, ndarray::Axis(0));
}

#[test]
#[should_panic(expected = "is out of bounds for 2D transform")]
fn test_panic_transform_2d_f64_invalid_axis() {
    use hankrs::HankelScalar;
    let matrix = ndarray::Array2::<f64>::zeros((4, 4));
    let input = ndarray::Array2::<f64>::zeros((4, 4));
    let mut out = ndarray::Array2::<f64>::zeros((4, 4));
    f64::transform_2d_into(&matrix, &input, ndarray::Axis(2), 1.0, &mut out);
}

#[test]
#[should_panic(expected = "is out of bounds for 2D transform")]
fn test_panic_transform_2d_complex_invalid_axis() {
    use hankrs::HankelScalar;
    use num_complex::Complex64;
    let matrix = ndarray::Array2::<f64>::zeros((4, 4));
    let input = ndarray::Array2::<Complex64>::zeros((4, 4));
    let mut out = ndarray::Array2::<Complex64>::zeros((4, 4));
    Complex64::transform_2d_into(&matrix, &input, ndarray::Axis(2), 1.0, &mut out);
}

#[test]
#[should_panic(expected = "index out of bounds: the len is 2 but the index is 2")]
fn test_panic_qdht_axis_out_of_bounds() {
    let transformer = HankelTransform::new(0, 10.0, 256).unwrap();
    let data = ndarray::Array2::<f64>::zeros((256, 10));
    let _ = transformer.qdht(&data, ndarray::Axis(2));
}

#[test]
#[should_panic(expected = "must have the same size")]
fn test_panic_qdht_into_output_shape_mismatch() {
    let transformer = HankelTransform::new(0, 10.0, 256).unwrap();
    let data = ndarray::Array2::<f64>::zeros((256, 10));
    let mut wrong_out = ndarray::Array2::<f64>::zeros((256, 9));
    transformer.qdht_into(&data, ndarray::Axis(0), &mut wrong_out);
}

#[test]
#[should_panic(expected = "must have the same size")]
fn test_panic_iqdht_into_output_shape_mismatch() {
    let transformer = HankelTransform::new(0, 10.0, 256).unwrap();
    let data = ndarray::Array1::<f64>::zeros(256);
    let mut wrong_out = ndarray::Array1::<f64>::zeros(128);
    transformer.iqdht_into(&data, ndarray::Axis(0), &mut wrong_out);
}
