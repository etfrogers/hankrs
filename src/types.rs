use std::fmt::{self, Display};
use thiserror::Error;

/// An error that occurs during Hankel transform operations.
#[derive(Debug, Clone, Error, PartialEq, Eq)]
pub enum HankelError {
    /// Indicates that a supplied grid was empty.
    #[error("Grid must contain at least one point")]
    EmptyGrid,
    /// Indicates that the maximum radius derived or provided was zero or negative.
    #[error("Maximum radius must be greater than zero")]
    InvalidRadius,
    /// An error that occurs when trying to interpolate onto a transform grid (k or r)
    /// on a [`crate::HankelTransform`] object that was not constructed with such a grid.
    #[error("Interpolation failed: {0}")]
    Interpolation(String),
    /// Indicates that the order of the Hankel transform is invalid.
    #[error("For a spherical Hankel transform, the order must be non-negative")]
    InvalidOrder,
}

/// Indicates the type of Hankel transform that a [`crate::HankelTransform`] object will perform.
#[derive(Debug, Clone, PartialEq, Eq, Copy, Hash)]
pub enum TransformType {
    /// Indicates a polar Hankel transform.
    Polar,
    /// Indicates a spherical Hankel transform.
    Spherical,
}

impl TransformType {
    /// Returns the string slice representation of the transform type (`"polar"` or `"spherical"`).
    #[must_use]
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Polar => "polar",
            Self::Spherical => "spherical",
        }
    }
}

impl Display for TransformType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.as_str())
    }
}
