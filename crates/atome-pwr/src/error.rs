// SPDX-License-Identifier: MIT

//! Typed error definitions returned by `atome-pwr`.

use atome_data::DataError;
use atome_mesh::MeshError;
use atome_neutronics::NeutronicsError;
use atome_th::ThError;
use thiserror::Error;

// - types section                                                                    - //

/// Convenience result alias for `atome-pwr` operations.
pub type Result<T> = std::result::Result<T, PwrError>;

// - enumerations section                                                             - //

/// Unified error type wrapping PWR specification failures and underlying solver errors.
#[derive(Debug, Error)]
pub enum PwrError {
    /// Invalid or inconsistent PWR model specification.
    #[error("invalid PWR specification: {0}")]
    InvalidSpec(String),
    /// Nuclear data validation error.
    #[error(transparent)]
    Data(#[from] DataError),
    /// Mesh topology or geometry error.
    #[error(transparent)]
    Mesh(#[from] MeshError),
    /// Neutronics assembly, ADF, boron-search, or solver error.
    #[error(transparent)]
    Neutronics(#[from] NeutronicsError),
    /// Thermal-hydraulics water EOS or two-phase boiling error.
    #[error(transparent)]
    Th(#[from] ThError),
}
