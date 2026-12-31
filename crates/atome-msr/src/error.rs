// SPDX-License-Identifier: MIT

//! Typed error definitions returned by `atome-msr`.

use atome_data::DataError;
use atome_mesh::MeshError;
use atome_neutronics::NeutronicsError;
use atome_th::ThError;
use thiserror::Error;

// - types section                                                                    - //

/// Convenience result alias for `atome-msr` operations.
pub type Result<T> = std::result::Result<T, MsrError>;

// - enumerations section                                                             - //

/// Unified error type wrapping MSR specification failures and underlying solver errors.
#[derive(Debug, Error)]
pub enum MsrError {
    /// Invalid or inconsistent MSR model specification.
    #[error("invalid MSR specification: {0}")]
    InvalidSpec(String),
    /// Nuclear data validation error.
    #[error(transparent)]
    Data(#[from] DataError),
    /// Mesh topology or geometry error.
    #[error(transparent)]
    Mesh(#[from] MeshError),
    /// Neutronics assembly or solver error.
    #[error(transparent)]
    Neutronics(#[from] NeutronicsError),
    /// Thermal-hydraulics molten salt EOS error.
    #[error(transparent)]
    Th(#[from] ThError),
}
