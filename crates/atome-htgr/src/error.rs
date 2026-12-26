// SPDX-License-Identifier: MIT

//! Typed error definitions returned by `atome-htgr`.

use atome_data::DataError;
use atome_mesh::MeshError;
use atome_neutronics::NeutronicsError;
use atome_th::ThError;
use thiserror::Error;

// - types section                                                                    - //

/// Convenience result alias for `atome-htgr` operations.
pub type Result<T> = std::result::Result<T, HtgrError>;

// - enumerations section                                                             - //

/// Unified error type wrapping HTGR specification failures and underlying solver errors.
#[derive(Debug, Error)]
pub enum HtgrError {
    /// Invalid or inconsistent HTGR model specification.
    #[error("invalid HTGR specification: {0}")]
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
    /// Thermal-hydraulics helium EOS error.
    #[error(transparent)]
    Th(#[from] ThError),
}
