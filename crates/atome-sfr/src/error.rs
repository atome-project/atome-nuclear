// SPDX-License-Identifier: MIT

//! Typed error definitions returned by `atome-sfr`.

use atome_data::DataError;
use atome_depletion::DepletionError;
use atome_io::IoError;
use atome_mesh::MeshError;
use atome_neutronics::NeutronicsError;
use atome_th::ThError;
use atome_uq::UqError;
use thiserror::Error;

// - types section                                                                    - //

/// Convenience result alias for `atome-sfr` operations.
pub type Result<T> = std::result::Result<T, SfrError>;

// - enumerations section                                                             - //

/// Unified error type wrapping SFR specification failures and underlying solver errors.
#[derive(Debug, Error)]
pub enum SfrError {
    /// Invalid or inconsistent SFR model specification.
    #[error("invalid SFR specification: {0}")]
    InvalidSpec(String),
    /// Nuclear data or core map validation error.
    #[error(transparent)]
    Data(#[from] DataError),
    /// HDF5 / JSON / statepoint I/O error.
    #[error(transparent)]
    Io(#[from] IoError),
    /// Mesh topology or geometry error.
    #[error(transparent)]
    Mesh(#[from] MeshError),
    /// Neutronics assembly or solver error.
    #[error(transparent)]
    Neutronics(#[from] NeutronicsError),
    /// Depletion / CRAM-16 error.
    #[error(transparent)]
    Depletion(#[from] DepletionError),
    /// Thermal-hydraulics error.
    #[error(transparent)]
    Th(#[from] ThError),
    /// Uncertainty quantification / Wilks error.
    #[error(transparent)]
    Uq(#[from] UqError),
}
