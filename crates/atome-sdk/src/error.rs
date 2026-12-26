// SPDX-License-Identifier: MIT

//! Typed error definitions returned by `atome-sdk`.

use atome_data::DataError;
use atome_depletion::DepletionError;
use atome_io::IoError;
use atome_mesh::MeshError;
use atome_neutronics::NeutronicsError;
use atome_th::ThError;
use atome_uq::UqError;
use thiserror::Error;

// - types section                                                                    - //

/// Convenience result alias for `atome-sdk` operations.
pub type Result<T> = std::result::Result<T, SdkError>;

// - enumerations section                                                             - //

/// Unified error type wrapping every underlying Atome solver crate error.
#[derive(Debug, Error)]
pub enum SdkError {
    /// Invalid or inconsistent model specification supplied through the SDK.
    #[error("invalid SDK specification: {0}")]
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
    /// SFR family crate error (enabled with `features = ["sfr"]`).
    #[cfg(feature = "sfr")]
    #[error(transparent)]
    Sfr(#[from] atome_sfr::SfrError),
    /// PWR family crate error (enabled with `features = ["pwr"]`).
    #[cfg(feature = "pwr")]
    #[error(transparent)]
    Pwr(#[from] atome_pwr::PwrError),
    /// HTGR family crate error (enabled with `features = ["htgr"]`).
    #[cfg(feature = "htgr")]
    #[error(transparent)]
    Htgr(#[from] atome_htgr::HtgrError),
    /// MSR family crate error (enabled with `features = ["msr"]`).
    #[cfg(feature = "msr")]
    #[error(transparent)]
    Msr(#[from] atome_msr::MsrError),
}
