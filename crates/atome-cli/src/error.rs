// SPDX-License-Identifier: MIT

//! Error definitions for the reactor-agnostic `atome-cli` binary.

use std::io;

use atome_sdk::SdkError;
use thiserror::Error;

// - types section                                                                    - //

/// Convenience result alias for `atome-cli` operations.
pub type Result<T> = std::result::Result<T, CliError>;

// - enumerations section                                                             - //

/// Failures returned by command-line parsing and inspection subcommands.
#[derive(Debug, Error)]
pub enum CliError {
    /// Invalid or missing command-line arguments.
    #[error("usage error: {0}")]
    Usage(String),

    /// Error propagated from the public `atome-sdk` facade.
    #[error(transparent)]
    Sdk(#[from] SdkError),

    /// Error propagated from `atome-io` readers.
    #[error(transparent)]
    IoCrate(#[from] atome_sdk::atome_io::IoError),

    /// Error propagated from the optional CUDA backend.
    #[cfg(feature = "cuda")]
    #[error(transparent)]
    Cuda(#[from] atome_cuda::CudaError),

    /// Standard filesystem or stream IO error.
    #[error("io error: {0}")]
    Io(#[from] io::Error),
}
