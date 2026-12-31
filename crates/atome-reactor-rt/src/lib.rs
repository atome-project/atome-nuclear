// SPDX-License-Identifier: MIT

//! # atome-reactor-rt — 4K GPU-raytraced 3D nuclear reactor visualizations
//!
//! Pure-Rust (`#![forbid(unsafe_code)]`) Euclidean volumetric ray-tracer and
//! live Monte Carlo neutron cascade visualizer built on the verified
//! [`atome_mc_kernel`] RNG substrate and `atome-mc-cuda` wave-front driver.
//!
//! ## Scenes
//!
//! - [`scene::SceneKind::Spx`]: Superphénix 919-SA hexagonal MOX fast reactor
//!   with a 120° cutaway exposing pin-resolved fuel bundles, 24 sliding B4C
//!   control rods (`CMP -> ARI` SCRAM), physical Planck blackbody glow, and
//!   live fast-neutron tracklets.
//! - [`scene::SceneKind::Pwr`]: 17×17 PWR fuel assembly submerged in borated
//!   water with physical sapphire-blue Cherenkov volumetric radiance, metallic
//!   Zircaloy spacer grids, sliding RCCA control rods, and prompt tracks.

#![forbid(unsafe_code)]
#![deny(clippy::indexing_slicing)]

// - modules section                                                                  - //

#[cfg(feature = "cuda")]
pub mod gpu;
pub mod scene;
pub mod trace;
pub mod tracks;
