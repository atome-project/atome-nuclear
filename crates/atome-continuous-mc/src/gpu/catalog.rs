// SPDX-License-Identifier: MIT

//! # Nuclear CUDA kernel catalog and registry wiring
//!
//! Embeds the four nuclear-transport header-free C++20 `.cu` kernels
//! (`xs_lookup.cu`, `advance_track.cu`, `surface_cross.cu`, `collision.cu`)
//! and wires them together with `atome-mc-cuda`'s two core substrate kernels
//! (`compact_queue.cu`, `reduce_tallies.cu`) into a unified `Registry`.

use atome_mc_cuda::launch::{
    BlockRule, DEFAULT_BLOCK_DIM, GridRule, KernelDescriptor, KernelSig, LaunchRegistry,
    ParamKind, Registry, grid_for_work,
};
use atome_mc_kernel::error::McError;

use ParamKind::{
    ConstF64, ConstU8, ConstU32, ConstU64, F64, MutF64, MutU8, MutU32, MutU64, U32, U64,
};

// - constants section                                                                - //

/// Canonical names of the four nuclear transport `.cu` modules.
pub const NUCLEAR_KERNEL_NAMES: [&str; 4] =
    ["xs_lookup", "advance_track", "surface_cross", "collision"];

/// Embedded nuclear transport `.cu` kernel sources paired with module stem.
pub const NUCLEAR_KERNEL_SOURCES: [(&str, &str); 4] = [
    ("xs_lookup", include_str!("../../kernels/xs_lookup.cu")),
    (
        "advance_track",
        include_str!("../../kernels/advance_track.cu"),
    ),
    (
        "surface_cross",
        include_str!("../../kernels/surface_cross.cu"),
    ),
    ("collision", include_str!("../../kernels/collision.cu")),
];

/// Complete catalog of all nineteen `extern "C" __global__` entry points across
/// the four nuclear `.cu` files (verified against embedded `.cu` sources).
#[rustfmt::skip]
pub const NUCLEAR_KERNEL_CATALOG: &[KernelDescriptor] = &[
    KernelDescriptor {
        module: "xs_lookup",
        name: "xs_lookup",
        block_rule: BlockRule::Any,
        grid_rule: GridRule::Any,
        static_shared_bytes: 0,
        params: &[
            ConstU32, ConstF64, ConstU32, ConstF64, ConstF64, ConstF64, ConstF64,
            MutF64, MutF64, MutF64, MutU32, MutF64, MutU32, MutU32,
            U32, U32, U32, U32,
        ],
    },
    KernelDescriptor {
        module: "xs_lookup",
        name: "xs_lookup_hashed",
        block_rule: BlockRule::Any,
        grid_rule: GridRule::Any,
        static_shared_bytes: 0,
        params: &[
            ConstU32, ConstF64, ConstU32, ConstF64, ConstU32,
            ConstF64, ConstF64, ConstF64,
            MutF64, MutF64, MutF64, MutU32, MutF64, MutU32, MutU32,
            F64, F64, U32, U32, U32, U32, U32,
        ],
    },
    KernelDescriptor {
        module: "xs_lookup",
        name: "energy_bucket_keys",
        block_rule: BlockRule::Any,
        grid_rule: GridRule::Any,
        static_shared_bytes: 0,
        params: &[ConstU32, ConstF64, MutU32, F64, F64, U32, U32, U32],
    },
    KernelDescriptor {
        module: "xs_lookup",
        name: "energy_bit_flag",
        block_rule: BlockRule::Any,
        grid_rule: GridRule::Any,
        static_shared_bytes: 0,
        params: &[ConstU32, MutU8, U32, U32],
    },
    KernelDescriptor {
        module: "xs_lookup",
        name: "energy_bit_scatter",
        block_rule: BlockRule::Any,
        grid_rule: GridRule::Any,
        static_shared_bytes: 0,
        params: &[ConstU32, ConstU32, ConstU8, ConstU32, MutU32, MutU32, U32, U32],
    },
    KernelDescriptor {
        module: "advance_track",
        name: "advance_track",
        block_rule: BlockRule::Any,
        grid_rule: GridRule::Any,
        static_shared_bytes: 0,
        params: &[
            ConstU32, MutF64, MutF64, MutF64, ConstF64, ConstF64, ConstF64,
            ConstU64, ConstU64, MutU64, ConstU8, ConstF64, ConstF64, ConstF64,
            MutF64, MutU32, MutU32, U64, U32, U32,
        ],
    },
    KernelDescriptor {
        module: "advance_track",
        name: "advance_track_and_tally",
        block_rule: BlockRule::Any,
        grid_rule: GridRule::Any,
        static_shared_bytes: 0,
        params: &[
            ConstU32, MutF64, MutF64, MutF64, ConstF64, ConstF64, ConstF64, ConstF64,
            ConstU32, MutU32, ConstU64, ConstU64, MutU64, ConstU32, ConstU8,
            MutF64, MutF64, MutF64, ConstF64, ConstF64, ConstU32, ConstF64,
            ConstF64, ConstF64, ConstF64, ConstF64,
            ConstU32, ConstU32, ConstF64, MutF64, MutF64, MutU32, MutU32,
            U64, U32, U32, U32, U32, U32, U32, U32, U32, U32, U32, U32,
        ],
    },
    KernelDescriptor {
        module: "surface_cross",
        name: "surface_cross",
        block_rule: BlockRule::Any,
        grid_rule: GridRule::Any,
        static_shared_bytes: 0,
        params: &[
            ConstU32, MutF64, MutF64, MutF64, ConstF64, ConstF64, ConstF64, ConstF64,
            MutU32, MutU32, MutU32, ConstF64, ConstU8,
            ConstF64, ConstF64, ConstF64, ConstF64, ConstF64, ConstF64, ConstU32,
            MutU32, MutU8, MutF64, MutU32, U32, U32, U32,
        ],
    },
    KernelDescriptor {
        module: "surface_cross",
        name: "geom_distance_csg",
        block_rule: BlockRule::Any,
        grid_rule: GridRule::Any,
        static_shared_bytes: 0,
        params: &[
            ConstU32, ConstF64, ConstF64, ConstF64, ConstF64, ConstF64, ConstF64,
            ConstU32, ConstU32, ConstF64, ConstF64, ConstF64,
            MutF64, MutU8, MutU32, MutU8, MutF64, MutU32,
            U32, U32, U32, U32, U32, U32,
        ],
    },
    KernelDescriptor {
        module: "surface_cross",
        name: "surface_cross_csg",
        block_rule: BlockRule::Any,
        grid_rule: GridRule::Any,
        static_shared_bytes: 0,
        params: &[
            ConstU32, MutF64, MutF64, MutF64, ConstF64, ConstF64, ConstF64, ConstF64,
            MutU32, MutU32, ConstU32, MutU32, MutU32,
            ConstF64, ConstU8, ConstU32, ConstF64, ConstU32, ConstF64,
            ConstU32, ConstU32, ConstU32, MutF64, MutF64, MutU32,
            U32, U32, U32, U32, U32, U32, U32, U32, U32, U32,
        ],
    },
    KernelDescriptor {
        module: "collision",
        name: "collision",
        block_rule: BlockRule::Any,
        grid_rule: GridRule::Any,
        static_shared_bytes: 0,
        params: &[
            ConstU32, MutF64, MutF64, MutF64, ConstF64, ConstU64, ConstU64, MutU64,
            MutU32, ConstF64, ConstF64, ConstF64, ConstF64,
            MutU32, MutU32, MutF64, MutU32, F64, U64, U32, U32,
        ],
    },
    KernelDescriptor {
        module: "collision",
        name: "collision_ce",
        block_rule: BlockRule::Any,
        grid_rule: GridRule::Any,
        static_shared_bytes: 0,
        params: &[
            ConstU32, MutF64, MutF64, MutF64, MutF64, ConstU32,
            ConstU64, ConstU64, MutU64, ConstU32, MutU32, MutU32,
            ConstF64, ConstF64, ConstF64, ConstU32, ConstF64,
            ConstF64, ConstF64, ConstF64, ConstF64,
            MutU32, MutF64, MutF64, MutF64, MutU32,
            F64, F64, F64, U64, U32, U32, U32, U32, U32, U32, U32,
        ],
    },
    KernelDescriptor {
        module: "collision",
        name: "build_round_flags",
        block_rule: BlockRule::Any,
        grid_rule: GridRule::Any,
        static_shared_bytes: 0,
        params: &[ConstU32, ConstU32, MutU8, U32, U32],
    },
    KernelDescriptor {
        module: "collision",
        name: "build_collision_flags",
        block_rule: BlockRule::Any,
        grid_rule: GridRule::Any,
        static_shared_bytes: 0,
        params: &[ConstU32, ConstU32, MutU8, U32, U32],
    },
    KernelDescriptor {
        module: "collision",
        name: "seed_source_bank",
        block_rule: BlockRule::Any,
        grid_rule: GridRule::Any,
        static_shared_bytes: 0,
        params: &[
            MutF64, MutF64, MutF64, MutF64, MutF64, MutF64, MutF64, MutF64,
            MutU32, MutU32, MutU64, MutU64, MutU64,
            MutU32, MutU32, MutU32, MutU32, MutU32,
            ConstF64, ConstU32, MutU32,
            F64, F64, F64, F64, F64, F64, F64,
            U64, U64, U64, U32, U32, U32, U32, U32, U32,
        ],
    },
    KernelDescriptor {
        module: "collision",
        name: "scan_u32_blocks",
        block_rule: BlockRule::Any,
        grid_rule: GridRule::Any,
        static_shared_bytes: 1024,
        params: &[ConstU32, MutU32, MutU32, U32, U32],
    },
    KernelDescriptor {
        module: "collision",
        name: "scan_u32_top",
        block_rule: BlockRule::Any,
        grid_rule: GridRule::Any,
        static_shared_bytes: 0,
        params: &[ConstU32, MutU32, MutU32, U32],
    },
    KernelDescriptor {
        module: "collision",
        name: "scan_u32_add",
        block_rule: BlockRule::Any,
        grid_rule: GridRule::Any,
        static_shared_bytes: 0,
        params: &[ConstU32, ConstU32, MutU32, U32, U32],
    },
    KernelDescriptor {
        module: "collision",
        name: "resample_fission_bank",
        block_rule: BlockRule::Any,
        grid_rule: GridRule::Any,
        static_shared_bytes: 0,
        params: &[
            ConstF64, ConstF64, ConstF64, ConstF64, ConstU32,
            MutF64, MutF64, MutF64, MutF64, MutF64, MutF64, MutF64, MutF64,
            MutU32, MutU32, MutU64, MutU64, MutU64,
            MutU32, MutU32, MutU32, MutU32, MutU32,
            ConstF64, ConstU32, MutU32,
            U64, U64, U64, U64, U32, U32, U32, U32, U32,
        ],
    },
];

// - registry helpers section                                                         - //

/// Looks up one embedded nuclear `.cu` source by module stem.
#[must_use]
pub fn nuclear_kernel_source(module_name: &str) -> Option<&'static str> {
    NUCLEAR_KERNEL_SOURCES
        .iter()
        .find(|(name, _)| *name == module_name)
        .map(|(_, src)| *src)
}

/// Looks up one static [`KernelDescriptor`] for a nuclear `.cu` entry point.
#[must_use]
pub fn nuclear_kernel_descriptor(name: &str) -> Option<&'static KernelDescriptor> {
    NUCLEAR_KERNEL_CATALOG.iter().find(|d| d.name == name)
}

/// Builds a combined [`Registry`] containing both `atome-mc-cuda`'s core
/// compaction/reduction entry points and all five nuclear transport entry
/// points sized for `n_lanes` neutrons and `n_tallies` tallies.
///
/// # Errors
///
/// Returns [`McError::Launch`] on zero counts or grid/block overflow.
pub fn build_nuclear_registry(n_lanes: u32, n_tallies: u32) -> Result<Registry, McError> {
    let lane_grid = grid_for_work(n_lanes, DEFAULT_BLOCK_DIM)?;
    let mut reg = Registry::with_all_entry_points(n_lanes, n_tallies)?;
    for desc in NUCLEAR_KERNEL_CATALOG {
        reg.register(KernelSig {
            name: desc.name,
            grid: lane_grid,
            block: DEFAULT_BLOCK_DIM,
            shared_bytes: 0,
        })?;
    }
    Ok(reg)
}

// - tests section                                                                    - //

#[cfg(test)]
mod tests {
    use super::*;
    use atome_mc_cuda::launch::{
        CheckedLaunch, DeviceLimits, parse_cu_entry_points, strip_cu_comments,
    };

    #[test]
    fn nuclear_cu_kernels_match_catalog_and_faial_contracts() -> Result<(), McError> {
        let mut total_parsed = 0_usize;
        for (module, src) in NUCLEAR_KERNEL_SOURCES {
            assert!(
                !src.lines().any(|l| l.trim_start().starts_with("#include")),
                "{module}.cu must be header-free"
            );
            let stripped = strip_cu_comments(src);
            assert!(
                !stripped.contains("atomicAdd"),
                "{module}.cu must not call atomicAdd"
            );
            let faial_open = src.matches("/*@").count();
            let faial_close = src.matches("@*/").count();
            assert_eq!(faial_open, faial_close, "{module}.cu unbalanced Faial");
            let parsed = parse_cu_entry_points(src)?;
            assert!(faial_open >= parsed.len());
            for (name, params) in &parsed {
                let desc = nuclear_kernel_descriptor(name).ok_or_else(|| {
                    McError::Launch(format!("missing descriptor for {name}"))
                })?;
                assert_eq!(desc.module, module);
                assert_eq!(desc.params, params.as_slice());
                total_parsed += 1;
            }
        }
        assert_eq!(total_parsed, NUCLEAR_KERNEL_CATALOG.len());
        Ok(())
    }

    #[test]
    fn combined_registry_validates_all_twenty_four_entry_points() -> Result<(), McError> {
        let reg = build_nuclear_registry(1000, 3)?;
        assert_eq!(reg.signatures().len(), 24);
        let limits = DeviceLimits::cuda_baseline();
        for sig in reg.signatures() {
            let launch = CheckedLaunch::from_registered(&reg, sig.name, 0, &limits)?;
            assert_eq!(launch.sig.name, sig.name);
        }
        Ok(())
    }
}
