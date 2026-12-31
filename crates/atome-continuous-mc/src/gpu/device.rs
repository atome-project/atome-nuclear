// SPDX-License-Identifier: MIT

//! # Device — Persistent zero-host-copy GPU event-loop driver
//!
//! Chains all `6/6` verified `.cu` kernels (`xs_lookup`/`xs_lookup_hashed`,
//! `geom_distance_csg`, `advance_track_and_tally`, `surface_cross_csg`,
//! `collision_ce`, `build_round_flags`, `compact_queue`, `reduce_tallies`,
//! plus `seed_source_bank`, `scan_u32_*`, and `resample_fission_bank`)
//! entirely on the GPU without per-round host copies of particle banks,
//! event queues, or flags.
//!
//! This crate remains strictly `#![forbid(unsafe_code)]`; all CUDA/NVRTC FFI
//! stays isolated inside `atome_mc_cuda::driver`.

use crate::data::schema::TemperatureTable;
use crate::data::xs::{Material, TableLookup, XsLookup, union_grid};
use crate::decks::SpxWoodcockPinZone;
use crate::transport::error::McTransportError;
use crate::transport::history::CeMaterialData;
use crate::transport::tally::TallyRequest;
use crate::transport::woodcock::RegionMap;
use atome_mc_kernel::estimator::EstimatorKind;
use atome_mc_kernel::geometry::{Cell, CellOp, Geometry, Sense, SurfaceKind};
use atome_mc_kernel::search::LogHashGrid;

#[cfg(feature = "cuda")]
use {
    crate::gpu::catalog::{nuclear_kernel_descriptor, nuclear_kernel_source},
    crate::gpu::queues::EventRunOptions,
    crate::transport::eigenvalue::{EigenvalueConfig, FissionModel},
    crate::transport::history::{
        FixedSourceSummary, HISTORY_RNG_STRIDE, PhysicsMode, TransportContext,
    },
    crate::transport::source::SourceDist,
    crate::transport::tally::{BatchTally, TallyAccumulator},
    atome_mc_cuda::driver::{
        CudaFunction, CudaRuntime, CudaSlice, CudaStream, GpuCompactWorkspace, GpuLaunch,
        GpuReduceWorkspace, PtxDiskCache, embedded_kernel_source,
    },
    atome_mc_cuda::launch::{DEFAULT_BLOCK_DIM, KernelDescriptor},
    atome_mc_kernel::count_to_f64,
    atome_mc_kernel::error::McError,
    std::sync::Arc,
    std::time::Instant,
};

// - constants section                                                                - //

/// Minimum union-grid size to enable equal-lethargy `xs_lookup_hashed` on GPU.
pub const GPU_HASH_MIN_GRID_LEN: usize = 128;

/// Number of equal-lethargy hash bins built for GPU `xs_lookup_hashed`.
pub const GPU_HASH_BINS: u32 = 8_192;

/// Minimum active histories required to pay per-round collision queue compaction overhead.
#[cfg(feature = "cuda")]
const COLLISION_COMPACT_MIN_ACTIVE: u32 = 32_768;

/// Fail-closed upper bound on event rounds per GPU batch to catch error hangs.
#[cfg(feature = "cuda")]
const MAX_BATCH_ROUNDS: u64 = 131_072;

// - pure rust geometry and nuclear data encoders section                             - //

/// Flattened CSG geometry representation matching `geom_distance_csg` and
/// `surface_cross_csg` (`0` = `slab_x`, `1` = concentric spheres,
/// `2` = AABB boxes, `3` = hybrid concentric spheres + hex pin-lattice).
#[derive(Debug, Clone, PartialEq)]
pub struct GpuGeometrySpec {
    /// Geometry dispatch tag (`0..=3`).
    pub geom_kind: u32,
    /// Flat surface parameters (`x_i`, `r_i`, or `6 * n_cells` box bounds).
    pub surf_params: Vec<f64>,
    /// Number of logical surfaces/cells passed to `geom_distance_csg`.
    pub n_surf: u32,
    /// Material index per macro cell (`len == n_cells`).
    pub cell_mats: Vec<u32>,
    /// Pointy-top hex pin-lattice parameters `[pitch, rings, fuel_r, clad_r,
    /// fuel_mat, clad_mat, cool_mat]` for `geom_kind == 3`.
    pub hex_params: [f64; 7],
}

impl GpuGeometrySpec {
    /// Encodes a [`Geometry`], optional [`RegionMap`], and optional
    /// [`SpxWoodcockPinZone`] into flat device arrays.
    ///
    /// # Errors
    ///
    /// Returns [`McTransportError::History`] if the geometry cannot be mapped
    /// to one of the four supported GPU CSG representations.
    pub fn from_geometry(
        geometry: &Geometry,
        regions: Option<&RegionMap>,
        woodcock_zone: Option<&SpxWoodcockPinZone>,
        materials: &[Material],
    ) -> Result<Self, McTransportError> {
        // 1) Try x-axis planes (single or multi-region slab).
        if let Some(xs) = extract_slab_x_boundaries(geometry) {
            let n_cells = xs.len().saturating_sub(1);
            let cell_mats = (0..n_cells)
                .map(|i| u32::try_from(i).unwrap_or(0))
                .collect();
            let n_surf = u32::try_from(xs.len())
                .map_err(|_| McTransportError::History("slab n_surf overflow".into()))?;
            return Ok(Self {
                geom_kind: 0,
                surf_params: xs,
                n_surf,
                cell_mats,
                hex_params: [0.0; 7],
            });
        }

        // 2) Try concentric origin-centered spheres (optionally hybrid hex).
        if let Some(radii) = extract_concentric_sphere_radii(geometry) {
            let n_cells = radii.len();
            if n_cells > materials.len() {
                return Err(McTransportError::History(format!(
                    "geometry has {n_cells} spheres but only {} materials",
                    materials.len()
                )));
            }
            let cell_mats = (0..n_cells)
                .map(|i| u32::try_from(i).unwrap_or(0))
                .collect();
            let n_surf = u32::try_from(n_cells).map_err(|_| {
                McTransportError::History("sphere n_surf overflow".into())
            })?;
            if let Some(pin) = woodcock_zone {
                let hex_params = [
                    pin.lattice.pitch(),
                    f64::from(pin.lattice.rings()),
                    pin.fuel_pin_radius_cm,
                    pin.clad_outer_radius_cm,
                    f64::from(pin.fuel_material_id),
                    f64::from(pin.clad_material_id),
                    f64::from(pin.coolant_material_id),
                ];
                return Ok(Self {
                    geom_kind: 3,
                    surf_params: radii,
                    n_surf,
                    cell_mats,
                    hex_params,
                });
            }
            let _ = regions;
            return Ok(Self {
                geom_kind: 1,
                surf_params: radii,
                n_surf,
                cell_mats,
                hex_params: [0.0; 7],
            });
        }

        Err(McTransportError::History(
            "unsupported geometry for GPU CSG encoder (expected slab_x or spheres)"
                .into(),
        ))
    }
}

fn extract_slab_x_boundaries(geometry: &Geometry) -> Option<Vec<f64>> {
    if geometry.surfaces.len() < 2 {
        return None;
    }
    let mut xs = Vec::with_capacity(geometry.surfaces.len());
    for surf in &geometry.surfaces {
        let SurfaceKind::Plane(p) = surf else {
            return None;
        };
        let c = p.coeffs();
        if c[0].to_bits() != 1.0_f64.to_bits()
            || c[1].to_bits() != 0.0_f64.to_bits()
            || c[2].to_bits() != 0.0_f64.to_bits()
        {
            return None;
        }
        xs.push(-c[3]);
    }
    if xs.windows(2).any(|w| w[0] >= w[1]) {
        return None;
    }
    Some(xs)
}

fn extract_concentric_sphere_radii(geometry: &Geometry) -> Option<Vec<f64>> {
    if geometry.surfaces.is_empty() {
        return None;
    }
    let mut radii = Vec::with_capacity(geometry.surfaces.len());
    for surf in &geometry.surfaces {
        let SurfaceKind::Sphere(s) = surf else {
            return None;
        };
        let c = s.center();
        if c.x.abs() > 0.0 || c.y.abs() > 0.0 || c.z.abs() > 0.0 {
            return None;
        }
        radii.push(s.radius());
    }
    if radii.windows(2).any(|w| w[0] >= w[1]) {
        return None;
    }
    // Confirm root is the outer sphere (or simple intersection matching RegionMap).
    match &geometry.root {
        Cell::Region {
            surface,
            sense: Sense::Negative,
        } if *surface == radii.len() - 1 => Some(radii),
        Cell::Op {
            op: CellOp::Intersection,
            ..
        } => Some(radii),
        _ => None,
    }
}

/// Flattened unionized macroscopic nuclear data tables ready for single-shot
/// upload to GPU VRAM.
#[derive(Debug, Clone)]
pub struct GpuNuclearData {
    /// Strictly ascending union energy grid (`eV`).
    pub union_grid: Vec<f64>,
    /// Optional equal-lethargy hash grid for `O(1)` GPU bracket lookup.
    pub hash_grid: Option<LogHashGrid>,
    /// Flat `[n_mats * n_grid]` macroscopic total XS (`1/cm`).
    pub mat_sigma_t: Vec<f64>,
    /// Flat `[n_mats * n_grid]` macroscopic absorption XS (`1/cm`).
    pub mat_sigma_a: Vec<f64>,
    /// Flat `[n_mats * n_grid]` macroscopic fission XS (`1/cm`).
    pub mat_sigma_f: Vec<f64>,
    /// Pointwise majorant total XS across all materials (`len == n_grid`).
    pub majorant_grid: Vec<f64>,
    /// Number of materials encoded.
    pub n_mats: usize,
    /// Effective atomic mass ratio per material (`len == n_mats`).
    pub mat_awr: Vec<f64>,
    /// Watt prompt fission `a` parameter (`MeV`) per material.
    pub mat_watt_a: Vec<f64>,
    /// Watt prompt fission `b` parameter (`1/MeV`) per material.
    pub mat_watt_b: Vec<f64>,
    /// Flat `[n_mats * n_grid]` energy-dependent `nu_bar(E)` table
    /// (`0.0` falls back to scalar `fission_nu` on device).
    pub mat_nu: Vec<f64>,
    /// Flat tally kind per request (`0` = TL, `1` = Collision, `2` = `SurfaceCurrent`).
    pub tally_kind: Vec<u32>,
    /// Target cell ID per tally request.
    pub tally_cell: Vec<u32>,
    /// Target surface ID per tally request (for `SurfaceCurrent`).
    pub tally_surface: Vec<u32>,
    /// Flat `[max(n_tallies, 1) * n_mats * n_grid]` macroscopic reaction XS.
    pub mat_tally_xs: Vec<f64>,
    /// Number of registered tally requests.
    pub n_tallies: usize,
}

impl GpuNuclearData {
    /// Flattens [`TemperatureTable`]s, [`Material`]s, optional
    /// [`CeMaterialData`], and [`TallyRequest`]s onto a single unionized grid.
    ///
    /// # Errors
    ///
    /// Returns [`McTransportError::History`] on empty materials, invalid union
    /// grid, or cross-section evaluation error.
    pub fn build(
        materials: &[Material],
        tables: &[TemperatureTable],
        ce_mats: Option<&[CeMaterialData]>,
        tallies: &[TallyRequest],
    ) -> Result<Self, McTransportError> {
        if materials.is_empty() {
            return Err(McTransportError::History(
                "GPU nuclear data requires at least one material".into(),
            ));
        }
        let grid = union_grid(tables)
            .map_err(|e| McTransportError::History(format!("union grid: {e}")))?;
        let n_grid = grid.len();
        let n_mats = materials.len();
        let mat_grid_len = n_mats
            .checked_mul(n_grid)
            .ok_or_else(|| McTransportError::History("mat*grid overflow".into()))?;
        let lookup = TableLookup;

        let mut mat_sigma_t = Vec::with_capacity(mat_grid_len);
        let mut mat_sigma_a = Vec::with_capacity(mat_grid_len);
        let mut mat_sigma_f = Vec::with_capacity(mat_grid_len);
        let mut majorant_grid = vec![0.0_f64; n_grid];

        for mat in materials {
            for (gi, &e) in grid.iter().enumerate() {
                let xs = lookup.macro_xs(mat, tables, e).map_err(|err| {
                    McTransportError::History(format!("macro_xs at E={e}: {err}"))
                })?;
                mat_sigma_t.push(xs.total);
                mat_sigma_a.push(xs.absorption);
                mat_sigma_f.push(xs.fission.unwrap_or(0.0));
                if xs.total > majorant_grid[gi] {
                    majorant_grid[gi] = xs.total;
                }
            }
        }
        // Small safety floor prevents division by zero in purely void majorant queries.
        for v in &mut majorant_grid {
            if *v <= 0.0 {
                *v = 1.0e-30;
            }
        }

        let mut mat_awr = Vec::with_capacity(n_mats);
        let mut mat_watt_a = Vec::with_capacity(n_mats);
        let mut mat_watt_b = Vec::with_capacity(n_mats);
        let mut mat_nu = Vec::with_capacity(mat_grid_len);
        for idx in 0..n_mats {
            let def = CeMaterialData::default();
            let cm = ce_mats.and_then(|s| s.get(idx)).unwrap_or(&def);
            mat_awr.push(cm.effective_awr);
            mat_watt_a.push(cm.watt_a_mev);
            mat_watt_b.push(cm.watt_b_inv_mev);
            let has_curve = ce_mats
                .and_then(|s| s.get(idx))
                .is_some_and(|c| c.nubar_curve.is_some());
            if has_curve {
                for &e in &grid {
                    mat_nu.push(cm.eval_nu(e));
                }
            } else {
                mat_nu.extend(std::iter::repeat_n(0.0, n_grid));
            }
        }

        let n_tallies = tallies.len();
        let mut tally_kind = Vec::with_capacity(n_tallies.max(1));
        let mut tally_cell = Vec::with_capacity(n_tallies.max(1));
        let mut tally_surface = Vec::with_capacity(n_tallies.max(1));
        let mut mat_tally_xs = Vec::with_capacity(n_tallies.max(1) * mat_grid_len);
        if n_tallies == 0 {
            tally_kind.push(u32::MAX);
            tally_cell.push(u32::MAX);
            tally_surface.push(u32::MAX);
            mat_tally_xs.resize(mat_grid_len, 0.0);
        } else {
            for req in tallies {
                let kind_u32 = match req.kind {
                    EstimatorKind::TrackLength => 0_u32,
                    EstimatorKind::Collision => 1_u32,
                    EstimatorKind::SurfaceCurrent => 2_u32,
                };
                tally_kind.push(kind_u32);
                tally_cell.push(req.id.cell);
                tally_surface.push(req.id.reaction);
                for mat in materials {
                    if kind_u32 == 2 {
                        mat_tally_xs.extend(std::iter::repeat_n(0.0, n_grid));
                    } else {
                        let vals = lookup
                            .macro_xs_on_grid(mat, tables, &grid, req.id.reaction)
                            .map_err(|err| {
                                McTransportError::History(format!("tally xs: {err}"))
                            })?;
                        mat_tally_xs.extend_from_slice(&vals);
                    }
                }
            }
        }

        let hash_grid = if n_grid >= GPU_HASH_MIN_GRID_LEN {
            LogHashGrid::build(&grid, GPU_HASH_BINS).ok()
        } else {
            None
        };

        Ok(Self {
            union_grid: grid,
            hash_grid,
            mat_sigma_t,
            mat_sigma_a,
            mat_sigma_f,
            majorant_grid,
            n_mats,
            mat_awr,
            mat_watt_a,
            mat_watt_b,
            mat_nu,
            tally_kind,
            tally_cell,
            tally_surface,
            mat_tally_xs,
            n_tallies,
        })
    }
}

// - live cuda persistent engine section                                              - //

/// Telemetry and summary produced by [`GpuTransportEngine::run_fixed_source`].
#[cfg(feature = "cuda")]
#[derive(Debug, Clone)]
pub struct GpuFixedSourceRun {
    /// Reduced active-batch fixed-source summary (canonical two-pass).
    pub summary: FixedSourceSummary,
    /// Total GPU wall time across all batches (seconds).
    pub wall_s: f64,
    /// Active histories per second (`histories / wall_s`).
    pub active_particles_per_s: f64,
    /// Total compacted event rounds executed across all batches.
    pub total_rounds: u64,
}

/// Telemetry and summary produced by [`GpuTransportEngine::run_eigenvalue`].
#[cfg(feature = "cuda")]
#[derive(Debug, Clone)]
pub struct GpuEigenvalueRun {
    /// Per-batch `k_eff` history (inactive + active batches).
    pub k_history: Vec<f64>,
    /// Mean `k_eff` over active batches.
    pub k_mean: f64,
    /// Conservative 1-sigma standard error of active `k_mean` in pcm.
    pub se_pcm: f64,
    /// Total active histories transported.
    pub active_histories: u64,
    /// Total GPU wall time across all batches (seconds).
    pub wall_s: f64,
    /// Active histories per second (`active_histories / wall_s`).
    pub active_particles_per_s: f64,
    /// Total compacted event rounds executed across all batches.
    pub total_rounds: u64,
}

#[cfg(feature = "cuda")]
struct BankBuffers {
    x: CudaSlice<f64>,
    y: CudaSlice<f64>,
    z: CudaSlice<f64>,
    u: CudaSlice<f64>,
    v: CudaSlice<f64>,
    w: CudaSlice<f64>,
    energy: CudaSlice<f64>,
    weight: CudaSlice<f64>,
    cell: CudaSlice<u32>,
    mat: CudaSlice<u32>,
    rng_base: CudaSlice<u64>,
    rng_stride: CudaSlice<u64>,
    rng_ctr: CudaSlice<u64>,
}

#[cfg(feature = "cuda")]
impl BankBuffers {
    fn alloc(
        rt: &CudaRuntime,
        stream: &Arc<CudaStream>,
        cap: usize,
    ) -> Result<Self, McError> {
        Ok(Self {
            x: rt.alloc_zeros::<f64>(stream, cap)?,
            y: rt.alloc_zeros::<f64>(stream, cap)?,
            z: rt.alloc_zeros::<f64>(stream, cap)?,
            u: rt.alloc_zeros::<f64>(stream, cap)?,
            v: rt.alloc_zeros::<f64>(stream, cap)?,
            w: rt.alloc_zeros::<f64>(stream, cap)?,
            energy: rt.alloc_zeros::<f64>(stream, cap)?,
            weight: rt.alloc_zeros::<f64>(stream, cap)?,
            cell: rt.alloc_zeros::<u32>(stream, cap)?,
            mat: rt.alloc_zeros::<u32>(stream, cap)?,
            rng_base: rt.alloc_zeros::<u64>(stream, cap)?,
            rng_stride: rt.alloc_zeros::<u64>(stream, cap)?,
            rng_ctr: rt.alloc_zeros::<u64>(stream, cap)?,
        })
    }
}

#[cfg(feature = "cuda")]
struct EngineKernels {
    xs_lookup: CudaFunction,
    xs_lookup_hashed: CudaFunction,
    energy_bucket_keys: CudaFunction,
    energy_bit_flag: CudaFunction,
    energy_bit_scatter: CudaFunction,
    geom_distance_csg: CudaFunction,
    advance_track_and_tally: CudaFunction,
    surface_cross_csg: CudaFunction,
    collision_ce: CudaFunction,
    build_round_flags: CudaFunction,
    build_collision_flags: CudaFunction,
    seed_source_bank: CudaFunction,
    scan_u32_blocks: CudaFunction,
    scan_u32_top: CudaFunction,
    scan_u32_add: CudaFunction,
    resample_fission_bank: CudaFunction,
}

/// Persistent device-resident GPU Monte Carlo transport engine (`#![forbid(unsafe_code)]`).
#[cfg(feature = "cuda")]
pub struct GpuTransportEngine {
    rt: CudaRuntime,
    stream: Arc<CudaStream>,
    kernels: EngineKernels,
    compact_ws: GpuCompactWorkspace,
    reduce_ws: GpuReduceWorkspace,
    bank: BankBuffers,
    next_bank: BankBuffers,
    d_queue_a: CudaSlice<u32>,
    d_queue_b: CudaSlice<u32>,
    d_coll_queue: CudaSlice<u32>,
    d_sort_q_tmp: CudaSlice<u32>,
    d_energy_keys_a: CudaSlice<u32>,
    d_energy_keys_b: CudaSlice<u32>,
    d_keep_flags: CudaSlice<u8>,
    d_history_id: CudaSlice<u32>,
    d_crossings: CudaSlice<u32>,
    d_collisions: CudaSlice<u32>,
    d_route: CudaSlice<u32>,
    d_sigma_t: CudaSlice<f64>,
    d_sigma_a: CudaSlice<f64>,
    d_sigma_f: CudaSlice<f64>,
    d_sigma_maj: CudaSlice<f64>,
    d_lo: CudaSlice<u32>,
    d_t: CudaSlice<f64>,
    d_dist_b: CudaSlice<f64>,
    d_hit_sense: CudaSlice<u8>,
    d_hit_surface: CudaSlice<u32>,
    d_zone: CudaSlice<u8>,
    d_flight_dist: CudaSlice<f64>,
    d_secondaries: CudaSlice<u32>,
    d_fission_e: CudaSlice<f64>,
    d_fis_prefix: CudaSlice<u32>,
    d_scan_block_sums: CudaSlice<u32>,
    d_scan_block_offsets: CudaSlice<u32>,
    d_scan_total: CudaSlice<u32>,
    d_tally_scratch: CudaSlice<f64>,
    d_status: CudaSlice<u32>,
    host_status: Vec<u32>,
    max_histories: usize,
    max_tallies: usize,
}

#[cfg(feature = "cuda")]
fn desc_of(name: &str) -> Result<&'static KernelDescriptor, McError> {
    nuclear_kernel_descriptor(name)
        .ok_or_else(|| McError::Launch(format!("missing descriptor for {name}")))
}

#[cfg(feature = "cuda")]
fn nuc_src(module: &str) -> Result<&'static str, McError> {
    nuclear_kernel_source(module)
        .ok_or_else(|| McError::Launch(format!("missing source for {module}")))
}

#[cfg(feature = "cuda")]
fn u32_of(v: usize, label: &str) -> Result<u32, McTransportError> {
    u32::try_from(v)
        .map_err(|_| McTransportError::History(format!("{label} overflows u32")))
}

#[cfg(feature = "cuda")]
#[allow(
    clippy::needless_pass_by_value,
    reason = "direct function pointer for Result::map_err(mc_err)"
)]
fn mc_err(err: McError) -> McTransportError {
    McTransportError::History(format!("gpu: {err}"))
}

#[cfg(feature = "cuda")]
impl GpuTransportEngine {
    /// Compiles/loads all `6/6` MC `.cu` modules and pre-allocates persistent
    /// device buffers for up to `max_histories` neutrons per batch and
    /// `max_tallies` user tally requests (plus `3` internal reduction slots for
    /// `leaked`, `absorbed`, and `fission_produced`).
    ///
    /// # Errors
    ///
    /// Returns [`McTransportError::History`] on CUDA compilation, allocation,
    /// or capacity errors.
    #[allow(
        clippy::too_many_lines,
        reason = "single-pass compilation and persistent VRAM buffer preallocation"
    )]
    pub fn new(
        rt: CudaRuntime,
        cache: &PtxDiskCache,
        max_histories: usize,
        max_tallies: usize,
    ) -> Result<Self, McTransportError> {
        if max_histories == 0 {
            return Err(McTransportError::History(
                "GpuTransportEngine max_histories must be positive".into(),
            ));
        }
        let stream = rt.default_stream();
        let cmp_src = embedded_kernel_source("compact_queue").ok_or_else(|| {
            McTransportError::History("missing compact_queue.cu".into())
        })?;
        let red_src = embedded_kernel_source("reduce_tallies").ok_or_else(|| {
            McTransportError::History("missing reduce_tallies.cu".into())
        })?;
        let mod_cmp = rt
            .compile_and_load_module(cache, "compact_queue", cmp_src, &[])
            .map_err(mc_err)?;
        let mod_red = rt
            .compile_and_load_module(cache, "reduce_tallies", red_src, &[])
            .map_err(mc_err)?;
        let mod_xs = rt
            .compile_and_load_module(
                cache,
                "xs_lookup",
                nuc_src("xs_lookup").map_err(mc_err)?,
                &[],
            )
            .map_err(mc_err)?;
        let mod_adv = rt
            .compile_and_load_module(
                cache,
                "advance_track",
                nuc_src("advance_track").map_err(mc_err)?,
                &[],
            )
            .map_err(mc_err)?;
        let mod_srf = rt
            .compile_and_load_module(
                cache,
                "surface_cross",
                nuc_src("surface_cross").map_err(mc_err)?,
                &[],
            )
            .map_err(mc_err)?;
        let mod_col = rt
            .compile_and_load_module(
                cache,
                "collision",
                nuc_src("collision").map_err(mc_err)?,
                &[],
            )
            .map_err(mc_err)?;

        let kernels = EngineKernels {
            xs_lookup: CudaRuntime::load_function(&mod_xs, "xs_lookup")
                .map_err(mc_err)?,
            xs_lookup_hashed: CudaRuntime::load_function(&mod_xs, "xs_lookup_hashed")
                .map_err(mc_err)?,
            energy_bucket_keys: CudaRuntime::load_function(&mod_xs, "energy_bucket_keys")
                .map_err(mc_err)?,
            energy_bit_flag: CudaRuntime::load_function(&mod_xs, "energy_bit_flag")
                .map_err(mc_err)?,
            energy_bit_scatter: CudaRuntime::load_function(&mod_xs, "energy_bit_scatter")
                .map_err(mc_err)?,
            geom_distance_csg: CudaRuntime::load_function(&mod_srf, "geom_distance_csg")
                .map_err(mc_err)?,
            advance_track_and_tally: CudaRuntime::load_function(
                &mod_adv,
                "advance_track_and_tally",
            )
            .map_err(mc_err)?,
            surface_cross_csg: CudaRuntime::load_function(&mod_srf, "surface_cross_csg")
                .map_err(mc_err)?,
            collision_ce: CudaRuntime::load_function(&mod_col, "collision_ce")
                .map_err(mc_err)?,
            build_round_flags: CudaRuntime::load_function(&mod_col, "build_round_flags")
                .map_err(mc_err)?,
            build_collision_flags: CudaRuntime::load_function(
                &mod_col,
                "build_collision_flags",
            )
            .map_err(mc_err)?,
            seed_source_bank: CudaRuntime::load_function(&mod_col, "seed_source_bank")
                .map_err(mc_err)?,
            scan_u32_blocks: CudaRuntime::load_function(&mod_col, "scan_u32_blocks")
                .map_err(mc_err)?,
            scan_u32_top: CudaRuntime::load_function(&mod_col, "scan_u32_top")
                .map_err(mc_err)?,
            scan_u32_add: CudaRuntime::load_function(&mod_col, "scan_u32_add")
                .map_err(mc_err)?,
            resample_fission_bank: CudaRuntime::load_function(
                &mod_col,
                "resample_fission_bank",
            )
            .map_err(mc_err)?,
        };

        let reduce_slots = max_tallies.saturating_add(3);
        let compact_ws = GpuCompactWorkspace::new(&rt, &stream, &mod_cmp, max_histories)
            .map_err(mc_err)?;
        let reduce_ws =
            GpuReduceWorkspace::new(&rt, &stream, &mod_red, max_histories, reduce_slots)
                .map_err(mc_err)?;
        let max_blocks = usize::try_from(
            u32_of(max_histories, "max_histories")?.div_ceil(DEFAULT_BLOCK_DIM),
        )
        .map_err(|_| McTransportError::History("max_blocks overflow".into()))?;
        let scratch_len = reduce_slots
            .checked_mul(max_histories)
            .ok_or_else(|| McTransportError::History("tally scratch overflow".into()))?;

        let bank = BankBuffers::alloc(&rt, &stream, max_histories).map_err(mc_err)?;
        let next_bank =
            BankBuffers::alloc(&rt, &stream, max_histories).map_err(mc_err)?;

        Ok(Self {
            d_queue_a: rt
                .alloc_zeros::<u32>(&stream, max_histories)
                .map_err(mc_err)?,
            d_queue_b: rt
                .alloc_zeros::<u32>(&stream, max_histories)
                .map_err(mc_err)?,
            d_coll_queue: rt
                .alloc_zeros::<u32>(&stream, max_histories)
                .map_err(mc_err)?,
            d_sort_q_tmp: rt
                .alloc_zeros::<u32>(&stream, max_histories)
                .map_err(mc_err)?,
            d_energy_keys_a: rt
                .alloc_zeros::<u32>(&stream, max_histories)
                .map_err(mc_err)?,
            d_energy_keys_b: rt
                .alloc_zeros::<u32>(&stream, max_histories)
                .map_err(mc_err)?,
            d_keep_flags: rt
                .alloc_zeros::<u8>(&stream, max_histories)
                .map_err(mc_err)?,
            d_history_id: rt
                .alloc_zeros::<u32>(&stream, max_histories)
                .map_err(mc_err)?,
            d_crossings: rt
                .alloc_zeros::<u32>(&stream, max_histories)
                .map_err(mc_err)?,
            d_collisions: rt
                .alloc_zeros::<u32>(&stream, max_histories)
                .map_err(mc_err)?,
            d_route: rt
                .alloc_zeros::<u32>(&stream, max_histories)
                .map_err(mc_err)?,
            d_sigma_t: rt
                .alloc_zeros::<f64>(&stream, max_histories)
                .map_err(mc_err)?,
            d_sigma_a: rt
                .alloc_zeros::<f64>(&stream, max_histories)
                .map_err(mc_err)?,
            d_sigma_f: rt
                .alloc_zeros::<f64>(&stream, max_histories)
                .map_err(mc_err)?,
            d_sigma_maj: rt
                .alloc_zeros::<f64>(&stream, max_histories)
                .map_err(mc_err)?,
            d_lo: rt
                .alloc_zeros::<u32>(&stream, max_histories)
                .map_err(mc_err)?,
            d_t: rt
                .alloc_zeros::<f64>(&stream, max_histories)
                .map_err(mc_err)?,
            d_dist_b: rt
                .alloc_zeros::<f64>(&stream, max_histories)
                .map_err(mc_err)?,
            d_hit_sense: rt
                .alloc_zeros::<u8>(&stream, max_histories)
                .map_err(mc_err)?,
            d_hit_surface: rt
                .alloc_zeros::<u32>(&stream, max_histories)
                .map_err(mc_err)?,
            d_zone: rt
                .alloc_zeros::<u8>(&stream, max_histories)
                .map_err(mc_err)?,
            d_flight_dist: rt
                .alloc_zeros::<f64>(&stream, max_histories)
                .map_err(mc_err)?,
            d_secondaries: rt
                .alloc_zeros::<u32>(&stream, max_histories)
                .map_err(mc_err)?,
            d_fission_e: rt
                .alloc_zeros::<f64>(&stream, max_histories)
                .map_err(mc_err)?,
            d_fis_prefix: rt
                .alloc_zeros::<u32>(&stream, max_histories + 1)
                .map_err(mc_err)?,
            d_scan_block_sums: rt
                .alloc_zeros::<u32>(&stream, max_blocks)
                .map_err(mc_err)?,
            d_scan_block_offsets: rt
                .alloc_zeros::<u32>(&stream, max_blocks)
                .map_err(mc_err)?,
            d_scan_total: rt.alloc_zeros::<u32>(&stream, 1).map_err(mc_err)?,
            d_tally_scratch: rt
                .alloc_zeros::<f64>(&stream, scratch_len)
                .map_err(mc_err)?,
            d_status: rt
                .alloc_zeros::<u32>(&stream, max_histories)
                .map_err(mc_err)?,
            host_status: vec![0_u32; max_histories],
            rt,
            stream,
            kernels,
            compact_ws,
            reduce_ws,
            bank,
            next_bank,
            max_histories,
            max_tallies,
        })
    }

    /// Returns device name and compute capability metadata.
    #[must_use]
    pub fn device_info(&self) -> &atome_mc_cuda::driver::GpuDeviceInfo {
        &self.rt.info
    }

    fn sort_active_queue_by_energy(
        &mut self,
        active_a: bool,
        n_active: u32,
        n_hist: usize,
        ln_e_min: f64,
        inv_dln_16: f64,
    ) -> Result<(), McTransportError> {
        const N_BINS: u32 = 16;
        let n_act = usize::try_from(n_active)
            .map_err(|_| McTransportError::History("active overflow".into()))?;
        let n_hist_u32 = u32_of(n_hist, "n_hist")?;
        let grid_dim = n_active.div_ceil(DEFAULT_BLOCK_DIM);
        let d_q = if active_a {
            &mut self.d_queue_a
        } else {
            &mut self.d_queue_b
        };
        GpuLaunch::new(
            &self.stream,
            &self.kernels.energy_bucket_keys,
            desc_of("energy_bucket_keys").map_err(mc_err)?,
        )
        .const_u32(d_q, n_act)
        .const_f64(&self.bank.energy, n_hist)
        .mut_u32(&mut self.d_energy_keys_a, n_act)
        .f64(&ln_e_min)
        .f64(&inv_dln_16)
        .u32(&N_BINS)
        .u32(&n_hist_u32)
        .u32(&n_active)
        .launch_1d(grid_dim, DEFAULT_BLOCK_DIM)
        .map_err(mc_err)?;

        for bit in 0_u32..4 {
            let (k_in, k_out) = if bit % 2 == 0 {
                (&self.d_energy_keys_a, &mut self.d_energy_keys_b)
            } else {
                (&self.d_energy_keys_b, &mut self.d_energy_keys_a)
            };
            GpuLaunch::new(
                &self.stream,
                &self.kernels.energy_bit_flag,
                desc_of("energy_bit_flag").map_err(mc_err)?,
            )
            .const_u32(k_in, n_act)
            .mut_u8(&mut self.d_keep_flags, n_act)
            .u32(&bit)
            .u32(&n_active)
            .launch_1d(grid_dim, DEFAULT_BLOCK_DIM)
            .map_err(mc_err)?;

            let n_zeros = self
                .compact_ws
                .compact_device(
                    &self.rt,
                    &self.stream,
                    d_q,
                    &self.d_keep_flags,
                    &mut self.d_sort_q_tmp,
                    n_act,
                )
                .map_err(mc_err)?;

            let d_offsets = self.compact_ws.offsets_device();
            GpuLaunch::new(
                &self.stream,
                &self.kernels.energy_bit_scatter,
                desc_of("energy_bit_scatter").map_err(mc_err)?,
            )
            .const_u32(d_q, n_act)
            .const_u32(k_in, n_act)
            .const_u8(&self.d_keep_flags, n_act)
            .const_u32(d_offsets, n_act + 1)
            .mut_u32(&mut self.d_sort_q_tmp, n_act)
            .mut_u32(k_out, n_act)
            .u32(&n_zeros)
            .u32(&n_active)
            .launch_1d(grid_dim, DEFAULT_BLOCK_DIM)
            .map_err(mc_err)?;

            self.rt
                .dtod_copy(&self.stream, &self.d_sort_q_tmp, d_q, n_act)
                .map_err(mc_err)?;
        }
        Ok(())
    }

    fn check_status(&mut self, n: usize, label: &str) -> Result<(), McTransportError> {
        let slice = self
            .host_status
            .get_mut(..n)
            .ok_or_else(|| McTransportError::History("short status buffer".into()))?;
        self.rt
            .dtoh_into(&self.stream, &self.d_status, slice)
            .map_err(mc_err)?;
        for (idx, &code) in slice.iter().enumerate() {
            if code != 0 {
                return Err(McTransportError::History(format!(
                    "kernel {label} error status {code} at lane {idx}"
                )));
            }
        }
        Ok(())
    }

    /// Executes the persistent zero-host-copy fixed-source event loop.
    ///
    /// # Errors
    ///
    /// Returns [`McTransportError::History`] on capacity overflow, unsupported
    /// geometry, or CUDA kernel failure.
    #[allow(
        clippy::too_many_lines,
        clippy::too_many_arguments,
        reason = "single flat GPU transport driver avoids per-round wrapper overhead"
    )]
    pub fn run_fixed_source(
        &mut self,
        ctx: &TransportContext,
        regions: Option<&RegionMap>,
        woodcock_zone: Option<&SpxWoodcockPinZone>,
        tallies: &[TallyRequest],
        ce_mats: Option<&[CeMaterialData]>,
        opts: &EventRunOptions,
        physics_mode: PhysicsMode,
    ) -> Result<GpuFixedSourceRun, McTransportError> {
        ctx.config.validate()?;
        let n_hist = usize::try_from(ctx.config.histories_per_batch)
            .map_err(|_| McTransportError::History("histories overflow usize".into()))?;
        if n_hist > self.max_histories || tallies.len() > self.max_tallies {
            return Err(McTransportError::History(
                "batch size or tally count exceeds GpuTransportEngine capacity".into(),
            ));
        }
        let geom = GpuGeometrySpec::from_geometry(
            &ctx.geometry,
            regions,
            woodcock_zone,
            &ctx.materials,
        )?;
        let nd = GpuNuclearData::build(&ctx.materials, &ctx.tables, ce_mats, tallies)?;
        let t_start = Instant::now();
        let enc_src = encode_source(&ctx.source)?;
        let (src_kind, src_x, src_y, src_z, src_u, src_v, src_w, src_e) = (
            enc_src.kind,
            enc_src.x,
            enc_src.y,
            enc_src.z,
            enc_src.u,
            enc_src.v,
            enc_src.w,
            enc_src.energy,
        );

        let d_surf = self
            .rt
            .htod(&self.stream, &geom.surf_params)
            .map_err(mc_err)?;
        let d_cmat = self
            .rt
            .htod(&self.stream, &geom.cell_mats)
            .map_err(mc_err)?;
        let d_hex = self
            .rt
            .htod(&self.stream, &geom.hex_params)
            .map_err(mc_err)?;
        let d_grid = self.rt.htod(&self.stream, &nd.union_grid).map_err(mc_err)?;
        let d_mst = self
            .rt
            .htod(&self.stream, &nd.mat_sigma_t)
            .map_err(mc_err)?;
        let d_msa = self
            .rt
            .htod(&self.stream, &nd.mat_sigma_a)
            .map_err(mc_err)?;
        let d_msf = self
            .rt
            .htod(&self.stream, &nd.mat_sigma_f)
            .map_err(mc_err)?;
        let d_maj = self
            .rt
            .htod(&self.stream, &nd.majorant_grid)
            .map_err(mc_err)?;
        let d_awr = self.rt.htod(&self.stream, &nd.mat_awr).map_err(mc_err)?;
        let d_wa = self.rt.htod(&self.stream, &nd.mat_watt_a).map_err(mc_err)?;
        let d_wb = self.rt.htod(&self.stream, &nd.mat_watt_b).map_err(mc_err)?;
        let d_mnu = self.rt.htod(&self.stream, &nd.mat_nu).map_err(mc_err)?;
        let d_tkind = self.rt.htod(&self.stream, &nd.tally_kind).map_err(mc_err)?;
        let d_tcell = self.rt.htod(&self.stream, &nd.tally_cell).map_err(mc_err)?;
        let d_tsurf = self
            .rt
            .htod(&self.stream, &nd.tally_surface)
            .map_err(mc_err)?;
        let d_txs = self
            .rt
            .htod(&self.stream, &nd.mat_tally_xs)
            .map_err(mc_err)?;
        let d_hash = if let Some(hg) = &nd.hash_grid {
            Some((
                self.rt.htod(&self.stream, hg.offsets()).map_err(mc_err)?,
                hg.ln_e_min(),
                hg.inv_dln(),
                GPU_HASH_BINS,
            ))
        } else {
            None
        };

        let n_hist_u32 = u32_of(n_hist, "n_hist")?;
        let n_grid_u32 = u32_of(nd.union_grid.len(), "n_grid")?;
        let n_mats_u32 = u32_of(nd.n_mats, "n_mats")?;
        let n_tallies_u32 = u32_of(nd.n_tallies, "n_tallies")?;
        let n_tbuf_u32 = u32_of(nd.tally_kind.len(), "n_tallies_buf")?;
        let n_txs_u32 = u32_of(nd.mat_tally_xs.len(), "n_tally_xs")?;
        let n_cells_u32 = u32_of(geom.cell_mats.len(), "n_cells")?;
        let n_sbuf_u32 = u32_of(geom.surf_params.len(), "n_surf_buf")?;
        let n_red_slots = nd.n_tallies + 3;
        let scratch_len = n_red_slots * n_hist;
        let scratch_u32 = u32_of(scratch_len, "scratch_len")?;
        let e_min = nd.union_grid.first().copied().unwrap_or(1.0e-5);
        let e_max = nd.union_grid.last().copied().unwrap_or(2.0e7);
        let ln_e_min_sort = e_min.max(1.0e-30).ln();
        let ln_e_span = (e_max.max(e_min * 1.001).ln() - ln_e_min_sort).max(1.0e-9);
        let inv_dln_16 = 16.0 / ln_e_span;
        let phys_u32 = u32::from(physics_mode == PhysicsMode::ContinuousEnergy);
        let xs_bytes = (nd.union_grid.len()
            + nd.mat_sigma_t.len()
            + nd.mat_sigma_a.len()
            + nd.mat_sigma_f.len()
            + nd.majorant_grid.len()
            + nd.mat_nu.len()
            + nd.mat_tally_xs.len())
        .saturating_mul(8);
        let sort_stride: u64 =
            match opts.dispatch {
                crate::gpu::queues::DispatchOrder::ByEnergy => 1,
                crate::gpu::queues::DispatchOrder::Auto => {
                    if xs_bytes <= 24 * 1024 * 1024 { 0 } else { 8 }
                }
                _ => 0,
            };

        let mut batch_tally = BatchTally::default();
        for req in tallies {
            batch_tally.register(req)?;
        }
        let total_batches =
            u64::from(ctx.config.inactive_batches) + u64::from(ctx.config.active_batches);
        let norm = count_to_f64(ctx.config.histories_per_batch);
        let mut active_histories = 0_u64;
        let mut active_leaked = 0_u64;
        let mut active_absorbed = 0_u64;
        let mut total_rounds = 0_u64;
        let seed = ctx.config.seed;
        let mut d_leaked_f64 = self
            .rt
            .alloc_zeros::<f64>(&self.stream, n_hist)
            .map_err(mc_err)?;
        let mut d_absorbed_f64 = self
            .rt
            .alloc_zeros::<f64>(&self.stream, n_hist)
            .map_err(mc_err)?;
        let mut d_fission_f64 = self
            .rt
            .alloc_zeros::<f64>(&self.stream, n_hist)
            .map_err(mc_err)?;

        for batch in 0..total_batches {
            self.rt
                .memset_zeros(&self.stream, &mut self.d_tally_scratch)
                .map_err(mc_err)?;
            self.rt
                .memset_zeros(&self.stream, &mut d_leaked_f64)
                .map_err(mc_err)?;
            self.rt
                .memset_zeros(&self.stream, &mut d_absorbed_f64)
                .map_err(mc_err)?;
            self.rt
                .memset_zeros(&self.stream, &mut d_fission_f64)
                .map_err(mc_err)?;
            self.rt
                .memset_zeros(&self.stream, &mut self.d_secondaries)
                .map_err(mc_err)?;

            let batch_base = batch
                .saturating_mul(ctx.config.histories_per_batch)
                .saturating_mul(HISTORY_RNG_STRIDE);
            let seed_grid = n_hist_u32.div_ceil(DEFAULT_BLOCK_DIM);
            GpuLaunch::new(
                &self.stream,
                &self.kernels.seed_source_bank,
                desc_of("seed_source_bank").map_err(mc_err)?,
            )
            .mut_f64(&mut self.bank.x, n_hist)
            .mut_f64(&mut self.bank.y, n_hist)
            .mut_f64(&mut self.bank.z, n_hist)
            .mut_f64(&mut self.bank.u, n_hist)
            .mut_f64(&mut self.bank.v, n_hist)
            .mut_f64(&mut self.bank.w, n_hist)
            .mut_f64(&mut self.bank.energy, n_hist)
            .mut_f64(&mut self.bank.weight, n_hist)
            .mut_u32(&mut self.bank.cell, n_hist)
            .mut_u32(&mut self.bank.mat, n_hist)
            .mut_u64(&mut self.bank.rng_base, n_hist)
            .mut_u64(&mut self.bank.rng_stride, n_hist)
            .mut_u64(&mut self.bank.rng_ctr, n_hist)
            .mut_u32(&mut self.d_history_id, n_hist)
            .mut_u32(&mut self.d_crossings, n_hist)
            .mut_u32(&mut self.d_collisions, n_hist)
            .mut_u32(&mut self.d_route, n_hist)
            .mut_u32(&mut self.d_queue_a, n_hist)
            .const_f64(&d_surf, geom.surf_params.len())
            .const_u32(&d_cmat, geom.cell_mats.len())
            .mut_u32(&mut self.d_status, n_hist)
            .f64(&src_x)
            .f64(&src_y)
            .f64(&src_z)
            .f64(&src_u)
            .f64(&src_v)
            .f64(&src_w)
            .f64(&src_e)
            .u64(&seed)
            .u64(&batch_base)
            .u64(&HISTORY_RNG_STRIDE)
            .u32(&src_kind)
            .u32(&geom.geom_kind)
            .u32(&geom.n_surf)
            .u32(&n_sbuf_u32)
            .u32(&n_cells_u32)
            .u32(&n_hist_u32)
            .launch_1d(seed_grid, DEFAULT_BLOCK_DIM)
            .map_err(mc_err)?;

            let mut batch_rounds = 0_u64;
            let mut n_active = n_hist_u32;
            let mut active_a = true;
            while n_active > 0 {
                if batch_rounds >= MAX_BATCH_ROUNDS {
                    self.check_status(n_hist, "fixed_source_round_cap")?;
                    return Err(McTransportError::History(format!(
                        "GPU batch exceeded {MAX_BATCH_ROUNDS} rounds \
                         with {n_active} active"
                    )));
                }
                batch_rounds = batch_rounds.saturating_add(1);
                if sort_stride != 0
                    && n_active >= DEFAULT_BLOCK_DIM
                    && (batch_rounds - 1).is_multiple_of(sort_stride)
                {
                    self.sort_active_queue_by_energy(
                        active_a,
                        n_active,
                        n_hist,
                        ln_e_min_sort,
                        inv_dln_16,
                    )?;
                }
                let n_act = usize::try_from(n_active)
                    .map_err(|_| McTransportError::History("active overflow".into()))?;
                let grid_dim = n_active.div_ceil(DEFAULT_BLOCK_DIM);
                let (q_in, q_out) = if active_a {
                    (&self.d_queue_a, &mut self.d_queue_b)
                } else {
                    (&self.d_queue_b, &mut self.d_queue_a)
                };

                if let Some((d_ho, ln_min, inv_dln, n_bins)) = &d_hash {
                    GpuLaunch::new(
                        &self.stream,
                        &self.kernels.xs_lookup_hashed,
                        desc_of("xs_lookup_hashed").map_err(mc_err)?,
                    )
                    .const_u32(q_in, n_act)
                    .const_f64(&self.bank.energy, n_hist)
                    .const_u32(&self.bank.mat, n_hist)
                    .const_f64(&d_grid, nd.union_grid.len())
                    .const_u32(d_ho, d_ho.len())
                    .const_f64(&d_mst, nd.mat_sigma_t.len())
                    .const_f64(&d_msa, nd.mat_sigma_a.len())
                    .const_f64(&d_msf, nd.mat_sigma_f.len())
                    .mut_f64(&mut self.d_sigma_t, n_hist)
                    .mut_f64(&mut self.d_sigma_a, n_hist)
                    .mut_f64(&mut self.d_sigma_f, n_hist)
                    .mut_u32(&mut self.d_lo, n_hist)
                    .mut_f64(&mut self.d_t, n_hist)
                    .mut_u32(q_out, n_act)
                    .mut_u32(&mut self.d_status, n_hist)
                    .f64(ln_min)
                    .f64(inv_dln)
                    .u32(n_bins)
                    .u32(&n_grid_u32)
                    .u32(&n_mats_u32)
                    .u32(&n_hist_u32)
                    .u32(&n_active)
                    .launch_1d(grid_dim, DEFAULT_BLOCK_DIM)
                    .map_err(mc_err)?;
                } else {
                    GpuLaunch::new(
                        &self.stream,
                        &self.kernels.xs_lookup,
                        desc_of("xs_lookup").map_err(mc_err)?,
                    )
                    .const_u32(q_in, n_act)
                    .const_f64(&self.bank.energy, n_hist)
                    .const_u32(&self.bank.mat, n_hist)
                    .const_f64(&d_grid, nd.union_grid.len())
                    .const_f64(&d_mst, nd.mat_sigma_t.len())
                    .const_f64(&d_msa, nd.mat_sigma_a.len())
                    .const_f64(&d_msf, nd.mat_sigma_f.len())
                    .mut_f64(&mut self.d_sigma_t, n_hist)
                    .mut_f64(&mut self.d_sigma_a, n_hist)
                    .mut_f64(&mut self.d_sigma_f, n_hist)
                    .mut_u32(&mut self.d_lo, n_hist)
                    .mut_f64(&mut self.d_t, n_hist)
                    .mut_u32(q_out, n_act)
                    .mut_u32(&mut self.d_status, n_hist)
                    .u32(&n_grid_u32)
                    .u32(&n_mats_u32)
                    .u32(&n_hist_u32)
                    .u32(&n_active)
                    .launch_1d(grid_dim, DEFAULT_BLOCK_DIM)
                    .map_err(mc_err)?;
                }

                GpuLaunch::new(
                    &self.stream,
                    &self.kernels.geom_distance_csg,
                    desc_of("geom_distance_csg").map_err(mc_err)?,
                )
                .const_u32(q_in, n_act)
                .const_f64(&self.bank.x, n_hist)
                .const_f64(&self.bank.y, n_hist)
                .const_f64(&self.bank.z, n_hist)
                .const_f64(&self.bank.u, n_hist)
                .const_f64(&self.bank.v, n_hist)
                .const_f64(&self.bank.w, n_hist)
                .const_u32(&self.bank.cell, n_hist)
                .const_u32(&self.d_lo, n_hist)
                .const_f64(&self.d_t, n_hist)
                .const_f64(&d_surf, geom.surf_params.len())
                .const_f64(&d_maj, nd.majorant_grid.len())
                .mut_f64(&mut self.d_dist_b, n_hist)
                .mut_u8(&mut self.d_hit_sense, n_hist)
                .mut_u32(&mut self.d_hit_surface, n_hist)
                .mut_u8(&mut self.d_zone, n_hist)
                .mut_f64(&mut self.d_sigma_maj, n_hist)
                .mut_u32(&mut self.d_status, n_hist)
                .u32(&geom.geom_kind)
                .u32(&geom.n_surf)
                .u32(&n_sbuf_u32)
                .u32(&n_grid_u32)
                .u32(&n_hist_u32)
                .u32(&n_active)
                .launch_1d(grid_dim, DEFAULT_BLOCK_DIM)
                .map_err(mc_err)?;

                let n_mg_u32 = u32_of(nd.mat_sigma_t.len(), "n_mat_grid")?;
                GpuLaunch::new(
                    &self.stream,
                    &self.kernels.advance_track_and_tally,
                    desc_of("advance_track_and_tally").map_err(mc_err)?,
                )
                .const_u32(q_in, n_act)
                .mut_f64(&mut self.bank.x, n_hist)
                .mut_f64(&mut self.bank.y, n_hist)
                .mut_f64(&mut self.bank.z, n_hist)
                .const_f64(&self.bank.u, n_hist)
                .const_f64(&self.bank.v, n_hist)
                .const_f64(&self.bank.w, n_hist)
                .const_f64(&self.bank.weight, n_hist)
                .const_u32(&self.bank.cell, n_hist)
                .mut_u32(&mut self.bank.mat, n_hist)
                .const_u64(&self.bank.rng_base, n_hist)
                .const_u64(&self.bank.rng_stride, n_hist)
                .mut_u64(&mut self.bank.rng_ctr, n_hist)
                .const_u32(&self.d_history_id, n_hist)
                .const_u8(&self.d_zone, n_hist)
                .mut_f64(&mut self.d_sigma_t, n_hist)
                .mut_f64(&mut self.d_sigma_a, n_hist)
                .mut_f64(&mut self.d_sigma_f, n_hist)
                .const_f64(&self.d_sigma_maj, n_hist)
                .const_f64(&self.d_dist_b, n_hist)
                .const_u32(&self.d_lo, n_hist)
                .const_f64(&self.d_t, n_hist)
                .const_f64(&d_mst, nd.mat_sigma_t.len())
                .const_f64(&d_msa, nd.mat_sigma_a.len())
                .const_f64(&d_msf, nd.mat_sigma_f.len())
                .const_f64(&d_hex, 7)
                .const_u32(&d_tkind, nd.tally_kind.len())
                .const_u32(&d_tcell, nd.tally_cell.len())
                .const_f64(&d_txs, nd.mat_tally_xs.len())
                .mut_f64(&mut self.d_tally_scratch, scratch_len)
                .mut_f64(&mut self.d_flight_dist, n_hist)
                .mut_u32(&mut self.d_route, n_hist)
                .mut_u32(&mut self.d_status, n_hist)
                .u64(&seed)
                .u32(&geom.geom_kind)
                .u32(&n_grid_u32)
                .u32(&n_mats_u32)
                .u32(&n_mg_u32)
                .u32(&n_tallies_u32)
                .u32(&n_tbuf_u32)
                .u32(&n_txs_u32)
                .u32(&n_hist_u32)
                .u32(&scratch_u32)
                .u32(&n_hist_u32)
                .u32(&n_active)
                .launch_1d(grid_dim, DEFAULT_BLOCK_DIM)
                .map_err(mc_err)?;

                GpuLaunch::new(
                    &self.stream,
                    &self.kernels.surface_cross_csg,
                    desc_of("surface_cross_csg").map_err(mc_err)?,
                )
                .const_u32(q_in, n_act)
                .mut_f64(&mut self.bank.x, n_hist)
                .mut_f64(&mut self.bank.y, n_hist)
                .mut_f64(&mut self.bank.z, n_hist)
                .const_f64(&self.bank.u, n_hist)
                .const_f64(&self.bank.v, n_hist)
                .const_f64(&self.bank.w, n_hist)
                .const_f64(&self.bank.weight, n_hist)
                .mut_u32(&mut self.bank.cell, n_hist)
                .mut_u32(&mut self.bank.mat, n_hist)
                .const_u32(&self.d_history_id, n_hist)
                .mut_u32(&mut self.d_crossings, n_hist)
                .mut_u32(&mut self.d_route, n_hist)
                .const_f64(&self.d_dist_b, n_hist)
                .const_u8(&self.d_hit_sense, n_hist)
                .const_u32(&self.d_hit_surface, n_hist)
                .const_f64(&d_surf, geom.surf_params.len())
                .const_u32(&d_cmat, geom.cell_mats.len())
                .const_f64(&d_hex, 7)
                .const_u32(&d_tkind, nd.tally_kind.len())
                .const_u32(&d_tcell, nd.tally_cell.len())
                .const_u32(&d_tsurf, nd.tally_surface.len())
                .mut_f64(&mut self.d_tally_scratch, scratch_len)
                .mut_f64(&mut d_leaked_f64, n_hist)
                .mut_u32(&mut self.d_status, n_hist)
                .u32(&geom.geom_kind)
                .u32(&geom.n_surf)
                .u32(&n_sbuf_u32)
                .u32(&n_cells_u32)
                .u32(&n_tallies_u32)
                .u32(&n_tbuf_u32)
                .u32(&n_hist_u32)
                .u32(&scratch_u32)
                .u32(&n_hist_u32)
                .u32(&n_active)
                .launch_1d(grid_dim, DEFAULT_BLOCK_DIM)
                .map_err(mc_err)?;

                let zero_nu = 0.0_f64;
                let (coll_q, coll_n, coll_grid) =
                    if n_active >= COLLISION_COMPACT_MIN_ACTIVE {
                        GpuLaunch::new(
                            &self.stream,
                            &self.kernels.build_collision_flags,
                            desc_of("build_collision_flags").map_err(mc_err)?,
                        )
                        .const_u32(q_in, n_act)
                        .const_u32(&self.d_route, n_hist)
                        .mut_u8(&mut self.d_keep_flags, n_act)
                        .u32(&n_hist_u32)
                        .u32(&n_active)
                        .launch_1d(grid_dim, DEFAULT_BLOCK_DIM)
                        .map_err(mc_err)?;
                        let nc = self
                            .compact_ws
                            .compact_device(
                                &self.rt,
                                &self.stream,
                                q_in,
                                &self.d_keep_flags,
                                &mut self.d_coll_queue,
                                n_act,
                            )
                            .map_err(mc_err)?;
                        (&self.d_coll_queue, nc, nc.div_ceil(DEFAULT_BLOCK_DIM))
                    } else {
                        (q_in, n_active, grid_dim)
                    };
                if coll_n > 0 {
                    let coll_act = usize::try_from(coll_n).map_err(|_| {
                        McTransportError::History("coll active overflow".into())
                    })?;
                    GpuLaunch::new(
                        &self.stream,
                        &self.kernels.collision_ce,
                        desc_of("collision_ce").map_err(mc_err)?,
                    )
                    .const_u32(coll_q, coll_act)
                    .mut_f64(&mut self.bank.u, n_hist)
                    .mut_f64(&mut self.bank.v, n_hist)
                    .mut_f64(&mut self.bank.w, n_hist)
                    .mut_f64(&mut self.bank.energy, n_hist)
                    .const_u32(&self.bank.mat, n_hist)
                    .const_u64(&self.bank.rng_base, n_hist)
                    .const_u64(&self.bank.rng_stride, n_hist)
                    .mut_u64(&mut self.bank.rng_ctr, n_hist)
                    .const_u32(&self.d_history_id, n_hist)
                    .mut_u32(&mut self.d_collisions, n_hist)
                    .mut_u32(&mut self.d_route, n_hist)
                    .const_f64(&self.d_sigma_t, n_hist)
                    .const_f64(&self.d_sigma_a, n_hist)
                    .const_f64(&self.d_sigma_f, n_hist)
                    .const_u32(&self.d_lo, n_hist)
                    .const_f64(&self.d_t, n_hist)
                    .const_f64(&d_awr, nd.n_mats)
                    .const_f64(&d_wa, nd.n_mats)
                    .const_f64(&d_wb, nd.n_mats)
                    .const_f64(&d_mnu, nd.mat_nu.len())
                    .mut_u32(&mut self.d_secondaries, n_hist)
                    .mut_f64(&mut self.d_fission_e, n_hist)
                    .mut_f64(&mut d_fission_f64, n_hist)
                    .mut_f64(&mut d_absorbed_f64, n_hist)
                    .mut_u32(&mut self.d_status, n_hist)
                    .f64(&zero_nu)
                    .f64(&e_min)
                    .f64(&e_max)
                    .u64(&seed)
                    .u32(&phys_u32)
                    .u32(&n_grid_u32)
                    .u32(&n_mats_u32)
                    .u32(&n_mg_u32)
                    .u32(&n_hist_u32)
                    .u32(&n_hist_u32)
                    .u32(&coll_n)
                    .launch_1d(coll_grid, DEFAULT_BLOCK_DIM)
                    .map_err(mc_err)?;
                }

                GpuLaunch::new(
                    &self.stream,
                    &self.kernels.build_round_flags,
                    desc_of("build_round_flags").map_err(mc_err)?,
                )
                .const_u32(q_in, n_act)
                .const_u32(&self.d_route, n_hist)
                .mut_u8(&mut self.d_keep_flags, n_act)
                .u32(&n_hist_u32)
                .u32(&n_active)
                .launch_1d(grid_dim, DEFAULT_BLOCK_DIM)
                .map_err(mc_err)?;

                n_active = self
                    .compact_ws
                    .compact_device(
                        &self.rt,
                        &self.stream,
                        q_in,
                        &self.d_keep_flags,
                        q_out,
                        n_act,
                    )
                    .map_err(mc_err)?;
                active_a = !active_a;
                total_rounds = total_rounds.saturating_add(1);
            }

            self.check_status(n_hist, "fixed_source_batch")?;
            self.compact_ws
                .check_last_compact_status(&self.rt, &self.stream, n_hist)
                .map_err(mc_err)?;

            let red_vals = self
                .reduce_ws
                .reduce_device_tallies(
                    &self.rt,
                    &self.stream,
                    &self.d_tally_scratch,
                    n_hist,
                    nd.n_tallies.max(1),
                )
                .map_err(mc_err)?
                .to_vec();
            let leaked_sum = self
                .reduce_ws
                .reduce_device_tallies(&self.rt, &self.stream, &d_leaked_f64, n_hist, 1)
                .map_err(mc_err)?[0];
            let absorbed_sum = self
                .reduce_ws
                .reduce_device_tallies(&self.rt, &self.stream, &d_absorbed_f64, n_hist, 1)
                .map_err(mc_err)?[0];

            if batch >= u64::from(ctx.config.inactive_batches) {
                active_histories =
                    active_histories.saturating_add(ctx.config.histories_per_batch);
                #[allow(
                    clippy::as_conversions,
                    clippy::cast_possible_truncation,
                    clippy::cast_sign_loss,
                    reason = "exact integer counts summed in f64 fit u64"
                )]
                {
                    active_leaked =
                        active_leaked.saturating_add(leaked_sum.round() as u64);
                    active_absorbed =
                        active_absorbed.saturating_add(absorbed_sum.round() as u64);
                }
                let mut scores = Vec::with_capacity(nd.n_tallies);
                for val in red_vals.iter().take(nd.n_tallies) {
                    scores.push(*val / norm);
                }
                batch_tally.record_batch(&scores)?;
            }
        }

        let wall_s = t_start.elapsed().as_secs_f64().max(1.0e-9);
        let leakage_fraction = if active_histories == 0 {
            0.0
        } else {
            count_to_f64(active_leaked) / count_to_f64(active_histories)
        };
        Ok(GpuFixedSourceRun {
            summary: FixedSourceSummary {
                histories: active_histories,
                leaked: active_leaked,
                absorbed: active_absorbed,
                leakage_fraction,
                tallies: batch_tally.summarize(),
            },
            wall_s,
            active_particles_per_s: count_to_f64(active_histories) / wall_s,
            total_rounds,
        })
    }

    /// Executes the persistent zero-host-copy power-iteration `k_eff`
    /// eigenvalue loop with on-device prefix scan and fission-bank resampling.
    ///
    /// # Errors
    ///
    /// Returns [`McTransportError::History`] on capacity overflow, empty
    /// production bank, unsupported geometry, or CUDA failure.
    #[allow(
        clippy::too_many_lines,
        clippy::too_many_arguments,
        reason = "single flat GPU eigenvalue driver avoids per-batch host staging"
    )]
    pub fn run_eigenvalue(
        &mut self,
        ctx: &TransportContext,
        regions: Option<&RegionMap>,
        woodcock_zone: Option<&SpxWoodcockPinZone>,
        ce_mats: Option<&[CeMaterialData]>,
        fission: &FissionModel,
        eig_cfg: EigenvalueConfig,
        total_batches: u64,
        inactive_batches: u64,
        opts: &EventRunOptions,
        physics_mode: PhysicsMode,
    ) -> Result<GpuEigenvalueRun, McTransportError> {
        let _ = eig_cfg;
        ctx.config.validate()?;
        let n_hist = usize::try_from(ctx.config.histories_per_batch)
            .map_err(|_| McTransportError::History("histories overflow usize".into()))?;
        if n_hist > self.max_histories || total_batches == 0 {
            return Err(McTransportError::History(
                "invalid batch count or histories exceed GPU capacity".into(),
            ));
        }
        let geom = GpuGeometrySpec::from_geometry(
            &ctx.geometry,
            regions,
            woodcock_zone,
            &ctx.materials,
        )?;
        let nd = GpuNuclearData::build(&ctx.materials, &ctx.tables, ce_mats, &[])?;
        let t_start = Instant::now();
        let enc_src = encode_source(&ctx.source)?;
        let (src_kind, src_x, src_y, src_z, src_u, src_v, src_w, src_e) = (
            enc_src.kind,
            enc_src.x,
            enc_src.y,
            enc_src.z,
            enc_src.u,
            enc_src.v,
            enc_src.w,
            enc_src.energy,
        );

        let d_surf = self
            .rt
            .htod(&self.stream, &geom.surf_params)
            .map_err(mc_err)?;
        let d_cmat = self
            .rt
            .htod(&self.stream, &geom.cell_mats)
            .map_err(mc_err)?;
        let d_hex = self
            .rt
            .htod(&self.stream, &geom.hex_params)
            .map_err(mc_err)?;
        let d_grid = self.rt.htod(&self.stream, &nd.union_grid).map_err(mc_err)?;
        let d_mst = self
            .rt
            .htod(&self.stream, &nd.mat_sigma_t)
            .map_err(mc_err)?;
        let d_msa = self
            .rt
            .htod(&self.stream, &nd.mat_sigma_a)
            .map_err(mc_err)?;
        let d_msf = self
            .rt
            .htod(&self.stream, &nd.mat_sigma_f)
            .map_err(mc_err)?;
        let d_maj = self
            .rt
            .htod(&self.stream, &nd.majorant_grid)
            .map_err(mc_err)?;
        let d_awr = self.rt.htod(&self.stream, &nd.mat_awr).map_err(mc_err)?;
        let d_wa = self.rt.htod(&self.stream, &nd.mat_watt_a).map_err(mc_err)?;
        let d_wb = self.rt.htod(&self.stream, &nd.mat_watt_b).map_err(mc_err)?;
        let d_mnu = self.rt.htod(&self.stream, &nd.mat_nu).map_err(mc_err)?;
        let d_tkind = self.rt.htod(&self.stream, &nd.tally_kind).map_err(mc_err)?;
        let d_tcell = self.rt.htod(&self.stream, &nd.tally_cell).map_err(mc_err)?;
        let d_tsurf = self
            .rt
            .htod(&self.stream, &nd.tally_surface)
            .map_err(mc_err)?;
        let d_txs = self
            .rt
            .htod(&self.stream, &nd.mat_tally_xs)
            .map_err(mc_err)?;
        let d_hash = if let Some(hg) = &nd.hash_grid {
            Some((
                self.rt.htod(&self.stream, hg.offsets()).map_err(mc_err)?,
                hg.ln_e_min(),
                hg.inv_dln(),
                GPU_HASH_BINS,
            ))
        } else {
            None
        };

        let n_hist_u32 = u32_of(n_hist, "n_hist")?;
        let n_grid_u32 = u32_of(nd.union_grid.len(), "n_grid")?;
        let n_mats_u32 = u32_of(nd.n_mats, "n_mats")?;
        let n_mg_u32 = u32_of(nd.mat_sigma_t.len(), "n_mat_grid")?;
        let n_cells_u32 = u32_of(geom.cell_mats.len(), "n_cells")?;
        let n_sbuf_u32 = u32_of(geom.surf_params.len(), "n_surf_buf")?;
        let n_blocks = n_hist_u32.div_ceil(DEFAULT_BLOCK_DIM);
        let e_min = nd.union_grid.first().copied().unwrap_or(1.0e-5);
        let e_max = nd.union_grid.last().copied().unwrap_or(2.0e7);
        let ln_e_min_sort = e_min.max(1.0e-30).ln();
        let ln_e_span = (e_max.max(e_min * 1.001).ln() - ln_e_min_sort).max(1.0e-9);
        let inv_dln_16 = 16.0 / ln_e_span;
        let nu = fission.nu();
        let phys_u32 = u32::from(physics_mode == PhysicsMode::ContinuousEnergy);
        let seed = ctx.config.seed;
        let xs_bytes = (nd.union_grid.len()
            + nd.mat_sigma_t.len()
            + nd.mat_sigma_a.len()
            + nd.mat_sigma_f.len()
            + nd.majorant_grid.len()
            + nd.mat_nu.len()
            + nd.mat_tally_xs.len())
        .saturating_mul(8);
        let sort_stride: u64 =
            match opts.dispatch {
                crate::gpu::queues::DispatchOrder::ByEnergy => 1,
                crate::gpu::queues::DispatchOrder::Auto => {
                    if xs_bytes <= 24 * 1024 * 1024 { 0 } else { 8 }
                }
                _ => 0,
            };

        let mut d_leaked_f64 = self
            .rt
            .alloc_zeros::<f64>(&self.stream, n_hist)
            .map_err(mc_err)?;
        let mut d_absorbed_f64 = self
            .rt
            .alloc_zeros::<f64>(&self.stream, n_hist)
            .map_err(mc_err)?;
        let mut d_fission_f64 = self
            .rt
            .alloc_zeros::<f64>(&self.stream, n_hist)
            .map_err(mc_err)?;

        // Seed batch 0 on-device (subsequent batches resample purely on-device).
        GpuLaunch::new(
            &self.stream,
            &self.kernels.seed_source_bank,
            desc_of("seed_source_bank").map_err(mc_err)?,
        )
        .mut_f64(&mut self.bank.x, n_hist)
        .mut_f64(&mut self.bank.y, n_hist)
        .mut_f64(&mut self.bank.z, n_hist)
        .mut_f64(&mut self.bank.u, n_hist)
        .mut_f64(&mut self.bank.v, n_hist)
        .mut_f64(&mut self.bank.w, n_hist)
        .mut_f64(&mut self.bank.energy, n_hist)
        .mut_f64(&mut self.bank.weight, n_hist)
        .mut_u32(&mut self.bank.cell, n_hist)
        .mut_u32(&mut self.bank.mat, n_hist)
        .mut_u64(&mut self.bank.rng_base, n_hist)
        .mut_u64(&mut self.bank.rng_stride, n_hist)
        .mut_u64(&mut self.bank.rng_ctr, n_hist)
        .mut_u32(&mut self.d_history_id, n_hist)
        .mut_u32(&mut self.d_crossings, n_hist)
        .mut_u32(&mut self.d_collisions, n_hist)
        .mut_u32(&mut self.d_route, n_hist)
        .mut_u32(&mut self.d_queue_a, n_hist)
        .const_f64(&d_surf, geom.surf_params.len())
        .const_u32(&d_cmat, geom.cell_mats.len())
        .mut_u32(&mut self.d_status, n_hist)
        .f64(&src_x)
        .f64(&src_y)
        .f64(&src_z)
        .f64(&src_u)
        .f64(&src_v)
        .f64(&src_w)
        .f64(&src_e)
        .u64(&seed)
        .u64(&0_u64)
        .u64(&HISTORY_RNG_STRIDE)
        .u32(&src_kind)
        .u32(&geom.geom_kind)
        .u32(&geom.n_surf)
        .u32(&n_sbuf_u32)
        .u32(&n_cells_u32)
        .u32(&n_hist_u32)
        .launch_1d(n_blocks, DEFAULT_BLOCK_DIM)
        .map_err(mc_err)?;

        let mut k_history =
            Vec::with_capacity(usize::try_from(total_batches).unwrap_or(0));
        let mut total_rounds = 0_u64;
        let zero_u32 = 0_u32;
        let one_u32 = 1_u32;
        let n_hist_u32_copy = n_hist_u32;

        for batch in 0..total_batches {
            self.rt
                .memset_zeros(&self.stream, &mut self.d_secondaries)
                .map_err(mc_err)?;
            self.rt
                .memset_zeros(&self.stream, &mut d_leaked_f64)
                .map_err(mc_err)?;
            self.rt
                .memset_zeros(&self.stream, &mut d_absorbed_f64)
                .map_err(mc_err)?;
            self.rt
                .memset_zeros(&self.stream, &mut d_fission_f64)
                .map_err(mc_err)?;

            let mut batch_rounds = 0_u64;
            let mut n_active = n_hist_u32;
            let mut active_a = true;
            while n_active > 0 {
                if batch_rounds >= MAX_BATCH_ROUNDS {
                    self.check_status(n_hist, "eigenvalue_round_cap")?;
                    return Err(McTransportError::History(format!(
                        "GPU batch exceeded {MAX_BATCH_ROUNDS} rounds \
                         with {n_active} active"
                    )));
                }
                batch_rounds = batch_rounds.saturating_add(1);
                if sort_stride != 0
                    && n_active >= DEFAULT_BLOCK_DIM
                    && (batch_rounds - 1).is_multiple_of(sort_stride)
                {
                    self.sort_active_queue_by_energy(
                        active_a,
                        n_active,
                        n_hist,
                        ln_e_min_sort,
                        inv_dln_16,
                    )?;
                }
                let n_act = usize::try_from(n_active)
                    .map_err(|_| McTransportError::History("active overflow".into()))?;
                let grid_dim = n_active.div_ceil(DEFAULT_BLOCK_DIM);
                let (q_in, q_out) = if active_a {
                    (&self.d_queue_a, &mut self.d_queue_b)
                } else {
                    (&self.d_queue_b, &mut self.d_queue_a)
                };

                if let Some((d_ho, ln_min, inv_dln, n_bins)) = &d_hash {
                    GpuLaunch::new(
                        &self.stream,
                        &self.kernels.xs_lookup_hashed,
                        desc_of("xs_lookup_hashed").map_err(mc_err)?,
                    )
                    .const_u32(q_in, n_act)
                    .const_f64(&self.bank.energy, n_hist)
                    .const_u32(&self.bank.mat, n_hist)
                    .const_f64(&d_grid, nd.union_grid.len())
                    .const_u32(d_ho, d_ho.len())
                    .const_f64(&d_mst, nd.mat_sigma_t.len())
                    .const_f64(&d_msa, nd.mat_sigma_a.len())
                    .const_f64(&d_msf, nd.mat_sigma_f.len())
                    .mut_f64(&mut self.d_sigma_t, n_hist)
                    .mut_f64(&mut self.d_sigma_a, n_hist)
                    .mut_f64(&mut self.d_sigma_f, n_hist)
                    .mut_u32(&mut self.d_lo, n_hist)
                    .mut_f64(&mut self.d_t, n_hist)
                    .mut_u32(q_out, n_act)
                    .mut_u32(&mut self.d_status, n_hist)
                    .f64(ln_min)
                    .f64(inv_dln)
                    .u32(n_bins)
                    .u32(&n_grid_u32)
                    .u32(&n_mats_u32)
                    .u32(&n_hist_u32)
                    .u32(&n_active)
                    .launch_1d(grid_dim, DEFAULT_BLOCK_DIM)
                    .map_err(mc_err)?;
                } else {
                    GpuLaunch::new(
                        &self.stream,
                        &self.kernels.xs_lookup,
                        desc_of("xs_lookup").map_err(mc_err)?,
                    )
                    .const_u32(q_in, n_act)
                    .const_f64(&self.bank.energy, n_hist)
                    .const_u32(&self.bank.mat, n_hist)
                    .const_f64(&d_grid, nd.union_grid.len())
                    .const_f64(&d_mst, nd.mat_sigma_t.len())
                    .const_f64(&d_msa, nd.mat_sigma_a.len())
                    .const_f64(&d_msf, nd.mat_sigma_f.len())
                    .mut_f64(&mut self.d_sigma_t, n_hist)
                    .mut_f64(&mut self.d_sigma_a, n_hist)
                    .mut_f64(&mut self.d_sigma_f, n_hist)
                    .mut_u32(&mut self.d_lo, n_hist)
                    .mut_f64(&mut self.d_t, n_hist)
                    .mut_u32(q_out, n_act)
                    .mut_u32(&mut self.d_status, n_hist)
                    .u32(&n_grid_u32)
                    .u32(&n_mats_u32)
                    .u32(&n_hist_u32)
                    .u32(&n_active)
                    .launch_1d(grid_dim, DEFAULT_BLOCK_DIM)
                    .map_err(mc_err)?;
                }

                GpuLaunch::new(
                    &self.stream,
                    &self.kernels.geom_distance_csg,
                    desc_of("geom_distance_csg").map_err(mc_err)?,
                )
                .const_u32(q_in, n_act)
                .const_f64(&self.bank.x, n_hist)
                .const_f64(&self.bank.y, n_hist)
                .const_f64(&self.bank.z, n_hist)
                .const_f64(&self.bank.u, n_hist)
                .const_f64(&self.bank.v, n_hist)
                .const_f64(&self.bank.w, n_hist)
                .const_u32(&self.bank.cell, n_hist)
                .const_u32(&self.d_lo, n_hist)
                .const_f64(&self.d_t, n_hist)
                .const_f64(&d_surf, geom.surf_params.len())
                .const_f64(&d_maj, nd.majorant_grid.len())
                .mut_f64(&mut self.d_dist_b, n_hist)
                .mut_u8(&mut self.d_hit_sense, n_hist)
                .mut_u32(&mut self.d_hit_surface, n_hist)
                .mut_u8(&mut self.d_zone, n_hist)
                .mut_f64(&mut self.d_sigma_maj, n_hist)
                .mut_u32(&mut self.d_status, n_hist)
                .u32(&geom.geom_kind)
                .u32(&geom.n_surf)
                .u32(&n_sbuf_u32)
                .u32(&n_grid_u32)
                .u32(&n_hist_u32)
                .u32(&n_active)
                .launch_1d(grid_dim, DEFAULT_BLOCK_DIM)
                .map_err(mc_err)?;

                GpuLaunch::new(
                    &self.stream,
                    &self.kernels.advance_track_and_tally,
                    desc_of("advance_track_and_tally").map_err(mc_err)?,
                )
                .const_u32(q_in, n_act)
                .mut_f64(&mut self.bank.x, n_hist)
                .mut_f64(&mut self.bank.y, n_hist)
                .mut_f64(&mut self.bank.z, n_hist)
                .const_f64(&self.bank.u, n_hist)
                .const_f64(&self.bank.v, n_hist)
                .const_f64(&self.bank.w, n_hist)
                .const_f64(&self.bank.weight, n_hist)
                .const_u32(&self.bank.cell, n_hist)
                .mut_u32(&mut self.bank.mat, n_hist)
                .const_u64(&self.bank.rng_base, n_hist)
                .const_u64(&self.bank.rng_stride, n_hist)
                .mut_u64(&mut self.bank.rng_ctr, n_hist)
                .const_u32(&self.d_history_id, n_hist)
                .const_u8(&self.d_zone, n_hist)
                .mut_f64(&mut self.d_sigma_t, n_hist)
                .mut_f64(&mut self.d_sigma_a, n_hist)
                .mut_f64(&mut self.d_sigma_f, n_hist)
                .const_f64(&self.d_sigma_maj, n_hist)
                .const_f64(&self.d_dist_b, n_hist)
                .const_u32(&self.d_lo, n_hist)
                .const_f64(&self.d_t, n_hist)
                .const_f64(&d_mst, nd.mat_sigma_t.len())
                .const_f64(&d_msa, nd.mat_sigma_a.len())
                .const_f64(&d_msf, nd.mat_sigma_f.len())
                .const_f64(&d_hex, 7)
                .const_u32(&d_tkind, 1)
                .const_u32(&d_tcell, 1)
                .const_f64(&d_txs, nd.mat_tally_xs.len())
                .mut_f64(&mut self.d_tally_scratch, n_hist)
                .mut_f64(&mut self.d_flight_dist, n_hist)
                .mut_u32(&mut self.d_route, n_hist)
                .mut_u32(&mut self.d_status, n_hist)
                .u64(&seed)
                .u32(&geom.geom_kind)
                .u32(&n_grid_u32)
                .u32(&n_mats_u32)
                .u32(&n_mg_u32)
                .u32(&zero_u32)
                .u32(&one_u32)
                .u32(&n_mg_u32)
                .u32(&n_hist_u32)
                .u32(&n_hist_u32_copy)
                .u32(&n_hist_u32)
                .u32(&n_active)
                .launch_1d(grid_dim, DEFAULT_BLOCK_DIM)
                .map_err(mc_err)?;

                GpuLaunch::new(
                    &self.stream,
                    &self.kernels.surface_cross_csg,
                    desc_of("surface_cross_csg").map_err(mc_err)?,
                )
                .const_u32(q_in, n_act)
                .mut_f64(&mut self.bank.x, n_hist)
                .mut_f64(&mut self.bank.y, n_hist)
                .mut_f64(&mut self.bank.z, n_hist)
                .const_f64(&self.bank.u, n_hist)
                .const_f64(&self.bank.v, n_hist)
                .const_f64(&self.bank.w, n_hist)
                .const_f64(&self.bank.weight, n_hist)
                .mut_u32(&mut self.bank.cell, n_hist)
                .mut_u32(&mut self.bank.mat, n_hist)
                .const_u32(&self.d_history_id, n_hist)
                .mut_u32(&mut self.d_crossings, n_hist)
                .mut_u32(&mut self.d_route, n_hist)
                .const_f64(&self.d_dist_b, n_hist)
                .const_u8(&self.d_hit_sense, n_hist)
                .const_u32(&self.d_hit_surface, n_hist)
                .const_f64(&d_surf, geom.surf_params.len())
                .const_u32(&d_cmat, geom.cell_mats.len())
                .const_f64(&d_hex, 7)
                .const_u32(&d_tkind, 1)
                .const_u32(&d_tcell, 1)
                .const_u32(&d_tsurf, 1)
                .mut_f64(&mut self.d_tally_scratch, n_hist)
                .mut_f64(&mut d_leaked_f64, n_hist)
                .mut_u32(&mut self.d_status, n_hist)
                .u32(&geom.geom_kind)
                .u32(&geom.n_surf)
                .u32(&n_sbuf_u32)
                .u32(&n_cells_u32)
                .u32(&zero_u32)
                .u32(&one_u32)
                .u32(&n_hist_u32)
                .u32(&n_hist_u32_copy)
                .u32(&n_hist_u32)
                .u32(&n_active)
                .launch_1d(grid_dim, DEFAULT_BLOCK_DIM)
                .map_err(mc_err)?;

                let (coll_q, coll_n, coll_grid) =
                    if n_active >= COLLISION_COMPACT_MIN_ACTIVE {
                        GpuLaunch::new(
                            &self.stream,
                            &self.kernels.build_collision_flags,
                            desc_of("build_collision_flags").map_err(mc_err)?,
                        )
                        .const_u32(q_in, n_act)
                        .const_u32(&self.d_route, n_hist)
                        .mut_u8(&mut self.d_keep_flags, n_act)
                        .u32(&n_hist_u32)
                        .u32(&n_active)
                        .launch_1d(grid_dim, DEFAULT_BLOCK_DIM)
                        .map_err(mc_err)?;
                        let nc = self
                            .compact_ws
                            .compact_device(
                                &self.rt,
                                &self.stream,
                                q_in,
                                &self.d_keep_flags,
                                &mut self.d_coll_queue,
                                n_act,
                            )
                            .map_err(mc_err)?;
                        (&self.d_coll_queue, nc, nc.div_ceil(DEFAULT_BLOCK_DIM))
                    } else {
                        (q_in, n_active, grid_dim)
                    };
                if coll_n > 0 {
                    let coll_act = usize::try_from(coll_n).map_err(|_| {
                        McTransportError::History("coll active overflow".into())
                    })?;
                    GpuLaunch::new(
                        &self.stream,
                        &self.kernels.collision_ce,
                        desc_of("collision_ce").map_err(mc_err)?,
                    )
                    .const_u32(coll_q, coll_act)
                    .mut_f64(&mut self.bank.u, n_hist)
                    .mut_f64(&mut self.bank.v, n_hist)
                    .mut_f64(&mut self.bank.w, n_hist)
                    .mut_f64(&mut self.bank.energy, n_hist)
                    .const_u32(&self.bank.mat, n_hist)
                    .const_u64(&self.bank.rng_base, n_hist)
                    .const_u64(&self.bank.rng_stride, n_hist)
                    .mut_u64(&mut self.bank.rng_ctr, n_hist)
                    .const_u32(&self.d_history_id, n_hist)
                    .mut_u32(&mut self.d_collisions, n_hist)
                    .mut_u32(&mut self.d_route, n_hist)
                    .const_f64(&self.d_sigma_t, n_hist)
                    .const_f64(&self.d_sigma_a, n_hist)
                    .const_f64(&self.d_sigma_f, n_hist)
                    .const_u32(&self.d_lo, n_hist)
                    .const_f64(&self.d_t, n_hist)
                    .const_f64(&d_awr, nd.n_mats)
                    .const_f64(&d_wa, nd.n_mats)
                    .const_f64(&d_wb, nd.n_mats)
                    .const_f64(&d_mnu, nd.mat_nu.len())
                    .mut_u32(&mut self.d_secondaries, n_hist)
                    .mut_f64(&mut self.d_fission_e, n_hist)
                    .mut_f64(&mut d_fission_f64, n_hist)
                    .mut_f64(&mut d_absorbed_f64, n_hist)
                    .mut_u32(&mut self.d_status, n_hist)
                    .f64(&nu)
                    .f64(&e_min)
                    .f64(&e_max)
                    .u64(&seed)
                    .u32(&phys_u32)
                    .u32(&n_grid_u32)
                    .u32(&n_mats_u32)
                    .u32(&n_mg_u32)
                    .u32(&n_hist_u32)
                    .u32(&n_hist_u32)
                    .u32(&coll_n)
                    .launch_1d(coll_grid, DEFAULT_BLOCK_DIM)
                    .map_err(mc_err)?;
                }

                GpuLaunch::new(
                    &self.stream,
                    &self.kernels.build_round_flags,
                    desc_of("build_round_flags").map_err(mc_err)?,
                )
                .const_u32(q_in, n_act)
                .const_u32(&self.d_route, n_hist)
                .mut_u8(&mut self.d_keep_flags, n_act)
                .u32(&n_hist_u32)
                .u32(&n_active)
                .launch_1d(grid_dim, DEFAULT_BLOCK_DIM)
                .map_err(mc_err)?;

                n_active = self
                    .compact_ws
                    .compact_device(
                        &self.rt,
                        &self.stream,
                        q_in,
                        &self.d_keep_flags,
                        q_out,
                        n_act,
                    )
                    .map_err(mc_err)?;
                active_a = !active_a;
                total_rounds = total_rounds.saturating_add(1);
            }

            self.check_status(n_hist, "eigenvalue_batch")?;
            let nb_usize = usize::try_from(n_blocks)
                .map_err(|_| McTransportError::History("n_blocks overflow".into()))?;
            GpuLaunch::new(
                &self.stream,
                &self.kernels.scan_u32_blocks,
                desc_of("scan_u32_blocks").map_err(mc_err)?,
            )
            .const_u32(&self.d_secondaries, n_hist)
            .mut_u32(&mut self.d_fis_prefix, n_hist + 1)
            .mut_u32(&mut self.d_scan_block_sums, nb_usize)
            .u32(&n_hist_u32)
            .u32(&n_blocks)
            .launch_1d(n_blocks, DEFAULT_BLOCK_DIM)
            .map_err(mc_err)?;
            GpuLaunch::new(
                &self.stream,
                &self.kernels.scan_u32_top,
                desc_of("scan_u32_top").map_err(mc_err)?,
            )
            .const_u32(&self.d_scan_block_sums, nb_usize)
            .mut_u32(&mut self.d_scan_block_offsets, nb_usize)
            .mut_u32(&mut self.d_scan_total, 1)
            .u32(&n_blocks)
            .launch_1d(1, 1)
            .map_err(mc_err)?;
            GpuLaunch::new(
                &self.stream,
                &self.kernels.scan_u32_add,
                desc_of("scan_u32_add").map_err(mc_err)?,
            )
            .const_u32(&self.d_scan_block_offsets, nb_usize)
            .const_u32(&self.d_scan_total, 1)
            .mut_u32(&mut self.d_fis_prefix, n_hist + 1)
            .u32(&n_hist_u32)
            .u32(&n_blocks)
            .launch_1d(n_blocks, DEFAULT_BLOCK_DIM)
            .map_err(mc_err)?;

            let produced = self
                .rt
                .dtoh_scalar::<u32>(&self.stream, &self.d_scan_total)
                .map_err(mc_err)?;
            if produced == 0 {
                return Err(McTransportError::History(
                    "GPU empty production bank (no fission secondaries)".into(),
                ));
            }
            let k_batch = count_to_f64(u64::from(produced))
                / count_to_f64(ctx.config.histories_per_batch);
            k_history.push(k_batch);

            if batch + 1 < total_batches {
                let bank_rng_base = (1_u64 << 62).saturating_add(
                    (batch + 1)
                        .saturating_mul(ctx.config.histories_per_batch)
                        .saturating_mul(4),
                );
                let next_batch_base = (batch + 1)
                    .saturating_mul(ctx.config.histories_per_batch)
                    .saturating_mul(HISTORY_RNG_STRIDE);
                GpuLaunch::new(
                    &self.stream,
                    &self.kernels.resample_fission_bank,
                    desc_of("resample_fission_bank").map_err(mc_err)?,
                )
                .const_f64(&self.bank.x, n_hist)
                .const_f64(&self.bank.y, n_hist)
                .const_f64(&self.bank.z, n_hist)
                .const_f64(&self.d_fission_e, n_hist)
                .const_u32(&self.d_fis_prefix, n_hist + 1)
                .mut_f64(&mut self.next_bank.x, n_hist)
                .mut_f64(&mut self.next_bank.y, n_hist)
                .mut_f64(&mut self.next_bank.z, n_hist)
                .mut_f64(&mut self.next_bank.u, n_hist)
                .mut_f64(&mut self.next_bank.v, n_hist)
                .mut_f64(&mut self.next_bank.w, n_hist)
                .mut_f64(&mut self.next_bank.energy, n_hist)
                .mut_f64(&mut self.next_bank.weight, n_hist)
                .mut_u32(&mut self.next_bank.cell, n_hist)
                .mut_u32(&mut self.next_bank.mat, n_hist)
                .mut_u64(&mut self.next_bank.rng_base, n_hist)
                .mut_u64(&mut self.next_bank.rng_stride, n_hist)
                .mut_u64(&mut self.next_bank.rng_ctr, n_hist)
                .mut_u32(&mut self.d_history_id, n_hist)
                .mut_u32(&mut self.d_crossings, n_hist)
                .mut_u32(&mut self.d_collisions, n_hist)
                .mut_u32(&mut self.d_route, n_hist)
                .mut_u32(&mut self.d_queue_a, n_hist)
                .const_f64(&d_surf, geom.surf_params.len())
                .const_u32(&d_cmat, geom.cell_mats.len())
                .mut_u32(&mut self.d_status, n_hist)
                .u64(&seed)
                .u64(&bank_rng_base)
                .u64(&next_batch_base)
                .u64(&HISTORY_RNG_STRIDE)
                .u32(&geom.geom_kind)
                .u32(&geom.n_surf)
                .u32(&n_sbuf_u32)
                .u32(&n_cells_u32)
                .u32(&n_hist_u32)
                .launch_1d(n_blocks, DEFAULT_BLOCK_DIM)
                .map_err(mc_err)?;
                core::mem::swap(&mut self.bank, &mut self.next_bank);
            }
        }

        let skip = usize::try_from(inactive_batches)
            .unwrap_or(0)
            .min(k_history.len());
        let active = &k_history[skip..];
        let k_mean = if active.is_empty() {
            f64::NAN
        } else {
            active.iter().sum::<f64>()
                / count_to_f64(u64::try_from(active.len()).unwrap_or(1))
        };
        let se_pcm = if active.len() < 2 {
            f64::NAN
        } else {
            let nf = count_to_f64(u64::try_from(active.len()).unwrap_or(1));
            let ss: f64 = active.iter().map(|k| (k - k_mean) * (k - k_mean)).sum();
            (ss / (nf * (nf - 1.0))).max(0.0).sqrt() * 1.0e5
        };
        let active_histories = u64::try_from(active.len())
            .unwrap_or(0)
            .saturating_mul(ctx.config.histories_per_batch);
        let wall_s = t_start.elapsed().as_secs_f64().max(1.0e-9);
        Ok(GpuEigenvalueRun {
            k_history,
            k_mean,
            se_pcm,
            active_histories,
            wall_s,
            active_particles_per_s: count_to_f64(active_histories) / wall_s,
            total_rounds,
        })
    }
}

#[cfg(feature = "cuda")]
struct EncodedSource {
    kind: u32,
    x: f64,
    y: f64,
    z: f64,
    u: f64,
    v: f64,
    w: f64,
    energy: f64,
}

#[cfg(feature = "cuda")]
fn encode_source(src: &SourceDist) -> Result<EncodedSource, McTransportError> {
    match src {
        SourceDist::Point { position, energy } => Ok(EncodedSource {
            kind: 0,
            x: position.x,
            y: position.y,
            z: position.z,
            u: 1.0,
            v: 0.0,
            w: 0.0,
            energy: *energy,
        }),
        SourceDist::Beam {
            position,
            direction,
            energy,
        } => Ok(EncodedSource {
            kind: 1,
            x: position.x,
            y: position.y,
            z: position.z,
            u: direction.u,
            v: direction.v,
            w: direction.w,
            energy: *energy,
        }),
        SourceDist::Volume { .. } | SourceDist::DeuteriumTritium => {
            Err(McTransportError::Source(
                "GPU seed_source_bank supports Point and Beam sources".into(),
            ))
        }
    }
}

// - tests section                                                                    - //

#[cfg(test)]
mod tests {
    use super::*;
    use crate::decks::{
        build_tier1_sphere_model, build_tier2_spx_model, build_tier3_fusion_model,
    };

    #[test]
    fn gpu_geometry_and_nuclear_data_encode_all_tiers()
    -> Result<(), Box<dyn std::error::Error>> {
        let jez = build_tier1_sphere_model("icbep-jezebel", 64, 1)?;
        let gj = GpuGeometrySpec::from_geometry(
            &jez.transport.geometry,
            jez.regions.as_ref(),
            None,
            &jez.transport.materials,
        )?;
        assert_eq!(gj.geom_kind, 1);
        assert_eq!(gj.n_surf, 1);

        let spx_het = build_tier2_spx_model("spx-cmp-het", 64, 2)?;
        let gs = GpuGeometrySpec::from_geometry(
            &spx_het.transport.geometry,
            Some(&spx_het.macro_regions),
            spx_het.woodcock_pin_zone.as_ref(),
            &spx_het.transport.materials,
        )?;
        assert_eq!(gs.geom_kind, 3);
        assert_eq!(gs.n_surf, 4);
        assert!(gs.hex_params[0] > 0.0);

        let fusion = build_tier3_fusion_model("fusion-dt-lipb", 64, 3)?;
        let gf = GpuGeometrySpec::from_geometry(
            &fusion.transport.geometry,
            Some(&fusion.regions),
            None,
            &fusion.transport.materials,
        )?;
        assert_eq!(gf.geom_kind, 1);
        assert_eq!(gf.n_surf, 4);

        let nd = GpuNuclearData::build(
            &fusion.transport.materials,
            &fusion.transport.tables,
            None,
            &[],
        )?;
        assert_eq!(nd.n_mats, 4);
        assert_eq!(nd.mat_sigma_t.len(), 4 * nd.union_grid.len());
        assert_eq!(nd.majorant_grid.len(), nd.union_grid.len());
        Ok(())
    }
}
