// SPDX-License-Identifier: MIT

//! Multi-group `SP3`/`P1` finite-volume neutronics, Trigonal-Z `NEM`, `DGFEM` `S_N`
//! prism transport, `2D`/`2D-1D` Method of Characteristics (`MOC`), Bondarenko `XS`
//! evaluation, `GET` assembly discontinuity factors (`ADF`), soluble-boron search,
//! eigenvalue (`odCMFD`, Wielandt, Krylov-Schur) with optional thermal upscatter, exact
//! discrete adjoints, `GPT`/`GLLS` sensitivity and assimilation, and `PCQM` transients.
//!
//! Public entry points are re-exported at the crate root for downstream callers.
//! Internal helpers cover envelope/nested-dissection `2x2` block Cholesky (`envelope`, `ndchol`),
//! slab-parallel coarse `ILU(0)` `BiCGSTAB` (`coarse_krylov`), and Wielandt iteration (`wielandt_iter`).
//!
//! # Examples
//!
//! ## Dyadic quantization (`ATG`)
//!
//! ```
//! let (q, rel_err) = atome_neutronics::quantize_dyadic(&[1.0, 0.5], 16);
//! assert_eq!(q, vec![1.0, 0.5]);
//! assert!(rel_err <= 1e-12);
//! ```
//!
//! ## Analytical 2-group infinite multiplication factor
//!
//! ```
//! use std::sync::Arc;
//! use atome_data::{CsrMatrixF64, MacroXsField, MacroXsState};
//!
//! let mut st = MacroXsState::zeros(2, 1);
//! st.sig_t = vec![0.20, 0.35];
//! st.sig_tr = vec![0.20, 0.35];
//! st.sig_t2 = vec![0.20, 0.35];
//! st.d0 = vec![1.0 / 0.60, 1.0 / 1.05];
//! st.d2 = vec![1.0 / 1.40, 1.0 / 2.45];
//! st.sig_a = vec![0.015, 0.080];
//! st.nu_sig_f = vec![0.025, 0.145];
//! st.chi = vec![1.0, 0.0];
//! st.chi_p = vec![1.0, 0.0];
//! st.chi_d = vec![1.0, 0.0];
//! st.beta_i = vec![0.0065];
//! st.inv_vel = vec![1.0e-9, 1.0e-7];
//! st.sig_s0 = Arc::new(CsrMatrixF64 {
//!     n_rows: 2,
//!     n_cols: 2,
//!     indptr: vec![0, 1, 3],
//!     indices: vec![0, 0, 1],
//!     values: vec![0.155, 0.030, 0.270],
//! });
//! let xs = MacroXsField::from_single_state(1, 2, 1, st)?;
//! let k_inf = atome_neutronics::two_group_kinf(&xs, 0)?;
//! assert!(k_inf.is_finite() && k_inf > 0.0);
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
//!
//! ## Within-group `SP3` solve with opaque `Block2x2Precond`
//!
//! ```
//! use std::sync::Arc;
//! use atome_data::{CsrMatrixF64, MacroXsField, MacroXsState};
//! use atome_mesh::{BoundaryCond, RzMesh};
//! use atome_neutronics::{
//!     Block2x2Precond, PrecondKind, assemble_within_group_sp3, solve_sp3_pcg_precond,
//! };
//!
//! let mesh = RzMesh::new(
//!     vec![0.0, 20.0, 40.0],
//!     vec![0.0, 25.0, 50.0],
//!     vec![0; 4],
//!     BoundaryCond::Vacuum,
//! )?;
//! let mut st = MacroXsState::zeros(1, 0);
//! st.sig_t = vec![0.25];
//! st.sig_tr = vec![0.25];
//! st.sig_t2 = vec![0.25];
//! st.d0 = vec![1.0 / 0.75];
//! st.d2 = vec![1.0 / 1.75];
//! st.sig_a = vec![0.03];
//! st.chi = vec![1.0];
//! st.chi_p = vec![1.0];
//! st.inv_vel = vec![1.0e-8];
//! st.sig_s0 = Arc::new(CsrMatrixF64 {
//!     n_rows: 1,
//!     n_cols: 1,
//!     indptr: vec![0, 1],
//!     indices: vec![0],
//!     values: vec![0.22],
//! });
//! let xs = MacroXsField::from_single_state(4, 1, 0, st)?;
//! let (mat, _bdy) = assemble_within_group_sp3(&mesh, &xs, 0)?;
//! let precond = Block2x2Precond::build(&mat, PrecondKind::Auto)?;
//! let rhs = vec![1.0_f64; 8];
//! let (phi, _iters) = solve_sp3_pcg_precond(&mat, &precond, &rhs, None, 1.0e-12, 200)?;
//! assert!(phi.iter().all(|v| v.is_finite()));
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
//!
//! ## Multi-group `SP3` eigenvalue solve
//!
//! ```
//! use std::sync::Arc;
//! use atome_data::{CsrMatrixF64, EigenTol, MacroXsField, MacroXsState};
//! use atome_mesh::{BoundaryCond, RzMesh};
//! use atome_neutronics::{
//!     EigenConfig, FvmNeutronicsSolver, MultiGroupOperator, TransportMode,
//! };
//!
//! let mesh = RzMesh::new(
//!     vec![0.0, 30.0, 60.0],
//!     vec![0.0, 40.0, 80.0],
//!     vec![0; 4],
//!     BoundaryCond::Vacuum,
//! )?;
//! let mut st = MacroXsState::zeros(2, 1);
//! st.sig_t = vec![0.20, 0.35];
//! st.sig_tr = vec![0.20, 0.35];
//! st.sig_t2 = vec![0.20, 0.35];
//! st.d0 = vec![1.0 / 0.60, 1.0 / 1.05];
//! st.d2 = vec![1.0 / 1.40, 1.0 / 2.45];
//! st.sig_a = vec![0.015, 0.080];
//! st.nu_sig_f = vec![0.025, 0.145];
//! st.chi = vec![1.0, 0.0];
//! st.chi_p = vec![1.0, 0.0];
//! st.chi_d = vec![1.0, 0.0];
//! st.beta_i = vec![0.0065];
//! st.inv_vel = vec![1.0e-9, 1.0e-7];
//! st.sig_s0 = Arc::new(CsrMatrixF64 {
//!     n_rows: 2,
//!     n_cols: 2,
//!     indptr: vec![0, 1, 3],
//!     indices: vec![0, 0, 1],
//!     values: vec![0.155, 0.030, 0.270],
//! });
//! let xs = MacroXsField::from_single_state(4, 2, 1, st)?;
//! let cfg = EigenConfig::default();
//! let op = MultiGroupOperator::assemble(TransportMode::TransportSp3, &mesh, &xs, cfg.precond)?;
//! let solver = FvmNeutronicsSolver::new(TransportMode::TransportSp3, cfg);
//! let sol = solver.solve_eigenvalue_with_guess(&op, &EigenTol::production(), None)?;
//! assert!(sol.keff > 0.0 && sol.residual < 1.0e-8);
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```

pub mod adf;
pub mod atg;
pub mod boron;
pub mod cmfd;
mod coarse_krylov;
pub mod eigen;
mod envelope;
pub mod error;
pub mod gpt;
pub mod krylov;
pub mod lattice;
pub mod moc;
mod ndchol;
pub mod nem;
pub mod ordering;
pub mod sn;
pub mod sp3;
pub mod sph;
pub mod transient;
mod wielandt_iter;
pub mod xs;

pub use error::{NeutronicsError, Result as NeutronicsResult};

pub use adf::FaceAdfTable;
pub use atg::{
    ANTI_BLOAT_RATIO_CAP, AtgCompressedTrajectory, AtgDyadicCertifier, AtgLayoutDecision,
    AtgLayoutOptimizer, AtgTrajectoryManifest, BipartitionRank, OZAKI_GUARD_BITS_MIN,
    OZAKI_MAX_SLICES, OZAKI_SCALE_F64, OZAKI_SLICE_BITS, PackedOzakiMatrix,
    SnAtgCompressionRow, SnAtgManifest, SnCompressedAngularFlux, ThinSvd, TtTensor,
    TwoErrorBudget, analyze_sn_angular_flux_atg, bipartition_eps_rank,
    compress_flux_trajectory_atg, compress_sn_angular_flux_atg, dp4a_packed_ref,
    ozaki_gemm_packed_cpu_ref, quantize_dyadic,
};
pub use boron::{
    BoronSearchConfig, BoronSearchResult, apply_soluble_boron_macro_xs,
    find_critical_boron_ppm,
};
pub use cmfd::coarse_iter::{
    COARSE_REDUCE_BLOCK, COARSE_REDUCE_MAX_BLOCKS, CoarseEigenSolver, CoarseLinAlg,
    CoarseOutcome, CoarseRequest, CoarseSlot, CoarseSystem, HostCoarseEigen,
    HostCoarseLinAlg, blocked_dot3, coarse_eigen_iterate, coarse_reduce_grid,
    validate_coarse_system,
};
pub use cmfd::resident::{
    BatchMember, BatchedResidentBackend, BatchedStageTimings, CoarseRestriction,
    HostBatchedBackend, HostResidentBackend, HostRestrict, HostRestrictScratch,
    HostStreamingBackend, InnerCfg, ResidentCmfdBackend, ResidentTables,
    StreamingBatchedBackend, resident_cmfd_unsupported, solve_adjoint_cmfd_resident,
    solve_adjoint_cmfd_resident_partitioned, solve_eigenvalue_cmfd_resident,
    solve_eigenvalue_cmfd_resident_batched,
    solve_eigenvalue_cmfd_resident_batched_shared_base,
    solve_eigenvalue_cmfd_resident_batched_streaming,
    solve_eigenvalue_cmfd_resident_batched_streaming_pipelined,
    solve_eigenvalue_cmfd_resident_partitioned,
};
pub use cmfd::{
    CmfdConfig, CmfdEigenSolution, CmfdGroupMode, CoarseCmfdOperator, CoarseGroupMap,
    CpuFineGroupSweeper, FineGroupSweeper, SpatialPartition, condense_cmfd_operator,
    condense_cmfd_operator_with_mode, condense_coarse_flux, solve_adjoint_cmfd,
    solve_adjoint_cmfd_partitioned, solve_adjoint_cmfd_partitioned_with_sweeper,
    solve_adjoint_cmfd_with_sweeper, solve_eigenvalue_cmfd,
    solve_eigenvalue_cmfd_partitioned, solve_eigenvalue_cmfd_partitioned_with_sweeper,
    solve_eigenvalue_cmfd_with_sweeper,
};
pub use eigen::{
    AssembleProfile, EigenConfig, EigenProfile, EigenSolution, EigenSolverKind,
    FlatScatterView, FvmNeutronicsSolver, KineticsParams, MultiGroupOperator,
    NeutronicsOperator, SpaceTimeCmfd, SpaceTimeLinearCache, StateScatter,
    StateScatterView, TimeShiftedMPrecond, compute_kinetics_params,
    exact_perturbation_rho, normalize_power,
};
pub use gpt::{
    GllsConfig, GllsResult, GptParameterPert, GptResponseRatio, GptResult,
    compute_keff_sensitivities_gpt, run_glls_assimilation, sandwich_variance,
    solve_gpt_response_ratio_sensitivity, transpose_csr_c58,
};
pub use krylov::{
    Block2x2Precond, CompactSp3View, KrylovProfile, PrecondKind, ScalarPrecond,
    bicgstab_matrix_free, eisenstat_walker_tol, gmres_matrix_free, p1_matvec,
    solve_p1_pcg_precond, solve_p1_pcg_profiled, solve_sp3_pcg_precond,
    solve_sp3_pcg_profiled, sp3_matvec,
};
pub use moc::{
    Moc2d1dConfig, Moc2d1dSolution, Moc2d1dSolver, Moc2dSolver, MocEigenSolution,
    MocFsrRegion, MocHomogenizedXs, MocLatticeSpec, MocPinCellSpec, MocRay,
    MocRaySegment, MocRayTrace, MocSolverConfig, PolarQuadrature, TY3_SIN_THETA,
    TY3_WEIGHTS, build_cyclic_ray_trace,
};
pub use nem::{
    NemMeshSetup, NemNode1d, NemWarmState, NodalEigenSolution, NodalKrylovSolver,
    NodalOperator, Sp3EigenModes, TransverseLeakageOrder, TrigonalNemConfig,
    TrigonalNemSolver, TwoNodeSp3Current, blend_partial_rod_macro_xs,
    compute_nodal_kinetics_params, solve_boundary_sp3_current,
    solve_two_node_sp3_current, solve_two_node_sp3_current_with_adf, sp3_1d_eigen_modes,
};
pub use sn::{
    DiscreteAngle, SnAnisoScatter, SnConfig, SnEigenSolution, SnPrismSolver,
    SnQuadrature, SnScatterOrder, build_quadrature, eval_real_sh,
};
pub use sp3::{
    CompactSp3CellSubset, MeshSparsityPattern, TransportMode, WithinGroupOperator,
    assemble_compact_sp3_cell_subset, assemble_within_group, assemble_within_group_p1,
    assemble_within_group_p1_with_adf, assemble_within_group_p1_with_pattern,
    assemble_within_group_sp3, assemble_within_group_sp3_with_adf,
    assemble_within_group_sp3_with_pattern, assemble_within_group_with_pattern,
    build_mesh_bsr_pattern, collect_incident_faces, solve_p1_pcg, solve_sp3_pcg,
    solve_within_group_pcg,
};
pub use sph::{
    MeshSphConfig, MeshSphResult, apply_region_sph_to_macro_xs, calibrate_tri1_mesh_sph,
    coarsen_macro_xs_tri_k_to_tri1,
};
pub use transient::{
    CrossSectionProvider, ExpDiffWeights, FixedThModel, FvmTransientSolver,
    IrradiationHistory, PrkParams, PrkState, SpaceTimeLinearBackend, TransientConfig,
    TransientExpansionConfig, TransientSolver, TransientState,
    advance_decay_heat_precursors, advance_delayed_precursors,
    compute_dynamic_prk_params, decay_heat_power_from_precursors, exp_diff_weights,
    init_decay_heat_precursors, init_delayed_precursors, integrate_prk_radau_iia,
    radau_iia_prk_step, take_transient_phase_secs,
};
pub use wielandt_iter::{
    HostWielandtLinAlg, WielandtLinAlg, WielandtSlot, WielandtStats, wielandt_solve,
};
pub use xs::{BondarenkoXsProvider, ShieldedMicroXs, two_group_kinf};

// - constants section                                                                - //

/// Human-readable crate identifier returned by CLI diagnostics.
pub const CRATE_NAME: &str = "atome-neutronics";

// - functions section                                                                - //

/// Smoke link check exercising `atome-mesh` and `atome-kernel` linkage.
#[must_use]
pub fn smoke_link() -> (&'static str, u32) {
    (
        atome_mesh::CRATE_NAME,
        atome_kernel::smoke_checked_add(1, 1),
    )
}
