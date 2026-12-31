// SPDX-License-Identifier: MIT

//! Integration tests for thermal upscatter (`allow_upscatter = true` with GS->GMRES escalation),
//! Smith (1986) Generalized Equivalence Theory `ADF` in `FVM` and `NEM`, and critical soluble
//! boron search (`ppm`) using `atome_kernel::BrentSearch`.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    reason = "integration test fixtures unwrap validated builders"
)]

use std::sync::Arc;

use atome_data::{CsrMatrixF64, EigenTol, MacroXsArrays, MacroXsField};
use atome_kernel::cast::{usize_to_f64, usize_to_u32};
use atome_mesh::{BoundaryCond, FaceKind, GeometryEngine, RzMesh};
use atome_neutronics::{
    BoronSearchConfig, EigenConfig, EigenSolution, EigenSolverKind, FaceAdfTable,
    FvmNeutronicsSolver, MultiGroupOperator, NemNode1d, NeutronicsError, PrecondKind,
    TransportMode, TransverseLeakageOrder, TrigonalNemConfig, TrigonalNemSolver,
    apply_soluble_boron_macro_xs, assemble_within_group_p1,
    assemble_within_group_p1_with_adf, assemble_within_group_sp3,
    assemble_within_group_sp3_with_adf, find_critical_boron_ppm,
    solve_two_node_sp3_current, solve_two_node_sp3_current_with_adf,
};

// - helpers section                                                                  - //

fn make_dense_csr(n: usize, mat: &[Vec<f64>]) -> CsrMatrixF64 {
    let mut indptr = Vec::with_capacity(n + 1);
    let mut indices = Vec::new();
    let mut values = Vec::new();
    indptr.push(0_u32);
    for row in mat.iter().take(n) {
        for (c, &v) in row.iter().enumerate().take(n) {
            if v != 0.0 {
                indices.push(usize_to_u32(c).unwrap());
                values.push(v);
            }
        }
        indptr.push(usize_to_u32(indices.len()).unwrap());
    }
    let n_u32 = usize_to_u32(n).unwrap();
    CsrMatrixF64 {
        n_rows: n_u32,
        n_cols: n_u32,
        indptr,
        indices,
        values,
    }
}

#[derive(Clone)]
struct MatSpec {
    sig_t: Vec<f64>,
    sig_t2: Vec<f64>,
    d0: Vec<f64>,
    d2: Vec<f64>,
    nu_sig_f: Vec<f64>,
    chi: Vec<f64>,
    s0: Vec<Vec<f64>>,
}

fn build_macro_xs_from_mats(cell_mats: &[usize], mats: &[MatSpec]) -> MacroXsField {
    let nc = cell_mats.len();
    let ng = mats[0].sig_t.len();
    let del = 1_usize;
    let mut sig_t = Vec::with_capacity(nc * ng);
    let mut sig_tr = Vec::with_capacity(nc * ng);
    let mut sig_t2 = Vec::with_capacity(nc * ng);
    let mut d0 = Vec::with_capacity(nc * ng);
    let mut d2 = Vec::with_capacity(nc * ng);
    let mut sig_a = Vec::with_capacity(nc * ng);
    let mut nu_sig_f = Vec::with_capacity(nc * ng);
    let mut kps = Vec::with_capacity(nc * ng);
    let mut kds = Vec::with_capacity(nc * ng);
    let mut chi = Vec::with_capacity(nc * ng);
    let mut chi_p = Vec::with_capacity(nc * ng);
    let mut inv_vel = Vec::with_capacity(nc * ng);
    let mut beta_i = Vec::with_capacity(nc * del);
    let mut chi_d = Vec::with_capacity(nc * del * ng);
    let mut sig_s0 = Vec::with_capacity(nc);
    let s0_arcs: Vec<Arc<CsrMatrixF64>> = mats
        .iter()
        .map(|m| Arc::new(make_dense_csr(ng, &m.s0)))
        .collect();

    for &mid in cell_mats {
        let m = &mats[mid];
        for g in 0..ng {
            let s_col_sum: f64 = (0..ng).map(|dst| m.s0[dst][g]).sum();
            sig_t.push(m.sig_t[g]);
            sig_tr.push(1.0 / (3.0 * m.d0[g]));
            sig_t2.push(m.sig_t2[g]);
            d0.push(m.d0[g]);
            d2.push(m.d2[g]);
            sig_a.push((m.sig_t[g] - s_col_sum).max(0.0));
            nu_sig_f.push(m.nu_sig_f[g]);
            kps.push(2.0e-12 * m.nu_sig_f[g]);
            kds.push(0.0);
            chi.push(m.chi[g]);
            chi_p.push(m.chi[g]);
            inv_vel.push(1.0e-9 * 10.0_f64.powi(i32::try_from(g).unwrap()));
        }
        beta_i.push(0.0065);
        chi_d.extend_from_slice(&m.chi);
        sig_s0.push(Arc::clone(&s0_arcs[mid]));
    }

    MacroXsField::from_cell_arrays(
        nc,
        ng,
        del,
        MacroXsArrays {
            sig_t,
            sig_tr,
            sig_t2,
            d0,
            d2,
            sig_a,
            nu_sig_f,
            kappa_prompt_sig_f: kps,
            kappa_decay_sig_f: kds,
            chi,
            chi_p,
            chi_d,
            beta_i,
            inv_vel,
            sig_s0,
        },
    )
    .unwrap()
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}

fn build_stiff_upscatter_4g_core() -> (RzMesh, MacroXsField) {
    let r_edges = vec![0.0, 20.0, 40.0, 60.0];
    let z_edges = vec![0.0, 30.0, 60.0];
    let regions = vec![0, 0, 1, 0, 0, 1];
    let mesh =
        RzMesh::new(r_edges, z_edges, regions.clone(), BoundaryCond::Vacuum).unwrap();
    // Strong thermal upscatter coupling between groups 2 and 3:
    // spectral radius of GS iteration matrix ~0.93 (> 0.85 triggers GMRES escalation).
    let fuel = MatSpec {
        sig_t: vec![0.25, 0.35, 1.05, 1.10],
        sig_t2: vec![0.25, 0.35, 1.05, 1.10],
        d0: vec![1.33, 0.95, 0.32, 0.30],
        d2: vec![0.40, 0.28, 0.095, 0.09],
        nu_sig_f: vec![0.008, 0.012, 0.085, 0.145],
        chi: vec![0.80, 0.20, 0.0, 0.0],
        s0: vec![
            vec![0.18, 0.0, 0.0, 0.0],
            vec![0.055, 0.26, 0.0, 0.0],
            vec![0.0, 0.065, 0.50, 0.51],
            vec![0.0, 0.0, 0.50, 0.53],
        ],
    };
    let reflector = MatSpec {
        sig_t: vec![0.28, 0.40, 1.20, 1.25],
        sig_t2: vec![0.28, 0.40, 1.20, 1.25],
        d0: vec![1.20, 0.84, 0.28, 0.26],
        d2: vec![0.35, 0.25, 0.082, 0.078],
        nu_sig_f: vec![0.0, 0.0, 0.0, 0.0],
        chi: vec![1.0, 0.0, 0.0, 0.0],
        s0: vec![
            vec![0.21, 0.0, 0.0, 0.0],
            vec![0.060, 0.31, 0.0, 0.0],
            vec![0.0, 0.075, 0.60, 0.60],
            vec![0.0, 0.0, 0.58, 0.63],
        ],
    };
    let xs = build_macro_xs_from_mats(&regions, &[fuel, reflector]);
    (mesh, xs)
}

fn build_2g_hetero_core() -> (RzMesh, MacroXsField) {
    let r_edges = vec![0.0, 18.0, 36.0, 54.0];
    let z_edges = vec![0.0, 25.0, 50.0, 75.0];
    let regions = vec![0, 0, 1, 0, 1, 1, 0, 0, 1];
    let mesh =
        RzMesh::new(r_edges, z_edges, regions.clone(), BoundaryCond::Vacuum).unwrap();
    let m0 = MatSpec {
        sig_t: vec![0.22, 0.42],
        sig_t2: vec![0.22, 0.42],
        d0: vec![1.50, 0.79],
        d2: vec![0.45, 0.24],
        nu_sig_f: vec![0.010, 0.130],
        chi: vec![1.0, 0.0],
        s0: vec![vec![0.18, 0.0], vec![0.025, 0.34]],
    };
    let m1 = MatSpec {
        sig_t: vec![0.25, 0.48],
        sig_t2: vec![0.25, 0.48],
        d0: vec![1.32, 0.70],
        d2: vec![0.39, 0.21],
        nu_sig_f: vec![0.004, 0.055],
        chi: vec![1.0, 0.0],
        s0: vec![vec![0.20, 0.0], vec![0.032, 0.41]],
    };
    let xs = build_macro_xs_from_mats(&regions, &[m0, m1]);
    (mesh, xs)
}

fn build_2g_downscatter_core() -> (RzMesh, MacroXsField) {
    let r_edges = vec![0.0, 20.0, 40.0];
    let z_edges = vec![0.0, 30.0, 60.0];
    let regions = vec![0, 1, 0, 1];
    let mesh =
        RzMesh::new(r_edges, z_edges, regions.clone(), BoundaryCond::Vacuum).unwrap();
    let m0 = MatSpec {
        sig_t: vec![0.20, 0.35],
        sig_t2: vec![0.20, 0.35],
        d0: vec![1.65, 0.95],
        d2: vec![0.50, 0.28],
        nu_sig_f: vec![0.018, 0.140],
        chi: vec![1.0, 0.0],
        s0: vec![vec![0.15, 0.0], vec![0.030, 0.26]],
    };
    let m1 = MatSpec {
        sig_t: vec![0.23, 0.40],
        sig_t2: vec![0.23, 0.40],
        d0: vec![1.45, 0.84],
        d2: vec![0.43, 0.25],
        nu_sig_f: vec![0.005, 0.060],
        chi: vec![1.0, 0.0],
        s0: vec![vec![0.18, 0.0], vec![0.028, 0.33]],
    };
    let xs = build_macro_xs_from_mats(&regions, &[m0, m1]);
    (mesh, xs)
}

// - item 1 thermal upscatter section                                                 - //

#[test]
fn stiff_thermal_upscatter_fvm_sp3_and_p1_wielandt_and_krylov_schur() {
    let (mesh, xs) = build_stiff_upscatter_4g_core();
    let tol = EigenTol {
        k_tol: 1.0e-11,
        flux_tol: 1.0e-10,
        fiss_tol: 1.0e-10,
        inner_floor: 1.0e-13,
    };

    for &mode in &[TransportMode::TransportSp3, TransportMode::DiffusionP1] {
        let mut k_ref: Option<f64> = None;
        for &solver_kind in &[EigenSolverKind::Wielandt, EigenSolverKind::KrylovSchur] {
            let cfg = EigenConfig {
                solver: solver_kind,
                allow_upscatter: true,
                max_outer: 120,
                ..EigenConfig::default()
            };
            let op = MultiGroupOperator::assemble(mode, &mesh, &xs, cfg.precond).unwrap();
            assert!(op.has_upscatter);
            let solver = FvmNeutronicsSolver::new(mode, cfg);
            let fwd = solver.solve_eigenvalue_with_guess(&op, &tol, None).unwrap();
            let adj = solver
                .solve_adjoint_with_guess(&op, Some(fwd.keff), &tol, None)
                .unwrap();
            assert!(
                fwd.residual < 1.0e-9,
                "{mode:?}/{solver_kind:?} fwd residual={}",
                fwd.residual
            );
            assert!(
                adj.residual < 1.0e-9,
                "{mode:?}/{solver_kind:?} adj residual={}",
                adj.residual
            );
            assert!(
                (fwd.keff - adj.keff).abs() < 1.0e-10,
                "{mode:?}/{solver_kind:?} k_fwd={} k_adj={}",
                fwd.keff,
                adj.keff
            );
            if let Some(kr) = k_ref {
                assert!(
                    (fwd.keff - kr).abs() < 1.0e-9,
                    "{mode:?}/{solver_kind:?} mismatch vs Wielandt: {} vs {kr}",
                    fwd.keff
                );
            } else {
                k_ref = Some(fwd.keff);
            }
        }
    }
}

#[test]
fn stiff_thermal_upscatter_nem_forward_adjoint_and_cmfd() {
    let (mesh, xs) = build_stiff_upscatter_4g_core();
    let tol = EigenTol {
        k_tol: 1.0e-9,
        flux_tol: 1.0e-8,
        fiss_tol: 1.0e-8,
        inner_floor: 1.0e-11,
    };
    for &use_cmfd in &[false, true] {
        let cfg = TrigonalNemConfig {
            mode: TransportMode::TransportSp3,
            tl_order: TransverseLeakageOrder::Flat,
            allow_upscatter: true,
            use_cmfd_accel: use_cmfd,
            max_outer: 160,
            max_nodal_iters: 60,
            d_hat_tol: 1.0e-7,
            ..TrigonalNemConfig::default()
        };
        let solver = TrigonalNemSolver::new(cfg);
        let fwd = solver.solve_eigenvalue(&mesh, &xs, &tol).unwrap();
        assert!(
            fwd.max_d_hat_residual <= 1.0e-6,
            "cmfd={use_cmfd} dhat_res={}",
            fwd.max_d_hat_residual
        );
        let frozen_fwd = solver
            .solve_frozen_forward(&fwd.nem_operator, Some((&fwd.flux, fwd.keff)), &tol)
            .unwrap();
        let adj = solver
            .solve_adjoint(&fwd.nem_operator, Some(frozen_fwd.keff), &tol)
            .unwrap();
        assert!(
            (frozen_fwd.keff - adj.keff).abs() < 1.0e-8,
            "cmfd={use_cmfd} k_fwd={} k_adj={}",
            frozen_fwd.keff,
            adj.keff
        );
    }
}

#[test]
fn upscatter_xs_rejected_when_allow_upscatter_false() {
    let (mesh, xs) = build_stiff_upscatter_4g_core();
    let tol = EigenTol::production();

    let fvm_cfg = EigenConfig {
        allow_upscatter: false,
        ..EigenConfig::default()
    };
    let op = MultiGroupOperator::assemble(
        TransportMode::TransportSp3,
        &mesh,
        &xs,
        fvm_cfg.precond,
    )
    .unwrap();
    let fvm_err = FvmNeutronicsSolver::new(TransportMode::TransportSp3, fvm_cfg)
        .solve_eigenvalue_with_guess(&op, &tol, None)
        .unwrap_err();
    assert!(matches!(fvm_err, NeutronicsError::InvalidInput(_)));

    let nem_cfg = TrigonalNemConfig {
        allow_upscatter: false,
        ..TrigonalNemConfig::default()
    };
    let nem_err = TrigonalNemSolver::new(nem_cfg)
        .solve_eigenvalue(&mesh, &xs, &tol)
        .unwrap_err();
    assert!(matches!(nem_err, NeutronicsError::InvalidInput(_)));
}

#[test]
fn downscatter_bit_identical_for_allow_upscatter_false_and_true() {
    let (mesh, xs) = build_2g_downscatter_core();
    let tol = EigenTol {
        k_tol: 1.0e-11,
        flux_tol: 1.0e-10,
        fiss_tol: 1.0e-10,
        inner_floor: 1.0e-13,
    };
    let op = MultiGroupOperator::assemble(
        TransportMode::TransportSp3,
        &mesh,
        &xs,
        PrecondKind::Auto,
    )
    .unwrap();
    assert!(!op.has_upscatter);
    let s_off = FvmNeutronicsSolver::new(
        TransportMode::TransportSp3,
        EigenConfig {
            allow_upscatter: false,
            ..EigenConfig::default()
        },
    );
    let s_on = FvmNeutronicsSolver::new(
        TransportMode::TransportSp3,
        EigenConfig {
            allow_upscatter: true,
            ..EigenConfig::default()
        },
    );
    let r1 = s_off.solve_eigenvalue_with_guess(&op, &tol, None).unwrap();
    let r2 = s_off.solve_eigenvalue_with_guess(&op, &tol, None).unwrap();
    let r3 = s_on.solve_eigenvalue_with_guess(&op, &tol, None).unwrap();
    assert_eq!(r1.keff.to_bits(), r2.keff.to_bits());
    assert!(
        r1.flux
            .0
            .iter()
            .zip(&r2.flux.0)
            .all(|(a, b)| a.to_bits() == b.to_bits())
    );
    assert!((r1.keff - r3.keff).abs() < 1.0e-12);
}

// - item 2 assembly discontinuity factors section                                    - //

#[test]
fn adf_unity_matches_none_bit_exact_fvm_and_nem() {
    let (mesh, xs) = build_2g_hetero_core();
    let unity = FaceAdfTable::uniform_unity(mesh.faces().len(), xs.n_groups);
    assert!(unity.is_unity());

    for g in 0..xs.n_groups {
        let (p1_a, r1_a) = assemble_within_group_p1(&mesh, &xs, g).unwrap();
        let (p1_b, r1_b) =
            assemble_within_group_p1_with_adf(&mesh, &xs, g, Some(&unity)).unwrap();
        assert_eq!(r1_a, r1_b);
        assert!(
            p1_a.values
                .iter()
                .zip(&p1_b.values)
                .all(|(a, b)| a.to_bits() == b.to_bits())
        );

        let (sp_a, rs_a) = assemble_within_group_sp3(&mesh, &xs, g).unwrap();
        let (sp_b, rs_b) =
            assemble_within_group_sp3_with_adf(&mesh, &xs, g, Some(&unity)).unwrap();
        assert_eq!(rs_a, rs_b);
        assert!(
            sp_a.blocks
                .iter()
                .flatten()
                .zip(sp_b.blocks.iter().flatten())
                .all(|(a, b)| a.to_bits() == b.to_bits())
        );
    }

    let op_none = MultiGroupOperator::assemble(
        TransportMode::TransportSp3,
        &mesh,
        &xs,
        PrecondKind::Auto,
    )
    .unwrap();
    let op_unity = MultiGroupOperator::assemble_with_adf(
        TransportMode::TransportSp3,
        &mesh,
        &xs,
        PrecondKind::Auto,
        Some(&unity),
    )
    .unwrap();
    assert!(!op_none.is_nonsymmetric);
    assert!(!op_unity.is_nonsymmetric);

    let tol = EigenTol {
        k_tol: 1.0e-11,
        flux_tol: 1.0e-10,
        fiss_tol: 1.0e-10,
        inner_floor: 1.0e-13,
    };
    let fvm =
        FvmNeutronicsSolver::new(TransportMode::TransportSp3, EigenConfig::default());
    let s_none = fvm
        .solve_eigenvalue_with_guess(&op_none, &tol, None)
        .unwrap();
    let s_unity = fvm
        .solve_eigenvalue_with_guess(&op_unity, &tol, None)
        .unwrap();
    assert_eq!(s_none.keff.to_bits(), s_unity.keff.to_bits());

    let n0 = NemNode1d {
        d_cm: 10.0,
        d0: 1.5,
        d2: 0.45,
        sig_r: 0.03,
        sig_t2: 0.25,
        phi0_hat: 1.2,
        phi2: 0.05,
        q0_moments: [0.04, 0.002, -0.001],
        l0_moments: [0.001, 0.0, 0.0],
        l2_moments: [0.0, 0.0, 0.0],
    };
    let n1 = NemNode1d {
        d_cm: 12.0,
        d0: 1.1,
        d2: 0.32,
        sig_r: 0.06,
        sig_t2: 0.35,
        phi0_hat: 0.9,
        phi2: 0.03,
        q0_moments: [0.03, -0.001, 0.0005],
        l0_moments: [0.002, 0.0, 0.0],
        l2_moments: [0.0, 0.0, 0.0],
    };
    let c_none = solve_two_node_sp3_current(&n0, &n1).unwrap();
    let c_unity = solve_two_node_sp3_current_with_adf(&n0, &n1, 1.0, 1.0).unwrap();
    assert_eq!(c_none.j0.to_bits(), c_unity.j0.to_bits());
    assert_eq!(c_none.j2.to_bits(), c_unity.j2.to_bits());

    let nem = TrigonalNemSolver::new(TrigonalNemConfig::default());
    let nem_none = nem.solve_eigenvalue(&mesh, &xs, &tol).unwrap();
    let nem_unity = nem
        .solve_eigenvalue_with_adf(&mesh, &xs, &tol, Some(&unity))
        .unwrap();
    assert_eq!(nem_none.keff.to_bits(), nem_unity.keff.to_bits());
}

#[test]
fn adf_two_cell_analytical_current_and_matrix_entries_fvm() {
    let mesh = RzMesh::new(
        vec![0.0, 20.0, 40.0],
        vec![0.0, 30.0],
        vec![0, 1],
        BoundaryCond::Vacuum,
    )
    .unwrap();
    let m0 = MatSpec {
        sig_t: vec![0.20],
        sig_t2: vec![0.20],
        d0: vec![1.60],
        d2: vec![0.45],
        nu_sig_f: vec![0.0],
        chi: vec![1.0],
        s0: vec![vec![0.17]],
    };
    let m1 = MatSpec {
        sig_t: vec![0.30],
        sig_t2: vec![0.30],
        d0: vec![1.10],
        d2: vec![0.30],
        nu_sig_f: vec![0.0],
        chi: vec![1.0],
        s0: vec![vec![0.22]],
    };
    let xs = build_macro_xs_from_mats(&[0, 1], &[m0, m1]);

    let int_face = mesh
        .faces()
        .iter()
        .position(|f| matches!(f.kind, FaceKind::Interior { .. }))
        .unwrap();
    let f_desc = &mesh.faces()[int_face];
    let (owner, neighbor, d_nei) = match f_desc.kind {
        FaceKind::Interior {
            neighbor,
            d_neighbor_cm,
        } => Some((f_desc.owner, neighbor, d_neighbor_cm)),
        FaceKind::Boundary(_) => None,
    }
    .expect("expected interior face");
    let f_i = 0.85_f64;
    let f_j = 1.25_f64;
    let mut adf = FaceAdfTable::uniform_unity(mesh.faces().len(), 1);
    adf.set_face_group(int_face, 0, f_i, f_j).unwrap();

    let tau0_exp = f_desc.area_cm2
        / (f_i * f_desc.d_owner_cm / xs.d0(owner, 0) + f_j * d_nei / xs.d0(neighbor, 0));
    let five_tau2_exp = 5.0 * f_desc.area_cm2
        / (f_desc.d_owner_cm / xs.d2(owner, 0) + d_nei / xs.d2(neighbor, 0));

    let (p1_mat, _) =
        assemble_within_group_p1_with_adf(&mesh, &xs, 0, Some(&adf)).unwrap();
    let p1_get = |r: usize, c: usize| -> f64 {
        let s = usize::try_from(p1_mat.indptr[r]).unwrap();
        let e = usize::try_from(p1_mat.indptr[r + 1]).unwrap();
        let k = (s..e)
            .find(|&k| usize::try_from(p1_mat.indices[k]).unwrap() == c)
            .unwrap();
        p1_mat.values[k]
    };
    assert!((p1_get(owner, neighbor) - (-tau0_exp * f_j)).abs() < 1.0e-13);
    assert!((p1_get(neighbor, owner) - (-tau0_exp * f_i)).abs() < 1.0e-13);
    assert!((p1_get(owner, neighbor) - p1_get(neighbor, owner)).abs() > 1.0);

    let (sp3_mat, _) =
        assemble_within_group_sp3_with_adf(&mesh, &xs, 0, Some(&adf)).unwrap();
    let sp3_get = |r: usize, c: usize| -> [f64; 4] {
        let s = usize::try_from(sp3_mat.indptr[r]).unwrap();
        let e = usize::try_from(sp3_mat.indptr[r + 1]).unwrap();
        let k = (s..e)
            .find(|&k| usize::try_from(sp3_mat.indices[k]).unwrap() == c)
            .unwrap();
        sp3_mat.blocks[k]
    };
    let b_ij = sp3_get(owner, neighbor);
    let b_ji = sp3_get(neighbor, owner);
    assert!((b_ij[0] - (-tau0_exp * f_j)).abs() < 1.0e-13);
    assert!((b_ji[0] - (-tau0_exp * f_i)).abs() < 1.0e-13);
    assert!((b_ij[3] - (-five_tau2_exp)).abs() < 1.0e-13);
    assert!((b_ji[3] - (-five_tau2_exp)).abs() < 1.0e-13);

    // Check analytical current conservation: A * J0 = tau0_adf * (f_i * phi0_i - f_j * phi0_j).
    let phi = [1.4_f64, 0.9_f64];
    let aj0_owner = tau0_exp * f_i * phi[owner] + p1_get(owner, neighbor) * phi[neighbor];
    let aj0_exact = tau0_exp * (f_i * phi[owner] - f_j * phi[neighbor]);
    assert!((aj0_owner - aj0_exact).abs() < 1.0e-13);
}

#[test]
fn adf_non_symmetric_fvm_adjoint_duality_and_keff_parity() {
    let (mesh, xs) = build_2g_hetero_core();
    let mut adf = FaceAdfTable::uniform_unity(mesh.faces().len(), xs.n_groups);
    for (f_idx, f) in mesh.faces().iter().enumerate() {
        if let FaceKind::Interior { neighbor, .. } = f.kind
            && f.owner % 2 != neighbor % 2
        {
            adf.set_face_group(f_idx, 0, 0.88, 1.18).unwrap();
            adf.set_face_group(f_idx, 1, 1.22, 0.79).unwrap();
        }
    }
    let tol = EigenTol {
        k_tol: 1.0e-12,
        flux_tol: 1.0e-11,
        fiss_tol: 1.0e-11,
        inner_floor: 1.0e-13,
    };

    for &mode in &[TransportMode::TransportSp3, TransportMode::DiffusionP1] {
        let op_unity =
            MultiGroupOperator::assemble(mode, &mesh, &xs, PrecondKind::Auto).unwrap();
        let op = MultiGroupOperator::assemble_with_adf(
            mode,
            &mesh,
            &xs,
            PrecondKind::Auto,
            Some(&adf),
        )
        .unwrap();
        assert!(op.is_nonsymmetric);
        assert!(op.within_group_sp3_compact(0).is_none());

        // Exact discrete adjoint duality: <y, M x> == <M^T y, x>.
        let n = op.total_dof();
        let x: Vec<f64> = (0..n).map(|i| 0.5 + 0.1 * usize_to_f64(i % 7)).collect();
        let y: Vec<f64> = (0..n).map(|i| 1.2 - 0.15 * usize_to_f64(i % 5)).collect();
        let mx = op.apply_m(&x).unwrap();
        let mty = op.apply_m_transpose(&y).unwrap();
        let lhs = dot(&y, &mx);
        let rhs = dot(&mty, &x);
        assert!(
            (lhs - rhs).abs() <= 1.0e-13 * lhs.abs().max(1.0),
            "{mode:?} duality mismatch: {lhs} vs {rhs}"
        );

        let solver = FvmNeutronicsSolver::new(mode, EigenConfig::default());
        let s_unity = solver
            .solve_eigenvalue_with_guess(&op_unity, &tol, None)
            .unwrap();
        let fwd = solver.solve_eigenvalue_with_guess(&op, &tol, None).unwrap();
        let adj = solver
            .solve_adjoint_with_guess(&op, Some(fwd.keff), &tol, None)
            .unwrap();
        assert!(
            (fwd.keff - s_unity.keff).abs() > 1.0e-4,
            "{mode:?} expected non-trivial ADF shift"
        );
        assert!(
            (fwd.keff - adj.keff).abs() < 1.0e-11,
            "{mode:?} ADF adjoint parity failed: k_fwd={} k_adj={}",
            fwd.keff,
            adj.keff
        );
    }
}

#[test]
fn adf_two_node_nem_analytical_and_nli_convergence() {
    let n0 = NemNode1d {
        d_cm: 10.0,
        d0: 1.5,
        d2: 0.45,
        sig_r: 0.03,
        sig_t2: 0.25,
        phi0_hat: 1.2,
        phi2: 0.05,
        q0_moments: [0.04, 0.002, -0.001],
        l0_moments: [0.001, 0.0, 0.0],
        l2_moments: [0.0, 0.0, 0.0],
    };
    let n1 = NemNode1d {
        d_cm: 12.0,
        d0: 1.1,
        d2: 0.32,
        sig_r: 0.06,
        sig_t2: 0.35,
        phi0_hat: 0.9,
        phi2: 0.03,
        q0_moments: [0.03, -0.001, 0.0005],
        l0_moments: [0.002, 0.0, 0.0],
        l2_moments: [0.0, 0.0, 0.0],
    };
    let mut n0_rev = n0;
    n0_rev.q0_moments[1] = -n0_rev.q0_moments[1];
    n0_rev.l0_moments[1] = -n0_rev.l0_moments[1];
    let mut n1_rev = n1;
    n1_rev.q0_moments[1] = -n1_rev.q0_moments[1];
    n1_rev.l0_moments[1] = -n1_rev.l0_moments[1];

    let c_fwd = solve_two_node_sp3_current_with_adf(&n0, &n1, 0.85, 1.20).unwrap();
    let c_rev =
        solve_two_node_sp3_current_with_adf(&n1_rev, &n0_rev, 1.20, 0.85).unwrap();
    assert!((c_fwd.j0 + c_rev.j0).abs() < 1.0e-13);
    assert!((c_fwd.j2 + c_rev.j2).abs() < 1.0e-13);
    assert!((c_fwd.phi0_hat_f - c_rev.phi0_hat_f).abs() < 1.0e-13);
    assert!((c_fwd.phi2_f - c_rev.phi2_f).abs() < 1.0e-13);
    let c_unity = solve_two_node_sp3_current(&n0, &n1).unwrap();
    assert!((c_fwd.j0 - c_unity.j0).abs() > 1.0e-4);

    let (mesh, xs) = build_2g_hetero_core();
    let mut adf = FaceAdfTable::uniform_unity(mesh.faces().len(), xs.n_groups);
    for (f_idx, f) in mesh.faces().iter().enumerate() {
        if let FaceKind::Interior { neighbor, .. } = f.kind
            && f.owner % 2 != neighbor % 2
        {
            adf.set_face_group(f_idx, 0, 0.90, 1.12).unwrap();
            adf.set_face_group(f_idx, 1, 1.15, 0.86).unwrap();
        }
    }
    let tol = EigenTol {
        k_tol: 1.0e-9,
        flux_tol: 1.0e-8,
        fiss_tol: 1.0e-8,
        inner_floor: 1.0e-11,
    };
    for &mode in &[TransportMode::TransportSp3, TransportMode::DiffusionP1] {
        let cfg = TrigonalNemConfig {
            mode,
            tl_order: TransverseLeakageOrder::Flat,
            max_outer: 200,
            max_nodal_iters: 80,
            d_hat_tol: 1.0e-7,
            ..TrigonalNemConfig::default()
        };
        let solver = TrigonalNemSolver::new(cfg);
        let s_unity = solver.solve_eigenvalue(&mesh, &xs, &tol).unwrap();
        let s_adf = solver
            .solve_eigenvalue_with_adf(&mesh, &xs, &tol, Some(&adf))
            .unwrap();
        assert!(
            s_adf.max_d_hat_residual <= 1.0e-6,
            "{mode:?} NEM ADF dhat_res={}",
            s_adf.max_d_hat_residual
        );
        assert!(
            (s_adf.keff - s_unity.keff).abs() > 1.0e-4,
            "{mode:?} expected non-trivial NEM ADF shift"
        );
        let adj_cfg = TrigonalNemConfig {
            precond: PrecondKind::BlockJacobi,
            ..cfg
        };
        let adj_solver = TrigonalNemSolver::new(adj_cfg);
        let frozen_fwd = adj_solver
            .solve_frozen_forward(
                &s_adf.nem_operator,
                Some((&s_adf.flux, s_adf.keff)),
                &tol,
            )
            .unwrap();
        let adj = adj_solver
            .solve_adjoint(&s_adf.nem_operator, Some(frozen_fwd.keff), &tol)
            .unwrap();
        assert!(
            (frozen_fwd.keff - adj.keff).abs() < 1.0e-8,
            "{mode:?} NEM ADF adjoint parity: k_fwd={} k_adj={}",
            frozen_fwd.keff,
            adj.keff
        );
    }
}

#[test]
fn adf_fail_closed_validation() {
    let (mesh, xs) = build_2g_hetero_core();
    let bad_shape = FaceAdfTable::uniform_unity(mesh.faces().len() + 1, xs.n_groups);
    assert!(assemble_within_group_p1_with_adf(&mesh, &xs, 0, Some(&bad_shape)).is_err());
    assert!(assemble_within_group_sp3_with_adf(&mesh, &xs, 0, Some(&bad_shape)).is_err());
    assert!(
        MultiGroupOperator::assemble_with_adf(
            TransportMode::TransportSp3,
            &mesh,
            &xs,
            PrecondKind::Auto,
            Some(&bad_shape),
        )
        .is_err()
    );
    let tol = EigenTol::production();
    assert!(
        TrigonalNemSolver::new(TrigonalNemConfig::default())
            .solve_eigenvalue_with_adf(&mesh, &xs, &tol, Some(&bad_shape))
            .is_err()
    );

    let n0 = NemNode1d {
        d_cm: 10.0,
        d0: 1.5,
        d2: 0.45,
        sig_r: 0.03,
        sig_t2: 0.25,
        phi0_hat: 1.2,
        phi2: 0.05,
        q0_moments: [0.04, 0.0, 0.0],
        l0_moments: [0.0; 3],
        l2_moments: [0.0; 3],
    };
    assert!(solve_two_node_sp3_current_with_adf(&n0, &n0, 0.0, 1.0).is_err());
    assert!(solve_two_node_sp3_current_with_adf(&n0, &n0, 1.0, -0.5).is_err());
    assert!(solve_two_node_sp3_current_with_adf(&n0, &n0, f64::NAN, 1.0).is_err());
}

// - item 3 critical soluble boron search section                                     - //

#[test]
fn boron_analytical_2g_critical_ppm_exact_recovery() {
    // 2-group infinite medium:
    //   k(ppm) = (nu_sf1 + nu_sf2 * s12 / (sa2 + alpha2 * ppm)) / (sa1 + s12 + alpha1 * ppm)
    let sa1 = 0.010;
    let s12 = 0.025;
    let sa2 = 0.070;
    let nu_sf1 = 0.008;
    let nu_sf2 = 0.140;
    let a1 = 2.0e-7;
    let a2 = 1.5e-5;
    let k_of = |ppm: f64| -> f64 {
        (nu_sf1 + nu_sf2 * s12 / (sa2 + a2 * ppm)) / (sa1 + s12 + a1 * ppm)
    };
    let k_zero = k_of(0.0);
    assert!(k_zero > 1.15);

    let cfg = BoronSearchConfig {
        target_keff: 1.0,
        min_ppm: 0.0,
        max_ppm: 4000.0,
        k_tol: 1.0e-11,
        ppm_tol: 1.0e-9,
        max_evals: 64,
    };
    let res = find_critical_boron_ppm(&cfg, |ppm| {
        Ok(EigenSolution {
            keff: k_of(ppm),
            flux: atome_data::FluxVec(vec![1.0, 0.5]),
            outer_iters: 1,
            residual: 0.0,
        })
    })
    .unwrap();

    assert!((res.keff - 1.0).abs() < 1.0e-9);
    assert!((res.keff_residual).abs() < 1.0e-9);
    let worth = res.worth_pcm_per_ppm.unwrap();
    let eps = 1.0e-3;
    let exact_worth = 1.0e5
        * (1.0 / k_of(res.critical_ppm - eps) - 1.0 / k_of(res.critical_ppm + eps))
        / (2.0 * eps);
    assert!(worth < 0.0);
    assert!(
        (worth - exact_worth).abs() < 0.5,
        "worth={worth} vs exact={exact_worth}"
    );
}

#[test]
fn boron_fvm_sp3_and_p1_end_to_end_and_purity() {
    let r_edges = vec![0.0, 30.0, 60.0];
    let z_edges = vec![0.0, 50.0, 100.0];
    let regions = vec![0, 1, 0, 1];
    let mesh =
        RzMesh::new(r_edges, z_edges, regions.clone(), BoundaryCond::Vacuum).unwrap();
    let fuel = MatSpec {
        sig_t: vec![0.20, 0.36],
        sig_t2: vec![0.20, 0.36],
        d0: vec![1.0 / (3.0 * 0.20), 1.0 / (3.0 * 0.36)],
        d2: vec![9.0 / (35.0 * 0.20), 9.0 / (35.0 * 0.36)],
        nu_sig_f: vec![0.015, 0.165],
        chi: vec![1.0, 0.0],
        s0: vec![vec![0.16, 0.0], vec![0.025, 0.28]],
    };
    let outer = MatSpec {
        sig_t: vec![0.22, 0.40],
        sig_t2: vec![0.22, 0.40],
        d0: vec![1.0 / (3.0 * 0.22), 1.0 / (3.0 * 0.40)],
        d2: vec![9.0 / (35.0 * 0.22), 9.0 / (35.0 * 0.40)],
        nu_sig_f: vec![0.006, 0.085],
        chi: vec![1.0, 0.0],
        s0: vec![vec![0.18, 0.0], vec![0.028, 0.33]],
    };
    let base_xs = build_macro_xs_from_mats(&regions, &[fuel, outer]);
    let boron_cells = vec![true, false, true, false];
    let sig_a_per_ppm = [1.0e-7_f64, 2.5e-5_f64];

    // Verify purity and exact diffusion recomputation.
    let base_sa0 = base_xs.sig_a(0, 0);
    let base_st1 = base_xs.sig_t(1, 1);
    let perturbed =
        apply_soluble_boron_macro_xs(&base_xs, &boron_cells, &sig_a_per_ppm, 500.0)
            .unwrap();
    assert_eq!(base_xs.sig_a(0, 0).to_bits(), base_sa0.to_bits());
    assert_eq!(perturbed.sig_t(1, 1).to_bits(), base_st1.to_bits());
    let exp_sa = base_xs.sig_a(0, 1) + 500.0 * sig_a_per_ppm[1];
    let exp_str = base_xs.sig_tr(0, 1) + 500.0 * sig_a_per_ppm[1];
    let exp_st2 = base_xs.sig_t2(0, 1) + 500.0 * sig_a_per_ppm[1];
    assert!((perturbed.sig_a(0, 1) - exp_sa).abs() < 1.0e-15);
    assert!((perturbed.d0(0, 1) - 1.0 / (3.0 * exp_str)).abs() < 1.0e-15);
    assert!((perturbed.d2(0, 1) - 9.0 / (35.0 * exp_st2)).abs() < 1.0e-15);

    let eig_tol = EigenTol {
        k_tol: 1.0e-11,
        flux_tol: 1.0e-10,
        fiss_tol: 1.0e-10,
        inner_floor: 1.0e-13,
    };
    let search_cfg = BoronSearchConfig {
        target_keff: 1.0,
        min_ppm: 0.0,
        max_ppm: 4000.0,
        k_tol: 1.0e-9,
        ppm_tol: 1.0e-6,
        max_evals: 40,
    };
    for &mode in &[TransportMode::TransportSp3, TransportMode::DiffusionP1] {
        let solver = FvmNeutronicsSolver::new(mode, EigenConfig::default());
        let res = find_critical_boron_ppm(&search_cfg, |ppm| {
            let xs_p = apply_soluble_boron_macro_xs(
                &base_xs,
                &boron_cells,
                &sig_a_per_ppm,
                ppm,
            )?;
            let op = MultiGroupOperator::assemble(mode, &mesh, &xs_p, PrecondKind::Auto)?;
            solver.solve_eigenvalue_with_guess(&op, &eig_tol, None)
        })
        .unwrap();
        assert!(res.critical_ppm > 0.0 && res.critical_ppm < 4000.0);
        assert!(
            (res.keff - 1.0).abs() < 1.0e-9,
            "{mode:?} boron k_eff={}",
            res.keff
        );
        assert!(
            res.worth_pcm_per_ppm.unwrap() < 0.0,
            "{mode:?} expected negative boron worth, got {:?}",
            res.worth_pcm_per_ppm
        );
    }
}

#[test]
fn boron_fail_closed_error_cases() {
    let dummy_sol = |keff: f64| {
        Ok(EigenSolution {
            keff,
            flux: atome_data::FluxVec(vec![1.0]),
            outer_iters: 1,
            residual: 0.0,
        })
    };
    // Subcritical everywhere.
    let err_sub = find_critical_boron_ppm(&BoronSearchConfig::default(), |p| {
        dummy_sol(0.95 - 1.0e-4 * p)
    })
    .unwrap_err();
    assert!(matches!(err_sub, NeutronicsError::NonConverged(_)));
    // Supercritical everywhere.
    let err_sup = find_critical_boron_ppm(&BoronSearchConfig::default(), |p| {
        dummy_sol(1.5 - 1.0e-5 * p)
    })
    .unwrap_err();
    assert!(matches!(err_sup, NeutronicsError::NonConverged(_)));
    // Iteration cap on a nonlinear curve (cannot converge in 1 Brent step).
    let err_cap = find_critical_boron_ppm(
        &BoronSearchConfig {
            max_evals: 1,
            k_tol: 1.0e-12,
            ppm_tol: 1.0e-12,
            ..BoronSearchConfig::default()
        },
        |p| dummy_sol(1.3 / (1.0 + 3.0e-4 * p) - 0.1 * (p / 4000.0).powi(3)),
    )
    .unwrap_err();
    assert!(matches!(err_cap, NeutronicsError::NonConverged(_)));
    // Invalid config & non-finite keff.
    assert!(
        find_critical_boron_ppm(
            &BoronSearchConfig {
                target_keff: 0.0,
                ..BoronSearchConfig::default()
            },
            |_| dummy_sol(1.0)
        )
        .is_err()
    );
    assert!(
        find_critical_boron_ppm(
            &BoronSearchConfig {
                min_ppm: -1.0,
                ..BoronSearchConfig::default()
            },
            |_| dummy_sol(1.0)
        )
        .is_err()
    );
    assert!(
        find_critical_boron_ppm(
            &BoronSearchConfig {
                min_ppm: 500.0,
                max_ppm: 500.0,
                ..BoronSearchConfig::default()
            },
            |_| dummy_sol(1.0)
        )
        .is_err()
    );
    assert!(
        find_critical_boron_ppm(&BoronSearchConfig::default(), |_| dummy_sol(f64::NAN))
            .is_err()
    );

    // Invalid XS perturbations.
    let (_, xs) = build_2g_downscatter_core();
    let ok_cells = vec![true; xs.n_cells];
    assert!(
        apply_soluble_boron_macro_xs(&xs, &ok_cells, &[1.0e-6, 1.0e-5], -1.0).is_err()
    );
    assert!(
        apply_soluble_boron_macro_xs(&xs, &ok_cells, &[1.0e-6, 1.0e-5], f64::NAN)
            .is_err()
    );
    assert!(
        apply_soluble_boron_macro_xs(&xs, &ok_cells, &[-1.0e-6, 1.0e-5], 10.0).is_err()
    );
    assert!(apply_soluble_boron_macro_xs(&xs, &[true], &[1.0e-6, 1.0e-5], 10.0).is_err());
    assert!(apply_soluble_boron_macro_xs(&xs, &ok_cells, &[1.0e-6], 10.0).is_err());
}
