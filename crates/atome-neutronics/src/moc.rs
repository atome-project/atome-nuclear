// SPDX-License-Identifier: MIT

//! 2D Method of Characteristics (MOC) cyclic modular ray tracing, Tabuchi-Yamamoto
//! polar quadrature, multi-group eigenvalue sweep, and coupled `2D/1D` axial transport.
//!
//! ## Architecture & Memory Layout
//!
//! - **Ray-tracing geometry** ([`build_cyclic_ray_trace`], [`MocRayTrace`]): builds cyclic
//!   modular rays with verified spacing adjustment, FSR analytic-to-tracked volume
//!   renormalization, and flat CSR segment tables (`ray_offsets`, `seg_fsr_ids`,
//!   `seg_lengths`) shared with `moc_2d_kernels.cu`.
//! - **2D multi-group sweep** ([`Moc2dSolver`]): executes zero-table multi-group 2D MOC
//!   sweeps with safeguarded Anderson(`m`) outer acceleration, an L1-resident `1 - exp(-tau)`
//!   lookup table (`MocExpLut`, `19.2 KiB` fixed), deterministic `rayon` ray-chunk
//!   parallelism, and a persistent reusable workspace (`MocWorkspace`).
//! - **2D/1D axial coupling** ([`Moc2d1dSolver`]): couples per-slice 2D MOC radial
//!   homogenizations with a 1D axial multi-group diffusion eigensolve via under-relaxed
//!   transverse leakage stabilization while persisting per-slice workspaces (warm scalar and
//!   cyclic ray boundary angular fluxes) across coupling iterations.
//!
//! # Examples
//!
//! ```
//! use atome_neutronics::moc::{
//!     MocLatticeSpec, MocPinCellSpec, PolarQuadrature, build_cyclic_ray_trace,
//! };
//!
//! let ty = PolarQuadrature::tabuchi_yamamoto_3();
//! assert!((ty.weight_sum() - 1.0).abs() < 1.0e-12);
//!
//! let pin = MocPinCellSpec::concentric(1.26, vec![0.40], vec![0, 1]);
//! let spec = MocLatticeSpec {
//!     nx: 1,
//!     ny: 1,
//!     pitch: 1.26,
//!     pins: vec![pin],
//!     n_azim_half: 4,
//!     ray_spacing_req: 0.10,
//!     reflective: true,
//! };
//! let trace = build_cyclic_ray_trace(&spec)?;
//! assert_eq!(trace.n_fsr, 2);
//! assert!((trace.total_track_volume - trace.total_geom_volume).abs() < 1.0e-10);
//! # Ok::<(), atome_neutronics::NeutronicsError>(())
//! ```

mod coupling_2d1d;
mod geometry;
mod solver;

pub use coupling_2d1d::{Moc2d1dConfig, Moc2d1dSolution, Moc2d1dSolver};
pub use geometry::{
    MocFsrRegion, MocHexLatticeSpec, MocLatticeSpec, MocPinCellSpec, MocRay,
    MocRaySegment, MocRayTrace, MocSideBc, PolarQuadrature, TY3_SIN_THETA, TY3_WEIGHTS,
    build_cyclic_ray_trace, build_cyclic_ray_trace_with_bc,
    build_cyclic_ray_trace_with_options,
};
pub use solver::{Moc2dSolver, MocEigenSolution, MocHomogenizedXs, MocSolverConfig};

// ------------------------------------------------------------------------------------ //
// - tests section                                                                    - //
// ------------------------------------------------------------------------------------ //

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    reason = "MOC unit tests assert exact volume conservation, symmetry, and convergence"
)]
mod tests {
    use std::sync::Arc;

    use atome_data::{CsrMatrixF64, MacroXsField, MacroXsState};

    use super::*;

    fn two_group_fuel_state() -> MacroXsState {
        let mut st = MacroXsState::zeros(2, 1);
        st.sig_t = vec![0.22, 0.85];
        st.sig_tr = vec![0.22, 0.85];
        st.sig_t2 = vec![0.22, 0.85];
        st.d0 = vec![1.0 / 0.66, 1.0 / 2.55];
        st.d2 = vec![1.0 / 1.54, 1.0 / 5.95];
        st.sig_a = vec![0.012, 0.095];
        st.nu_sig_f = vec![0.008, 0.145];
        st.chi = vec![1.0, 0.0];
        st.chi_p = vec![1.0, 0.0];
        st.chi_d = vec![1.0, 0.0];
        st.beta_i = vec![0.0065];
        st.inv_vel = vec![1.0e-9, 1.0e-7];
        st.sig_s0 = Arc::new(CsrMatrixF64 {
            n_rows: 2,
            n_cols: 2,
            indptr: vec![0, 1, 3],
            indices: vec![0, 0, 1],
            values: vec![0.188, 0.020, 0.755],
        });
        st
    }

    fn two_group_mod_state() -> MacroXsState {
        let mut st = MacroXsState::zeros(2, 1);
        st.sig_t = vec![0.20, 1.15];
        st.sig_tr = vec![0.20, 1.15];
        st.sig_t2 = vec![0.20, 1.15];
        st.d0 = vec![1.0 / 0.60, 1.0 / 3.45];
        st.d2 = vec![1.0 / 1.40, 1.0 / 8.05];
        st.sig_a = vec![0.001, 0.020];
        st.nu_sig_f = vec![0.0, 0.0];
        st.chi = vec![0.0, 0.0];
        st.chi_p = vec![0.0, 0.0];
        st.chi_d = vec![0.0, 0.0];
        st.beta_i = vec![0.0065];
        st.inv_vel = vec![1.0e-9, 1.0e-7];
        st.sig_s0 = Arc::new(CsrMatrixF64 {
            n_rows: 2,
            n_cols: 2,
            indptr: vec![0, 1, 3],
            indices: vec![0, 0, 1],
            values: vec![0.159, 0.040, 1.130],
        });
        st
    }

    #[test]
    fn cyclic_ray_volume_conservation_and_ty3_weights() {
        let ty = PolarQuadrature::tabuchi_yamamoto_3();
        assert!((ty.weight_sum() - 1.0).abs() < 1.0e-12);

        let pin = MocPinCellSpec::concentric(1.26, vec![0.40, 0.46], vec![0, 0, 1]);
        let spec = MocLatticeSpec {
            nx: 2,
            ny: 2,
            pitch: 1.26,
            pins: vec![pin; 4],
            n_azim_half: 8,
            ray_spacing_req: 0.04,
            reflective: true,
        };
        let trace = build_cyclic_ray_trace(&spec).expect("build cyclic ray trace");
        assert_eq!(trace.n_fsr, 12);
        assert_eq!(trace.n_azim, 16);
        let rel_total = (trace.total_track_volume - trace.total_geom_volume).abs()
            / trace.total_geom_volume;
        assert!(
            rel_total < 1.0e-12,
            "total raw track volume mismatch: {rel_total:.3e}"
        );
        for reg in &trace.regions {
            assert!(
                (reg.volume_scale - 1.0).abs() < 0.03,
                "FSR {} scale {} far from 1.0",
                reg.fsr_id,
                reg.volume_scale
            );
        }
    }

    #[test]
    fn moc_2x2_lattice_symmetry_reflective_and_periodic() {
        let pin = MocPinCellSpec::concentric(1.26, vec![0.40, 0.46], vec![0, 0, 1]);
        let xs = MacroXsField::from_states(
            vec![0, 1],
            2,
            1,
            &[two_group_fuel_state(), two_group_mod_state()],
        )
        .expect("build xs");

        let spec_refl = MocLatticeSpec {
            nx: 2,
            ny: 2,
            pitch: 1.26,
            pins: vec![pin.clone(); 4],
            n_azim_half: 4,
            ray_spacing_req: 0.08,
            reflective: true,
        };
        let spec_per = MocLatticeSpec {
            reflective: false,
            ..spec_refl.clone()
        };

        let tr_refl = build_cyclic_ray_trace(&spec_refl).expect("refl trace");
        let tr_per = build_cyclic_ray_trace(&spec_per).expect("per trace");
        let sol_refl = Moc2dSolver::new(&tr_refl, MocSolverConfig::default())
            .solve_eigenvalue(&xs, None)
            .expect("refl solve");
        let sol_per = Moc2dSolver::new(&tr_per, MocSolverConfig::default())
            .solve_eigenvalue(&xs, None)
            .expect("per solve");

        assert!(sol_refl.keff.is_finite() && sol_refl.keff > 0.5);
        assert!(sol_per.keff.is_finite() && sol_per.keff > 0.5);
        // On a uniform 2x2 infinite lattice, reflective and periodic BCs agree tightly.
        assert!(
            (sol_refl.keff - sol_per.keff).abs() < 1.0e-3,
            "reflective vs periodic k_eff mismatch: {} vs {}",
            sol_refl.keff,
            sol_per.keff
        );
        // All 4 identical pins must share symmetric normalized power == 1.0.
        for &p in &sol_refl.pin_powers {
            assert!((p - 1.0).abs() < 1.0e-3, "pin power asymmetry: {p}");
        }
    }

    #[test]
    fn moc_2d1d_axial_core_reflector_traverse_balance() {
        let fuel_pin = MocPinCellSpec::concentric(1.26, vec![0.40, 0.46], vec![0, 0, 1]);
        let mod_pin = MocPinCellSpec::homogeneous(1.26, 0);
        let fuel_spec = MocLatticeSpec {
            nx: 1,
            ny: 1,
            pitch: 1.26,
            pins: vec![fuel_pin],
            n_azim_half: 4,
            ray_spacing_req: 0.10,
            reflective: true,
        };
        let refl_spec = MocLatticeSpec {
            pins: vec![mod_pin],
            ..fuel_spec.clone()
        };
        let tr_fuel = build_cyclic_ray_trace(&fuel_spec).expect("fuel trace");
        let tr_refl = build_cyclic_ray_trace(&refl_spec).expect("refl trace");
        let xs_fuel = MacroXsField::from_states(
            vec![0, 1],
            2,
            1,
            &[two_group_fuel_state(), two_group_mod_state()],
        )
        .expect("fuel xs");
        let xs_refl = MacroXsField::from_single_state(1, 2, 1, two_group_mod_state())
            .expect("refl xs");

        // Symmetric 4-slice core flanked by top and bottom water reflectors.
        let cfg = Moc2d1dConfig {
            dz: vec![15.0, 25.0, 25.0, 25.0, 25.0, 15.0],
            reflective_bottom: false,
            reflective_top: false,
            moc: MocSolverConfig::default(),
            max_coupling_iters: 12,
            leakage_damping: 0.5,
            tol_coupling: 1.0e-5,
        };
        let traces = [&tr_refl, &tr_fuel, &tr_fuel, &tr_fuel, &tr_fuel, &tr_refl];
        let xs_slices = [&xs_refl, &xs_fuel, &xs_fuel, &xs_fuel, &xs_fuel, &xs_refl];
        let sol = Moc2d1dSolver::new(cfg)
            .solve_axial(&traces, &xs_slices)
            .expect("2D/1D axial solve");

        assert!(sol.keff.is_finite() && sol.keff > 0.1);
        assert!(
            sol.balance_residual < 1.0e-6,
            "2D/1D global balance residual too large: {:.3e}",
            sol.balance_residual
        );
        // Axial top/bottom symmetry across the reflector-core-reflector traverse.
        for g in 0..2 {
            let bot = sol.axial_flux[g];
            let top = sol.axial_flux[5 * 2 + g];
            assert!(
                (bot - top).abs() / bot.max(top).max(1.0e-15) < 1.0e-6,
                "axial asymmetry in reflector group {g}: {bot} vs {top}"
            );
        }
    }

    fn two_zone_high_dr_xs() -> MacroXsField {
        let mut fuel_a = two_group_fuel_state();
        fuel_a.sig_t = vec![0.40, 1.40];
        fuel_a.sig_tr = vec![0.40, 1.40];
        fuel_a.sig_t2 = vec![0.40, 1.40];
        fuel_a.d0 = vec![1.0 / 1.20, 1.0 / 4.20];
        fuel_a.d2 = vec![1.0 / 2.80, 1.0 / 9.80];
        fuel_a.sig_a = vec![0.010, 0.080];
        fuel_a.nu_sig_f = vec![0.008, 0.110];
        fuel_a.sig_s0 = Arc::new(CsrMatrixF64 {
            n_rows: 2,
            n_cols: 2,
            indptr: vec![0, 1, 3],
            indices: vec![0, 0, 1],
            values: vec![0.370, 0.020, 1.320],
        });
        let mut fuel_b = fuel_a.clone();
        fuel_b.sig_a = vec![0.012, 0.092];
        fuel_b.nu_sig_f = vec![0.006, 0.088];
        fuel_b.sig_s0 = Arc::new(CsrMatrixF64 {
            n_rows: 2,
            n_cols: 2,
            indptr: vec![0, 1, 3],
            indices: vec![0, 0, 1],
            values: vec![0.368, 0.020, 1.308],
        });
        MacroXsField::from_states(vec![0, 1], 2, 1, &[fuel_a, fuel_b])
            .expect("build two-zone xs")
    }

    #[test]
    fn moc_exp_lut_constant_footprint() {
        use atome_nuclear_kernel::moc_rays::{MOC_EXP_LUT_BINS, global_moc_exp_lut};

        let lut = global_moc_exp_lut();
        assert_eq!(lut.table_bytes(), MOC_EXP_LUT_BINS * size_of::<f64>());
        assert_eq!(lut.table_bytes(), 19_200);
    }

    #[test]
    fn moc_anderson_parity_and_iteration_reduction() {
        let xs = two_zone_high_dr_xs();
        let pin_a = MocPinCellSpec::homogeneous(6.0, 0);
        let pin_b = MocPinCellSpec::homogeneous(6.0, 1);
        let mut pins = Vec::with_capacity(16);
        for _iy in 0..4 {
            pins.push(pin_a.clone());
            pins.push(pin_a.clone());
            pins.push(pin_b.clone());
            pins.push(pin_b.clone());
        }
        let spec = MocLatticeSpec {
            nx: 4,
            ny: 4,
            pitch: 6.0,
            pins,
            n_azim_half: 4,
            ray_spacing_req: 0.60,
            reflective: true,
        };
        let trace = build_cyclic_ray_trace(&spec).expect("high-DR trace");

        let cfg_picard = MocSolverConfig {
            anderson_depth: 0,
            ..MocSolverConfig::default()
        };
        let cfg_aa = MocSolverConfig {
            anderson_depth: 4,
            ..MocSolverConfig::default()
        };
        assert_eq!(MocSolverConfig::default().anderson_depth, 4);

        let sol_picard = Moc2dSolver::new(&trace, cfg_picard)
            .solve_eigenvalue(&xs, None)
            .expect("picard solve");
        let sol_aa = Moc2dSolver::new(&trace, cfg_aa)
            .solve_eigenvalue(&xs, None)
            .expect("anderson solve");

        let dk = (sol_picard.keff - sol_aa.keff).abs();
        let max_dp = sol_picard
            .pin_powers
            .iter()
            .zip(&sol_aa.pin_powers)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);

        assert!(dk < 1.0e-7, "Anderson vs Picard k_eff mismatch: {dk:.3e}");
        assert!(
            max_dp < 1.0e-6,
            "Anderson vs Picard pin power mismatch: {max_dp:.3e}"
        );
        assert!(
            sol_aa.outer_iters < sol_picard.outer_iters,
            "expected Anderson(4) ({}) < Picard(0) ({}) outer iterations",
            sol_aa.outer_iters,
            sol_picard.outer_iters
        );
    }

    fn build_bench_mg_state(ng: usize, kind: usize) -> MacroXsState {
        let mut st = MacroXsState::zeros(ng, 1);
        let mut indptr = Vec::with_capacity(ng + 1);
        let mut indices = Vec::new();
        let mut values = Vec::new();
        indptr.push(0_u32);
        let ng_denom = f64::from(u32::try_from(ng.saturating_sub(1).max(1)).unwrap_or(1));

        for g in 0..ng {
            let g_u32 = u32::try_from(g).unwrap_or(0);
            let frac = f64::from(g_u32) / ng_denom;
            let sig_t = match kind {
                0 => 0.24 + 0.55 * frac,
                1 => 0.26 + 0.62 * frac,
                _ => 0.20 + 0.90 * frac,
            };
            let sig_a = match kind {
                0 => 0.010 + 0.085 * frac * frac,
                1 => 0.014 + 0.110 * frac * frac,
                _ => 0.001 + 0.018 * frac * frac,
            };
            let nu_sig_f = match kind {
                0 => 0.006 + 0.135 * frac * frac,
                1 => 0.005 + 0.105 * frac * frac,
                _ => 0.0,
            };
            let sig_s_tot = (sig_t - sig_a).max(0.05);
            let mut self_s = sig_s_tot * 0.72;
            if g > 0 {
                indices.push(g_u32 - 1);
                values.push(sig_s_tot * 0.22);
                if g > 1 {
                    indices.push(g_u32 - 2);
                    values.push(sig_s_tot * 0.06);
                } else {
                    self_s += sig_s_tot * 0.06;
                }
            } else {
                self_s += sig_s_tot * 0.28;
            }
            indices.push(g_u32);
            values.push(self_s);
            indptr.push(u32::try_from(indices.len()).unwrap_or(0));

            st.sig_t[g] = sig_t;
            st.sig_tr[g] = sig_t;
            st.sig_t2[g] = sig_t;
            st.d0[g] = 1.0 / (3.0 * sig_t);
            st.d2[g] = 1.0 / (7.0 * sig_t);
            st.sig_a[g] = sig_a;
            st.nu_sig_f[g] = nu_sig_f;
            st.chi[g] = if kind == 2 {
                0.0
            } else if g == 0 {
                0.65
            } else if g == 1 && ng > 1 {
                0.30
            } else if g == 2 && ng > 2 {
                0.05
            } else {
                0.0
            };
            st.chi_p[g] = st.chi[g];
            st.chi_d[g] = st.chi[g];
            st.inv_vel[g] = 1.0e-9 * (1.0 + 99.0 * frac);
        }
        st.beta_i = vec![0.0065];
        let ng_u32 = u32::try_from(ng).unwrap_or(0);
        st.sig_s0 = Arc::new(CsrMatrixF64 {
            n_rows: ng_u32,
            n_cols: ng_u32,
            indptr,
            indices,
            values,
        });
        st
    }

    fn build_bench_lattice(
        nx: usize,
        ny: usize,
        n_azim_half: usize,
        spacing: f64,
    ) -> MocLatticeSpec {
        let fuel_hi = MocPinCellSpec::concentric(1.26, vec![0.40, 0.46], vec![0, 0, 2]);
        let fuel_lo = MocPinCellSpec::concentric(1.26, vec![0.40, 0.46], vec![1, 1, 2]);
        let guide = MocPinCellSpec::homogeneous(1.26, 2);
        let mut pins = Vec::with_capacity(nx * ny);
        for iy in 0..ny {
            for ix in 0..nx {
                if (ix == 1 || ix == nx - 2) && (iy == 1 || iy == ny - 2) {
                    pins.push(guide.clone());
                } else if (ix + iy).is_multiple_of(2) {
                    pins.push(fuel_hi.clone());
                } else {
                    pins.push(fuel_lo.clone());
                }
            }
        }
        MocLatticeSpec {
            nx,
            ny,
            pitch: 1.26,
            pins,
            n_azim_half,
            ray_spacing_req: spacing,
            reflective: true,
        }
    }

    #[test]
    #[ignore = "release performance benchmark; run with --release -- --ignored --nocapture"]
    #[allow(
        clippy::print_stdout,
        reason = "ignored release benchmark prints timing and memory metrics"
    )]
    fn moc_zero_table_lut_release_bench() {
        use std::time::Instant;

        use atome_nuclear_kernel::moc_rays::global_moc_exp_lut;

        let lut_bytes = global_moc_exp_lut().table_bytes();

        let tr8 = build_cyclic_ray_trace(&build_bench_lattice(8, 8, 8, 0.05))
            .expect("8x8 trace");
        let xs8 = MacroXsField::from_states(
            vec![0, 1, 2],
            8,
            1,
            &[
                build_bench_mg_state(8, 0),
                build_bench_mg_state(8, 1),
                build_bench_mg_state(8, 2),
            ],
        )
        .expect("8g xs");
        let old_bytes_8 = 8 * tr8.seg_fsr_ids.len() * 3 * size_of::<f64>();
        let t0 = Instant::now();
        let sol8 = Moc2dSolver::new(&tr8, MocSolverConfig::default())
            .solve_eigenvalue(&xs8, None)
            .expect("8x8 8g solve");
        let ms8 = t0.elapsed().as_secs_f64() * 1000.0;
        println!(
            "BENCH 8x8_8g: n_rays={} n_segs={} old_table_B={old_bytes_8} lut_B={lut_bytes} \
             keff={:.8} outer={} ms={ms8:.2}",
            tr8.rays.len(),
            tr8.seg_fsr_ids.len(),
            sol8.keff,
            sol8.outer_iters,
        );

        let tr33 = build_cyclic_ray_trace(&build_bench_lattice(6, 6, 8, 0.06))
            .expect("6x6 trace");
        let xs33 = MacroXsField::from_states(
            vec![0, 1, 2],
            33,
            1,
            &[
                build_bench_mg_state(33, 0),
                build_bench_mg_state(33, 1),
                build_bench_mg_state(33, 2),
            ],
        )
        .expect("33g xs");
        let old_bytes_33 = 33 * tr33.seg_fsr_ids.len() * 3 * size_of::<f64>();
        let t1 = Instant::now();
        let sol33 = Moc2dSolver::new(&tr33, MocSolverConfig::default())
            .solve_eigenvalue(&xs33, None)
            .expect("6x6 33g solve");
        let ms33 = t1.elapsed().as_secs_f64() * 1000.0;
        println!(
            "BENCH 6x6_33g: n_rays={} n_segs={} old_table_B={old_bytes_33} lut_B={lut_bytes} \
             keff={:.8} outer={} ms={ms33:.2}",
            tr33.rays.len(),
            tr33.seg_fsr_ids.len(),
            sol33.keff,
            sol33.outer_iters,
        );

        let tr_f = build_cyclic_ray_trace(&build_bench_lattice(4, 4, 4, 0.06))
            .expect("4x4 fuel trace");
        let tr_r = build_cyclic_ray_trace(&MocLatticeSpec {
            nx: 4,
            ny: 4,
            pitch: 1.26,
            pins: vec![MocPinCellSpec::homogeneous(1.26, 0); 16],
            n_azim_half: 4,
            ray_spacing_req: 0.06,
            reflective: true,
        })
        .expect("4x4 refl trace");
        let xs_r = MacroXsField::from_single_state(1, 8, 1, build_bench_mg_state(8, 2))
            .expect("8g refl xs");
        let cfg = Moc2d1dConfig {
            dz: vec![15.0, 25.0, 25.0, 25.0, 25.0, 15.0],
            reflective_bottom: false,
            reflective_top: false,
            moc: MocSolverConfig::default(),
            max_coupling_iters: 12,
            leakage_damping: 0.5,
            tol_coupling: 1.0e-5,
        };
        let traces = [&tr_r, &tr_f, &tr_f, &tr_f, &tr_f, &tr_r];
        let xs_slices = [&xs_r, &xs8, &xs8, &xs8, &xs8, &xs_r];
        let old_bytes_ax = 4 * 8 * tr_f.seg_fsr_ids.len() * 3 * size_of::<f64>();
        let t2 = Instant::now();
        let sol_ax = Moc2d1dSolver::new(cfg)
            .solve_axial(&traces, &xs_slices)
            .expect("2d1d solve");
        let ms_ax = t2.elapsed().as_secs_f64() * 1000.0;
        println!(
            "BENCH 2d1d_6slice_4x4_8g: n_rays_f={} n_segs_f={} old_table_B={old_bytes_ax} \
             lut_B={lut_bytes} keff={:.8} coupling_iters={} bal_res={:.2e} ms={ms_ax:.2}",
            tr_f.rays.len(),
            tr_f.seg_fsr_ids.len(),
            sol_ax.keff,
            sol_ax.coupling_iters,
            sol_ax.balance_residual,
        );
    }
}
