// SPDX-License-Identifier: MIT

//! Integration tests for outside-in `Gd2O3` spatial burnout in [`OnionRingDepleter`].

use atome_depletion::{GD_CAPTURE_SIGMA_B, OnionRingDepleter};

// - tests section                                                                    - //

#[test]
fn gd_onion_ring_burns_outside_in_and_conserves_atoms() {
    let total_gd = 2.0e-3_f64;
    let mut dep = OnionRingDepleter::new_natural_gd(8, 0.41, total_gd).unwrap();
    let init_atoms: f64 = dep.gd_densities.iter().flat_map(|row| row.iter()).sum();
    let init_gd155 = dep.gd_densities[0][1];
    let init_gd157 = dep.gd_densities[0][3];

    let step = dep.step(3.0e13, 86_400.0 * 30.0, 40).unwrap();
    let final_atoms: f64 = dep.gd_densities.iter().flat_map(|row| row.iter()).sum();

    // Total Gd atom number is strictly conserved along the capture chain.
    assert!((final_atoms - init_atoms).abs() / init_atoms < 1.0e-12);
    // Outermost ring (7) is exposed to full surface flux and depletes strictly faster
    // than the self-shielded center ring (0) for both Gd-155 (idx 1) and Gd-157 (idx 3).
    assert!(step.gd_densities[7][1] < step.gd_densities[0][1]);
    assert!(step.gd_densities[7][3] < step.gd_densities[0][3]);
    assert!(step.gd_densities[7][1] < init_gd155);
    assert!(step.gd_densities[7][3] < init_gd157);
    // Gd-157 has ~4x larger capture cross section than Gd-155.
    const { assert!(GD_CAPTURE_SIGMA_B[3] > 3.0 * GD_CAPTURE_SIGMA_B[1]) };
    assert!(step.gd_densities[7][3] / init_gd157 < step.gd_densities[7][1] / init_gd155);
}
