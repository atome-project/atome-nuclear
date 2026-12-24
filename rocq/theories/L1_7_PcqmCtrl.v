(* SPDX-License-Identifier: MIT *)
(* AtomeNuclear -- Rocq Layer 1 Proofs: L1_7_PcqmCtrl
 *
 * Models the PCQM adaptive macro-step controller, denominator guard, rejection
 * halving termination, and variable-step BDF-2 weights in
 * `crates/atome-nuclear-kernel/src/pcqm_ctrl.rs` (C14).
 *
 * Proves strict denominator positivity, clamped step bounds, strict decrease
 * and finite termination under halving, BDF-2 consistency and sign bounds on
 * zero-stable step ratios `0 < r <= 2`, and exact differentiation of arbitrary
 * quadratic polynomials.
 *)

From Stdlib Require Import Utf8 Reals ZArith Lra Lia.

Open Scope R_scope.

(* - definitions section                                                    - *)

(* Exact rational controller constants matching `pcqm_ctrl.rs`. *)
Definition pcqm_eta_floor : R := 1 / 100000000.
Definition pcqm_safety : R := 9 / 10.
Definition pcqm_max_growth : R := 3 / 2.
Definition pcqm_halve : R := 1 / 2.

(* Guarded shape-error denominator `max(eta_psi, 1e-8)`. *)
Definition pcqm_eta_denom (eta_psi : R) : R :=
  Rmax eta_psi pcqm_eta_floor.

(* Clamps candidate macro-step into `[dt_min, dt_max]`. *)
Definition pcqm_clamp_dt (dt_cand dt_min dt_max : R) : R :=
  Rmax dt_min (Rmin dt_cand dt_max).

(* Accepted next macro-step formula before rounding. *)
Definition pcqm_accept_next_dt (dt_shape dt_min dt_max growth_root : R) : R :=
  pcqm_clamp_dt
    (pcqm_safety * dt_shape * Rmin growth_root pcqm_max_growth)
    dt_min
    dt_max.

(* Variable-step BDF-2 coefficients for step ratio `r = dt_n / dt_prev`. *)
Definition bdf2_alpha0 (r : R) : R := (1 + 2 * r) / (1 + r).
Definition bdf2_alpha1 (r : R) : R := -(1 + r).
Definition bdf2_alpha2 (r : R) : R := (r * r) / (1 + r).

(* - helper lemmas section                                                  - *)

(* Elementary exponential dominance: `INR k < 2 ^ k` for every `k : nat`. *)
Lemma inr_lt_two_pow :
  ∀ k : nat, INR k < 2 ^ k.
Proof.
  induction k as [| k IH].
  - simpl. lra.
  - destruct k as [| k'].
    + simpl. lra.
    + destruct (Nat.eq_dec k' 0%nat) as [-> | Hk'].
      * simpl. lra.
      * rewrite S_INR. change (2 ^ S (S k')) with (2 * 2 ^ S k').
        assert (Hge : 1 <= INR (S k')) by (rewrite S_INR; pose proof (pos_INR k'); lra).
        lra.
Qed.

(* - controller theorems section                                            - *)

(* Headline: denominator guard stays at least `1e-8 > 0`, making `eta_tol / d > 0`. *)
Theorem pcqm_eta_denom_pos :
  ∀ eta_psi eta_tol,
    0 <= eta_psi →
    0 < eta_tol →
    pcqm_eta_floor <= pcqm_eta_denom eta_psi ∧
    0 < pcqm_eta_denom eta_psi ∧
    0 < eta_tol / pcqm_eta_denom eta_psi.
Proof.
  intros eta_psi eta_tol _ Htol.
  unfold pcqm_eta_denom.
  assert (Hfl : 0 < pcqm_eta_floor) by (unfold pcqm_eta_floor; lra).
  assert (Hge : pcqm_eta_floor <= Rmax eta_psi pcqm_eta_floor) by apply Rmax_r.
  assert (Hpos : 0 < Rmax eta_psi pcqm_eta_floor) by lra.
  repeat split.
  - exact Hge.
  - exact Hpos.
  - apply Rdiv_lt_0_compat; assumption.
Qed.

(* Headline: accepted next macro-step always lies in `[dt_min, dt_max]` and is `> 0`. *)
Theorem pcqm_accept_next_dt_in_bounds :
  ∀ dt_shape dt_min dt_max growth_root,
    0 < dt_shape →
    0 < dt_min →
    dt_min <= dt_max →
    0 <= growth_root →
    let res := pcqm_accept_next_dt dt_shape dt_min dt_max growth_root in
    dt_min <= res ∧ res <= dt_max ∧ 0 < res.
Proof.
  intros dt_shape dt_min dt_max growth_root _ Hmin Hminmax _.
  simpl. unfold pcqm_accept_next_dt, pcqm_clamp_dt.
  set (x := Rmin (pcqm_safety * dt_shape * Rmin growth_root pcqm_max_growth) dt_max).
  assert (Hlo : dt_min <= Rmax dt_min x) by apply Rmax_l.
  assert (Hhi : Rmax dt_min x <= dt_max).
  { apply Rmax_lub.
    - exact Hminmax.
    - unfold x. apply Rmin_r. }
  repeat split; lra.
Qed.

(* Headline: halving a positive step remains positive and strictly decreases it. *)
Theorem pcqm_halve_strictly_decreases :
  ∀ dt_shape,
    0 < dt_shape →
    0 < pcqm_halve * dt_shape ∧ pcqm_halve * dt_shape < dt_shape.
Proof.
  intros dt_shape Hdt.
  unfold pcqm_halve.
  lra.
Qed.

(* Headline: repeated halving drops any positive step strictly below `dt_min`. *)
Theorem pcqm_halve_terminates_below_min :
  ∀ dt_shape dt_min,
    0 < dt_shape →
    0 < dt_min →
    ∃ k : nat, dt_shape * (/ 2) ^ k < dt_min.
Proof.
  intros dt_shape dt_min Hdt Hmin.
  set (q := dt_shape / dt_min).
  assert (Hq_pos : 0 < q) by (apply Rdiv_lt_0_compat; assumption).
  destruct (archimed q) as [Hup _].
  set (z := up q).
  assert (Hz_pos : (0 < z)%Z).
  { apply lt_IZR. simpl. unfold z. lra. }
  set (k := Z.to_nat z).
  exists k.
  assert (Hk_eq : INR k = IZR z).
  { rewrite INR_IZR_INZ. unfold k. rewrite Z2Nat.id; [reflexivity | lia]. }
  assert (Hpow_gt : q < 2 ^ k).
  { assert (Hlt := inr_lt_two_pow k).
    rewrite Hk_eq in Hlt. unfold z in Hlt. lra. }
  assert (Hpow_pos : 0 < 2 ^ k) by (apply pow_lt; lra).
  assert (Hprod : dt_shape < dt_min * 2 ^ k).
  { unfold q in Hpow_gt.
    apply Rmult_lt_compat_r with (r := dt_min) in Hpow_gt; [| exact Hmin].
    assert (Heq : dt_shape / dt_min * dt_min = dt_shape) by (field; lra).
    lra. }
  assert (Hinv : (/ 2) ^ k = / (2 ^ k)) by apply pow_inv.
  rewrite Hinv.
  apply Rmult_lt_compat_r with (r := / (2 ^ k)) in Hprod; [| apply Rinv_0_lt_compat; exact Hpow_pos].
  assert (Heq2 : dt_min * 2 ^ k * / (2 ^ k) = dt_min) by (field; lra).
  lra.
Qed.

(* - bdf2 theorems section                                                  - *)

(* Headline: BDF-2 weights have expected signs and sum identically to zero. *)
Theorem bdf2_coeffs_consistency_and_signs :
  ∀ r,
    0 < r →
    r <= 2 →
    bdf2_alpha0 r > 1 ∧
    bdf2_alpha1 r < -1 ∧
    bdf2_alpha2 r > 0 ∧
    bdf2_alpha0 r + bdf2_alpha1 r + bdf2_alpha2 r = 0.
Proof.
  intros r Hr0 _.
  unfold bdf2_alpha0, bdf2_alpha1, bdf2_alpha2.
  assert (Hden_pos : 0 < 1 + r) by lra.
  assert (Hden_nz : 1 + r <> 0) by lra.
  repeat split.
  - unfold Rgt.
    apply Rmult_lt_reg_r with (r := 1 + r); [exact Hden_pos |].
    assert (Heq : (1 + 2 * r) / (1 + r) * (1 + r) = 1 + 2 * r) by (field; exact Hden_nz).
    lra.
  - lra.
  - unfold Rgt. apply Rdiv_lt_0_compat; nra.
  - field. exact Hden_nz.
Qed.

(* Headline: variable-step BDF-2 differentiates arbitrary quadratics exactly. *)
Theorem bdf2_exact_on_quadratics :
  ∀ dt_n dt_prev t_n c0 c1 c2,
    0 < dt_n →
    0 < dt_prev →
    let r := dt_n / dt_prev in
    let y := λ t, c0 + c1 * t + c2 * t * t in
    let dy := λ t, c1 + 2 * c2 * t in
    (bdf2_alpha0 r * y (t_n + dt_n)
     + bdf2_alpha1 r * y t_n
     + bdf2_alpha2 r * y (t_n - dt_prev)) / dt_n
    = dy (t_n + dt_n).
Proof.
  intros dt_n dt_prev t_n c0 c1 c2 Hdn Hdp.
  simpl. unfold bdf2_alpha0, bdf2_alpha1, bdf2_alpha2.
  assert (Hdn_nz : dt_n <> 0) by lra.
  assert (Hdp_nz : dt_prev <> 0) by lra.
  assert (Hsum_nz : dt_prev + dt_n <> 0) by lra.
  field. repeat split; assumption.
Qed.
