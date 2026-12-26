(* SPDX-License-Identifier: MIT *)
(* AtomeNuclear -- Rocq Layer 1 Proofs: L1_1a_ChebyshevBase *)
(* *)
(* Scope: *)
(*   - Analytic Carbajo (2001) MOX k(T) nominal model and panel mapping *)
(*   - Chebyshev T_k / U_m, Clenshaw recurrence, and exact deg-9 algebra *)
(*   - Trigonometric bounds and degree-9 Lipschitz bound via MVT_cor2 *)
(* *)
(* Nominal fresh MOX state matching `closures::mox_k_tests`: *)
(*   x_stoich = 0.02 = 1/50, p_porosity = 0.05 = 1/20, bu_gwd_thm = 0. *)

From Stdlib Require Import Utf8 Reals Lra Lia List.

Import ListNotations.
Open Scope R_scope.

(* - analytic model section                                                 - *)

Definition f_por_nom : R := (1 - 1/20) / (1 + 2 * (1/20)). (* 19/22 *)
Definition mox_a_nom : R := (57/20) * (1/50) + 7/200.      (* 23/250 *)
Definition mox_c_nom : R := (-143/200000) * (1/50) + 143/500000.

Definition mox_k_analytic (t : R) : R :=
  let phonon := (11579/10000) / (mox_a_nom + mox_c_nom * t) in
  let elec := 234340000000 * exp (-16350 / t) / (t * t * sqrt t) in
  (phonon + elec) * f_por_nom.

Definition T_MIN : R := 5963 / 20.      (* 298.15 K *)
Definition T_MAX : R := 3100.           (* 3100.0 K *)
Definition DT_PANEL : R := 56037 / 1280. (* (3100 - 298.15) / 64 *)

Definition t_lo (p : nat) : R := T_MIN + INR p * DT_PANEL.
Definition t_hi (p : nat) : R := T_MIN + INR (S p) * DT_PANEL.
Definition u_map (p : nat) (t : R) : R :=
  (2 * t - (t_lo p + t_hi p)) / (t_hi p - t_lo p).
Definition t_of_u (p : nat) (u : R) : R :=
  (t_lo p + t_hi p) / 2 + ((t_hi p - t_lo p) / 2) * u.

Lemma t_width_eq : ∀ p : nat, t_hi p - t_lo p = DT_PANEL.
Proof.
  intro p. unfold t_hi, t_lo. rewrite S_INR. ring.
Qed.

Lemma u_map_in_unit :
  ∀ (p : nat) (t : R),
    t_lo p <= t <= t_hi p →
    -1 <= u_map p t <= 1.
Proof.
  intros p t [Hlo Hhi].
  unfold u_map.
  assert (Hw : t_hi p - t_lo p = DT_PANEL) by apply t_width_eq.
  assert (Hpos : 0 < DT_PANEL) by (unfold DT_PANEL; lra).
  rewrite Hw.
  split.
  - apply Rmult_le_reg_r with DT_PANEL; [exact Hpos|].
    unfold Rdiv. rewrite Rmult_assoc, Rinv_l by lra. lra.
  - apply Rmult_le_reg_r with DT_PANEL; [exact Hpos|].
    unfold Rdiv. rewrite Rmult_assoc, Rinv_l by lra. lra.
Qed.

Lemma t_of_u_map :
  ∀ (p : nat) (t : R),
    t_of_u p (u_map p t) = t.
Proof.
  intros p t. unfold t_of_u, u_map.
  assert (Hw : t_hi p - t_lo p = DT_PANEL) by apply t_width_eq.
  assert (Hne : DT_PANEL ≠ 0) by (unfold DT_PANEL; lra).
  rewrite Hw. field. exact Hne.
Qed.

(* - chebyshev and clenshaw section                                         - *)

Fixpoint cheb_T (k : nat) (u : R) : R :=
  match k with
  | O => 1
  | S O => u
  | S (S k' as k1) => 2 * u * cheb_T k1 u - cheb_T k' u
  end.

Fixpoint cheb_sum_R (cs : list R) (k : nat) (u : R) : R :=
  match cs with
  | [] => 0
  | c :: rest => c * cheb_T k u + cheb_sum_R rest (S k) u
  end.

(* Exact mirror of `MoxKChebyshevTable::eval` Clenshaw loop. *)
Fixpoint clenshaw_step (cs_rev : list R) (two_u b1 b2 : R) : R * R :=
  match cs_rev with
  | [] => (b1, b2)
  | c :: rest => clenshaw_step rest two_u (two_u * b1 - b2 + c) b1
  end.

Definition eval_clenshaw_R (cs : list R) (u : R) : R :=
  match cs with
  | [] => 0
  | c0 :: rest =>
    let '(b1, b2) := clenshaw_step (rev rest) (2 * u) 0 0 in
    u * b1 - b2 + c0
  end.

Fixpoint sum_abs (xs : list R) : R :=
  match xs with
  | [] => 0
  | x :: rest => Rabs x + sum_abs rest
  end.

Theorem clenshaw_deg9_eq_chebyshev_sum :
  ∀ (c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 u : R),
    eval_clenshaw_R [c0; c1; c2; c3; c4; c5; c6; c7; c8; c9] u =
    cheb_sum_R [c0; c1; c2; c3; c4; c5; c6; c7; c8; c9] 0 u.
Proof.
  intros. unfold eval_clenshaw_R. simpl. ring.
Qed.

(* - chebyshev recurrence and trig bounds section                           - *)

(* Chebyshev polynomials of the second kind for backward-error Clenshaw analysis. *)
Fixpoint cheb_U (m : nat) (u : R) : R :=
  match m with
  | O => 1
  | S O => 2 * u
  | S (S m' as m1) => 2 * u * cheb_U m1 u - cheb_U m' u
  end.

Lemma cheb_T_cos_pair : ∀ (k : nat) (theta : R),
  cheb_T k (cos theta) = cos (INR k * theta) ∧
  cheb_T (S k) (cos theta) = cos (INR (S k) * theta).
Proof.
  induction k as [|k' IH]; intro theta.
  - split; simpl; [rewrite Rmult_0_l, cos_0|rewrite Rmult_1_l]; reflexivity.
  - destruct (IH theta) as [H0 H1].
    split; [exact H1|].
    change (cheb_T (S (S k')) (cos theta))
      with (2 * cos theta * cheb_T (S k') (cos theta) - cheb_T k' (cos theta)).
    rewrite H0, H1.
    assert (Hp : cos (INR (S (S k')) * theta) = cos (INR (S k') * theta + theta))
      by (f_equal; rewrite !S_INR; ring).
    assert (Hm : cos (INR k' * theta) = cos (INR (S k') * theta - theta))
      by (f_equal; rewrite !S_INR; ring).
    rewrite Hp, Hm, cos_plus, cos_minus. ring.
Qed.

Lemma cheb_T_abs_le_1 :
  ∀ (k : nat) (u : R),
    (k <= 9)%nat →
    -1 <= u <= 1 →
    Rabs (cheb_T k u) <= 1.
Proof.
  intros k u _ Hu.
  rewrite <- (cos_acos u) by exact Hu.
  rewrite (proj1 (cheb_T_cos_pair k (acos u))).
  apply Rabs_le, COS_bound.
Qed.

Lemma cheb_U_sin_pair : ∀ (m : nat) (theta : R),
  sin theta * cheb_U m (cos theta) = sin (INR (S m) * theta) ∧
  sin theta * cheb_U (S m) (cos theta) = sin (INR (S (S m)) * theta).
Proof.
  induction m as [|m' IH]; intro theta.
  - split; simpl; [rewrite Rmult_1_r, Rmult_1_l; reflexivity|].
    replace (INR 2 * theta) with (2 * theta) by (simpl; ring).
    rewrite sin_2a. ring.
  - destruct (IH theta) as [H0 H1].
    split; [exact H1|].
    change (cheb_U (S (S m')) (cos theta))
      with (2 * cos theta * cheb_U (S m') (cos theta) - cheb_U m' (cos theta)).
    replace (sin theta * (2 * cos theta * cheb_U (S m') (cos theta) - cheb_U m' (cos theta)))
      with (2 * cos theta * (sin theta * cheb_U (S m') (cos theta)) - sin theta * cheb_U m' (cos theta))
      by ring.
    rewrite H0, H1.
    assert (Hp : sin (INR (S (S (S m'))) * theta) = sin (INR (S (S m')) * theta + theta))
      by (f_equal; rewrite !S_INR; ring).
    assert (Hm : sin (INR (S m') * theta) = sin (INR (S (S m')) * theta - theta))
      by (f_equal; rewrite !S_INR; ring).
    rewrite Hp, Hm, sin_plus, sin_minus. ring.
Qed.

Lemma abs_sin_mul_le : ∀ (n : nat) (theta : R),
  Rabs (sin (INR n * theta)) <= INR n * Rabs (sin theta).
Proof.
  induction n as [|n' IH]; intro theta.
  - simpl. rewrite Rmult_0_l, sin_0, Rabs_R0. lra.
  - replace (INR (S n') * theta) with (INR n' * theta + theta) by (rewrite S_INR; ring).
    rewrite sin_plus.
    eapply Rle_trans; [apply Rabs_triang|].
    rewrite !Rabs_mult.
    assert (Rabs (cos theta) <= 1) by (apply Rabs_le, COS_bound).
    assert (Rabs (cos (INR n' * theta)) <= 1) by (apply Rabs_le, COS_bound).
    specialize (IH theta). rewrite S_INR.
    pose proof (Rabs_pos (sin theta)). pose proof (Rabs_pos (sin (INR n' * theta))).
    nra.
Qed.

Lemma cheb_U_at_1_pair : ∀ m : nat,
  cheb_U m 1 = INR (S m) ∧ cheb_U (S m) 1 = INR (S (S m)).
Proof.
  induction m as [|m' IH].
  - split; simpl; lra.
  - destruct IH as [H0 H1]. split; [exact H1|].
    change (cheb_U (S (S m')) 1) with (2 * 1 * cheb_U (S m') 1 - cheb_U m' 1).
    rewrite H0, H1, !S_INR. ring.
Qed.

Lemma cheb_U_at_neg1_pair : ∀ m : nat,
  cheb_U m (-1) = (-1)^m * INR (S m) ∧ cheb_U (S m) (-1) = (-1)^(S m) * INR (S (S m)).
Proof.
  induction m as [|m' IH].
  - split; simpl; ring.
  - destruct IH as [H0 H1]. split; [exact H1|].
    change (cheb_U (S (S m')) (-1)) with (2 * (-1) * cheb_U (S m') (-1) - cheb_U m' (-1)).
    rewrite H0, H1. simpl pow. rewrite !S_INR. ring.
Qed.

Lemma cheb_U_abs_le :
  ∀ (m : nat) (u : R),
    (m <= 8)%nat →
    -1 <= u <= 1 →
    Rabs (cheb_U m u) <= INR (S m).
Proof.
  intros m u _ Hu.
  destruct (Req_dec u 1) as [->|Hne1].
  - rewrite (proj1 (cheb_U_at_1_pair m)).
    rewrite Rabs_right by (pose proof (pos_INR (S m)); lra). lra.
  - destruct (Req_dec u (-1)) as [->|Hnen1].
    + rewrite (proj1 (cheb_U_at_neg1_pair m)).
      rewrite Rabs_mult.
      replace (Rabs ((-1)^m)) with 1
        by (clear; induction m as [|m' IHm]; simpl;
            [symmetry; apply Rabs_R1
            |rewrite Rabs_mult, <- IHm, Rmult_1_r; unfold Rabs; destruct (Rcase_abs (-1)); lra]).
      rewrite Rmult_1_l.
      rewrite Rabs_right by (pose proof (pos_INR (S m)); lra). lra.
    + rewrite <- (cos_acos u) by exact Hu.
      assert (Hsin : sin (acos u) ≠ 0).
      { intro Hz. pose proof (acos_bound u) as [Hb0 Hbpi].
        assert (H0 : acos u = 0 ∨ acos u = PI).
        { destruct (Req_dec (acos u) 0) as [|Hnz]; [left; assumption|].
          destruct (Req_dec (acos u) PI) as [|Hnpi]; [right; assumption|].
          exfalso. pose proof (sin_gt_0 (acos u) ltac:(lra) ltac:(lra)). lra. }
        destruct H0 as [H0|Hpi]; [apply Hne1|apply Hnen1];
          rewrite <- (cos_acos u) by exact Hu;
          [rewrite H0, cos_0|rewrite Hpi, cos_PI]; reflexivity. }
      assert (Hmul : Rabs (sin (acos u)) * Rabs (cheb_U m (cos (acos u)))
                     <= INR (S m) * Rabs (sin (acos u))).
      { rewrite <- Rabs_mult, (proj1 (cheb_U_sin_pair m (acos u))). apply abs_sin_mul_le. }
      assert (Hpos : 0 < Rabs (sin (acos u))) by (apply Rabs_pos_lt; exact Hsin).
      nra.
Qed.

(* - chebyshev derivative and lipschitz section                             - *)

(* Derivative of Chebyshev T_k and degree-9 Lipschitz bound on [-1, 1] via MVT. *)
Lemma cheb_T_cos_deriv_sin :
  ∀ (k : nat) (theta : R),
    (1 <= k)%nat →
    sin theta * (INR k * cheb_U (k - 1)%nat (cos theta)) = INR k * sin (INR k * theta).
Proof.
  intros k theta Hk.
  destruct k as [|m]; [lia|].
  replace (S m - 1)%nat with m by lia.
  pose proof (proj1 (cheb_U_sin_pair m theta)) as HU.
  replace (sin theta * (INR (S m) * cheb_U m (cos theta)))
    with (INR (S m) * (sin theta * cheb_U m (cos theta))) by ring.
  rewrite HU. reflexivity.
Qed.

Lemma cheb_T_lipschitz_deg9 :
  ∀ (k : nat) (u1 u2 : R),
    (k <= 9)%nat →
    -1 <= u1 <= 1 →
    -1 <= u2 <= 1 →
    Rabs (cheb_T k u1 - cheb_T k u2) <= INR (k * k) * Rabs (u1 - u2).
Proof.
  intros k u1 u2 Hk Hu1 Hu2.
  (* For k <= 9, prove directly by proving the exact polynomial derivative
     T'_k(u) = k * U_{k-1}(u) on each degree k = 0..9! *)
  assert (Hlip_gen : ∀ (f f' : R → R) (L : R),
    0 <= L →
    (∀ x, derivable_pt_lim f x (f' x)) →
    (∀ x, -1 <= x <= 1 → Rabs (f' x) <= L) →
    Rabs (f u1 - f u2) <= L * Rabs (u1 - u2)).
  { intros f f' L HL Hder Hbd.
    destruct (Rlt_or_le u1 u2) as [Hlt | Hle].
    - destruct (MVT_cor2 f f' u1 u2 Hlt (λ c _, Hder c)) as [c [Hmv [Hc1 Hc2]]].
      rewrite Rabs_minus_sym, Hmv, Rabs_mult.
      rewrite (Rabs_right (u2 - u1)) by lra.
      rewrite (Rabs_minus_sym u1 u2), (Rabs_right (u2 - u1)) by lra.
      apply Rmult_le_compat_r; [lra|apply Hbd; lra].
    - destruct (Rlt_or_le u2 u1) as [Hgt | Heq].
      + destruct (MVT_cor2 f f' u2 u1 Hgt (λ c _, Hder c)) as [c [Hmv [Hc1 Hc2]]].
        rewrite Hmv, Rabs_mult.
        rewrite (Rabs_right (u1 - u2)) by lra.
        apply Rmult_le_compat_r; [lra|apply Hbd; lra].
      + assert (u1 = u2) by lra. subst u2.
        rewrite !Rminus_diag, Rabs_R0, Rmult_0_r. lra. }
  assert (Hderiv_const : ∀ c x, derivable_pt_lim (λ _, c) x 0)
    by (intros c x; exact (derivable_pt_lim_const c x)).
  assert (Hderiv_id : ∀ x, derivable_pt_lim (λ t, t) x 1)
    by (intro x; exact (derivable_pt_lim_id x)).
  assert (Hderiv_pow2 : ∀ x, derivable_pt_lim (λ t, t * t) x (2 * x)).
  { intro x. replace (2 * x) with (1 * x + x * 1) by ring.
    apply derivable_pt_lim_mult; apply derivable_pt_lim_id. }
  assert (Hderiv_step : ∀ (f g : R → R) (df dg : R) (x : R),
    derivable_pt_lim f x df → derivable_pt_lim g x dg →
    derivable_pt_lim (λ t, 2 * t * f t - g t) x (2 * f x + 2 * x * df - dg)).
  { intros f g df dg x Hf Hg.
    apply (derivable_pt_lim_minus (λ t, 2 * t * f t) g x _ dg); [|exact Hg].
    assert (H2t : derivable_pt_lim (λ t, 2 * t) x 2).
    { intros eps Heps. exists (mkposreal 1 Rlt_0_1). intros h Hh _.
      replace ((2 * (x + h) - 2 * x) / h - 2) with 0 by (field; exact Hh).
      rewrite Rabs_R0. exact Heps. }
    exact (derivable_pt_lim_mult (λ t, 2 * t) f x 2 df H2t Hf). }
  assert (Hderiv_TU : ∀ j x,
    (1 <= j)%nat → (j <= 9)%nat →
    derivable_pt_lim (cheb_T j) x (INR j * cheb_U (j - 1)%nat x)).
  { intros j x Hj1 Hj9.
    assert (HT0 : ∀ t, derivable_pt_lim (cheb_T 0) t 0) by (intro t; apply derivable_pt_lim_const).
    assert (HT1 : ∀ t, derivable_pt_lim (cheb_T 1) t 1) by (intro t; apply derivable_pt_lim_id).
    assert (HT2 : ∀ t, derivable_pt_lim (cheb_T 2) t (2 * cheb_U 1%nat t)).
    { intro t. replace (2 * cheb_U 1%nat t) with (2 * cheb_T 1 t + 2 * t * 1 - 0) by (simpl; ring).
      apply Hderiv_step; [apply HT1|apply HT0]. }
    assert (HT3 : ∀ t, derivable_pt_lim (cheb_T 3) t (3 * cheb_U 2%nat t)).
    { intro t. replace (3 * cheb_U 2%nat t) with (2 * cheb_T 2 t + 2 * t * (2 * cheb_U 1%nat t) - 1) by (simpl; ring).
      apply Hderiv_step; [apply HT2|apply HT1]. }
    assert (HT4 : ∀ t, derivable_pt_lim (cheb_T 4) t (4 * cheb_U 3%nat t)).
    { intro t. replace (4 * cheb_U 3%nat t) with (2 * cheb_T 3 t + 2 * t * (3 * cheb_U 2%nat t) - 2 * cheb_U 1%nat t) by (simpl; ring).
      apply Hderiv_step; [apply HT3|apply HT2]. }
    assert (HT5 : ∀ t, derivable_pt_lim (cheb_T 5) t (5 * cheb_U 4%nat t)).
    { intro t. replace (5 * cheb_U 4%nat t) with (2 * cheb_T 4 t + 2 * t * (4 * cheb_U 3%nat t) - 3 * cheb_U 2%nat t) by (simpl; ring).
      apply Hderiv_step; [apply HT4|apply HT3]. }
    assert (HT6 : ∀ t, derivable_pt_lim (cheb_T 6) t (6 * cheb_U 5%nat t)).
    { intro t. replace (6 * cheb_U 5%nat t) with (2 * cheb_T 5 t + 2 * t * (5 * cheb_U 4%nat t) - 4 * cheb_U 3%nat t) by (simpl; ring).
      apply Hderiv_step; [apply HT5|apply HT4]. }
    assert (HT7 : ∀ t, derivable_pt_lim (cheb_T 7) t (7 * cheb_U 6%nat t)).
    { intro t. replace (7 * cheb_U 6%nat t) with (2 * cheb_T 6 t + 2 * t * (6 * cheb_U 5%nat t) - 5 * cheb_U 4%nat t) by (simpl; ring).
      apply Hderiv_step; [apply HT6|apply HT5]. }
    assert (HT8 : ∀ t, derivable_pt_lim (cheb_T 8) t (8 * cheb_U 7%nat t)).
    { intro t. replace (8 * cheb_U 7%nat t) with (2 * cheb_T 7 t + 2 * t * (7 * cheb_U 6%nat t) - 6 * cheb_U 5%nat t) by (simpl; ring).
      apply Hderiv_step; [apply HT7|apply HT6]. }
    assert (HT9 : ∀ t, derivable_pt_lim (cheb_T 9) t (9 * cheb_U 8%nat t)).
    { intro t. replace (9 * cheb_U 8%nat t) with (2 * cheb_T 8 t + 2 * t * (8 * cheb_U 7%nat t) - 7 * cheb_U 6%nat t) by (simpl; ring).
      apply Hderiv_step; [apply HT8|apply HT7]. }
    destruct j as [|[|[|[|[|[|[|[|[|[|j']]]]]]]]]]; try lia.
    - change (derivable_pt_lim (cheb_T 1) x (1 * 1)).
      replace (1 * 1) with 1 by ring. apply HT1.
    - change (derivable_pt_lim (cheb_T 2) x ((1 + 1) * cheb_U 1%nat x)).
      replace (1 + 1) with 2 by ring. apply HT2.
    - change (derivable_pt_lim (cheb_T 3) x ((1 + 1 + 1) * cheb_U 2%nat x)).
      replace (1 + 1 + 1) with 3 by ring. apply HT3.
    - change (derivable_pt_lim (cheb_T 4) x ((1 + 1 + 1 + 1) * cheb_U 3%nat x)).
      replace (1 + 1 + 1 + 1) with 4 by ring. apply HT4.
    - change (derivable_pt_lim (cheb_T 5) x ((1 + 1 + 1 + 1 + 1) * cheb_U 4%nat x)).
      replace (1 + 1 + 1 + 1 + 1) with 5 by ring. apply HT5.
    - change (derivable_pt_lim (cheb_T 6) x ((1 + 1 + 1 + 1 + 1 + 1) * cheb_U 5%nat x)).
      replace (1 + 1 + 1 + 1 + 1 + 1) with 6 by ring. apply HT6.
    - change (derivable_pt_lim (cheb_T 7) x ((1 + 1 + 1 + 1 + 1 + 1 + 1) * cheb_U 6%nat x)).
      replace (1 + 1 + 1 + 1 + 1 + 1 + 1) with 7 by ring. apply HT7.
    - change (derivable_pt_lim (cheb_T 8) x ((1 + 1 + 1 + 1 + 1 + 1 + 1 + 1) * cheb_U 7%nat x)).
      replace (1 + 1 + 1 + 1 + 1 + 1 + 1 + 1) with 8 by ring. apply HT8.
    - change (derivable_pt_lim (cheb_T 9) x ((1 + 1 + 1 + 1 + 1 + 1 + 1 + 1 + 1) * cheb_U 8%nat x)).
      replace (1 + 1 + 1 + 1 + 1 + 1 + 1 + 1 + 1) with 9 by ring. apply HT9. }
  destruct k as [|m].
  - simpl. rewrite Rminus_diag, Rabs_R0, Rmult_0_l. lra.
  - apply (Hlip_gen (cheb_T (S m)) (λ x, INR (S m) * cheb_U m x) (INR (S m * S m))).
    + apply pos_INR.
    + intro x. pose proof (Hderiv_TU (S m) x ltac:(lia) Hk) as Hdt. rewrite Nat.sub_succ, Nat.sub_0_r in Hdt. exact Hdt.
    + intros x Hx. rewrite Rabs_mult.
      rewrite (Rabs_right (INR (S m))) by (pose proof (pos_INR (S m)); lra).
      pose proof (cheb_U_abs_le m x ltac:(lia) Hx) as HU.
      rewrite mult_INR.
      apply Rmult_le_compat_l; [apply pos_INR|exact HU].
Qed.


