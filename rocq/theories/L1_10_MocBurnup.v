(* SPDX-License-Identifier: MIT *)
(* AtomeNuclear -- Rocq Layer 1 Proofs: L1_10_MocBurnup
 *
 * Models Method-of-Characteristics (MOC) cyclic ray spacing, segment
 * attenuation/update positivity, assembly shuffle bijections, and cooling-decay
 * nucleon conservation:
 *   - Cyclic MOC ray spacing positivity and requirement bound (C53)
 *   - MOC attenuation factor bounds in `[0, 1]` and `(0, 1]` (C54)
 *   - MOC angular flux update non-negativity (C54)
 *   - Assembly shuffle bijection slot-count and uniqueness preservation (C55)
 *   - Cooling-decay nucleon conservation and non-negative inventory (C56)
 *)

From Stdlib Require Import Unicode.Utf8 Reals Lra Lia List.

Import ListNotations.
Open Scope R_scope.

(* - definitions section                                                    - *)

(* Finite real sum `sum_{k=0}^{n-1} f k`. *)
Fixpoint sum_nat (f : nat → R) (n : nat) : R :=
  match n with
  | O => 0
  | S k => sum_nat f k + f k
  end.

(* Time derivative `(M * N)_i = sum_{j=0}^{n-1} M i j * N j`. *)
Definition decay_deriv (M : nat → nat → R) (N : nat → R) (n i : nat) : R :=
  sum_nat (λ j, M i j * N j) n.

(* - helper lemmas section                                                  - *)

(* Zero sum when every summand on `[0, n)` vanishes. *)
Lemma sum_nat_zero :
  ∀ (f : nat → R) (n : nat),
    (∀ k : nat, (k < n)%nat → f k = 0) →
    sum_nat f n = 0.
Proof.
  intros f n Hzero.
  induction n as [| k IH]; simpl.
  - reflexivity.
  - rewrite IH by (intros j Hj; apply Hzero; lia).
    rewrite Hzero by lia.
    ring.
Qed.

(* Non-negative sum when every summand on `[0, n)` is non-negative. *)
Lemma sum_nat_nonneg :
  ∀ (f : nat → R) (n : nat),
    (∀ k : nat, (k < n)%nat → 0 <= f k) →
    0 <= sum_nat f n.
Proof.
  intros f n Hnn.
  induction n as [| k IH]; simpl.
  - lra.
  - assert (Hprev : 0 <= sum_nat f k)
      by (apply IH; intros j Hj; apply Hnn; lia).
    assert (Hlast : 0 <= f k) by (apply Hnn; lia).
    lra.
Qed.

(* Scalar factor distribution across a finite sum. *)
Lemma sum_nat_scal_l :
  ∀ (c : R) (f : nat → R) (n : nat),
    c * sum_nat f n = sum_nat (λ k, c * f k) n.
Proof.
  intros c f n.
  induction n as [| k IH]; simpl.
  - ring.
  - rewrite Rmult_plus_distr_l, IH.
    ring.
Qed.

(* Scalar factor distribution on the right across a finite sum. *)
Lemma sum_nat_scal_r :
  ∀ (c : R) (f : nat → R) (n : nat),
    sum_nat f n * c = sum_nat (λ k, f k * c) n.
Proof.
  intros c f n.
  induction n as [| k IH]; simpl.
  - ring.
  - rewrite Rmult_plus_distr_r, IH.
    ring.
Qed.

(* Pointwise extensionality for `sum_nat`. *)
Lemma sum_nat_ext :
  ∀ (f g : nat → R) (n : nat),
    (∀ k : nat, (k < n)%nat → f k = g k) →
    sum_nat f n = sum_nat g n.
Proof.
  intros f g n Hext.
  induction n as [| k IH]; simpl.
  - reflexivity.
  - rewrite IH by (intros j Hj; apply Hext; lia).
    rewrite Hext by lia.
    reflexivity.
Qed.

(* Additivity of `sum_nat`. *)
Lemma sum_nat_plus :
  ∀ (f g : nat → R) (n : nat),
    sum_nat (λ k, f k + g k) n = sum_nat f n + sum_nat g n.
Proof.
  intros f g n.
  induction n as [| k IH]; simpl.
  - ring.
  - rewrite IH.
    ring.
Qed.

(* Exchange order of summation (finite Fubini). *)
Lemma sum_nat_swap :
  ∀ (f : nat → nat → R) (m n : nat),
    sum_nat (λ i, sum_nat (λ j, f i j) n) m =
    sum_nat (λ j, sum_nat (λ i, f i j) m) n.
Proof.
  intros f m n.
  induction m as [| k IH]; simpl.
  - symmetry. apply sum_nat_zero.
    intros j _. reflexivity.
  - rewrite IH.
    symmetry.
    rewrite <- sum_nat_plus.
    apply sum_nat_ext.
    intros j _. reflexivity.
Qed.

(* - moc ray and transport theorems section                                 - *)

(* Headline (C53): for pitch `L > 0` and ray count `n >= 1`, the cyclic ray
 * spacing `L / INR n` is strictly positive and meets `delta_req` whenever
 * `INR n * delta_req >= L`. *)
Theorem moc_cyclic_spacing_pos_and_le :
  ∀ (L delta_req : R) (n : nat),
    0 < L →
    (1 <= n)%nat →
    0 < L / INR n ∧
    (INR n * delta_req >= L → L / INR n <= delta_req).
Proof.
  intros L delta_req n HL Hn.
  assert (Hn_pos : 0 < INR n) by (apply lt_0_INR; lia).
  split.
  - apply Rdiv_lt_0_compat; assumption.
  - intro Hreq.
    apply Rmult_le_reg_r with (r := INR n); [exact Hn_pos |].
    replace (L / INR n * INR n) with L by (field; lra).
    lra.
Qed.

(* Headline (C54): for optical thickness `tau >= 0`, the attenuation weight
 * `1 - exp (-tau)` lies in `[0, 1]`, and for `tau > 0` the normalized factor
 * `(1 - exp (-tau)) / tau` lies in `(0, 1]`. *)
Theorem moc_attenuation_factor_bounds :
  ∀ tau : R,
    (0 <= tau → 0 <= 1 - exp (-tau) ∧ 1 - exp (-tau) <= 1) ∧
    (0 < tau → 0 < (1 - exp (-tau)) / tau ∧ (1 - exp (-tau)) / tau <= 1).
Proof.
  intro tau.
  split.
  - intro Htau.
    assert (Hexp_pos : 0 < exp (-tau)) by apply exp_pos.
    assert (Hexp_le1 : exp (-tau) <= 1).
    { rewrite <- exp_0.
      destruct (Req_dec (-tau) 0) as [Hz | Hnz].
      - rewrite Hz. lra.
      - apply Rlt_le. apply exp_increasing. lra. }
    lra.
  - intro Htau.
    assert (Hexp_lt1 : exp (-tau) < 1).
    { rewrite <- exp_0. apply exp_increasing. lra. }
    assert (Hnum_pos : 0 < 1 - exp (-tau)) by lra.
    assert (Hineq : 1 + (-tau) < exp (-tau)) by (apply exp_ineq1; lra).
    split.
    + apply Rdiv_lt_0_compat; assumption.
    + apply Rmult_le_reg_r with (r := tau); [exact Htau |].
      replace ((1 - exp (-tau)) / tau * tau) with (1 - exp (-tau)) by (field; lra).
      lra.
Qed.

(* Headline (C54): MOC characteristic flux update preserves non-negativity for
 * non-negative incoming flux, isotropic source, and optical thickness. *)
Theorem moc_flux_update_nonneg :
  ∀ psi_in q_bar tau : R,
    0 <= psi_in →
    0 <= q_bar →
    0 <= tau →
    0 <= psi_in * exp (-tau) + q_bar * (1 - exp (-tau)).
Proof.
  intros psi_in q_bar tau Hpsi Hq Htau.
  assert (Hexp_pos : 0 < exp (-tau)) by apply exp_pos.
  destruct (moc_attenuation_factor_bounds tau) as [Hbounds _].
  destruct (Hbounds Htau) as [Hatt_nn _].
  nra.
Qed.

(* - shuffle and cooling theorems section                                   - *)

(* Headline (C55): any bijective assembly shuffle map `f` (with inverse `g`) on
 * `[0, n)` preserves slot count, produces no duplicate destinations, and maps
 * every in-range destination to a unique in-range source slot. *)
Theorem shuffle_map_bijection_count_eq :
  ∀ (n : nat) (f g : nat → nat),
    (∀ i : nat, (i < n)%nat → (f i < n)%nat) →
    (∀ j : nat, (j < n)%nat → (g j < n)%nat) →
    (∀ i : nat, (i < n)%nat → g (f i) = i) →
    (∀ j : nat, (j < n)%nat → f (g j) = j) →
    length (map f (seq 0 n)) = n ∧
    NoDup (map f (seq 0 n)) ∧
    (∀ j : nat, (j < n)%nat → exists! i : nat, (i < n)%nat ∧ f i = j).
Proof.
  intros n f g Hf_rng Hg_rng Hgf Hfg.
  repeat split.
  - rewrite length_map, length_seq. reflexivity.
  - assert (Hnodup_inj : ∀ l : list nat,
      NoDup l →
      (∀ x y : nat, In x l → In y l → f x = f y → x = y) →
      NoDup (map f l)).
    { intros l Hl. induction Hl as [| a l' HnotIn Hl' IH]; intro Hinj; simpl.
      - constructor.
      - constructor.
        + intro Hin. apply in_map_iff in Hin as [b [Hfb Hb]].
          apply HnotIn.
          assert (Heq : a = b) by (apply Hinj; simpl; auto).
          subst b. exact Hb.
        + apply IH. intros x y Hx Hy Hxy. apply Hinj; simpl; auto. }
    apply Hnodup_inj.
    + apply seq_NoDup.
    + intros x y Hx Hy Hxy.
      apply in_seq in Hx.
      apply in_seq in Hy.
      assert (Heq : g (f x) = g (f y)) by (rewrite Hxy; reflexivity).
      rewrite !Hgf in Heq by lia.
      exact Heq.
  - intros j Hj.
    exists (g j).
    repeat split.
    + apply Hg_rng. exact Hj.
    + apply Hfg. exact Hj.
    + intros i [Hi Hfi].
      rewrite <- Hfi.
      apply Hgf.
      exact Hi.
Qed.

(* Headline (C56): if every column of decay transfer matrix `M` annihilates
 * nucleon weights `A` (`sum_i A_i * M_{i,j} = 0`), then total nucleon count
 * has zero time derivative and non-negative densities yield non-negative
 * heavy-metal inventory. *)
Theorem cooling_decay_nucleon_conservation :
  ∀ (n : nat) (A N : nat → R) (M : nat → nat → R),
    (∀ j : nat, (j < n)%nat → sum_nat (λ i, A i * M i j) n = 0) →
    sum_nat (λ i, A i * decay_deriv M N n i) n = 0 ∧
    ((∀ i : nat, (i < n)%nat → 0 <= A i) →
     (∀ i : nat, (i < n)%nat → 0 <= N i) →
     0 <= sum_nat (λ i, A i * N i) n).
Proof.
  intros n A N M Hcons.
  split.
  - unfold decay_deriv.
    transitivity (sum_nat (λ i, sum_nat (λ j, (A i * M i j) * N j) n) n).
    + apply sum_nat_ext.
      intros i _.
      rewrite sum_nat_scal_l.
      apply sum_nat_ext.
      intros j _. ring.
    + rewrite sum_nat_swap.
      apply sum_nat_zero.
      intros j Hj.
      rewrite <- sum_nat_scal_r.
      rewrite Hcons by exact Hj.
      ring.
  - intros HA HN.
    apply sum_nat_nonneg.
    intros i Hi.
    apply Rmult_le_pos; [apply HA | apply HN]; exact Hi.
Qed.
