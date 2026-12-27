(* SPDX-License-Identifier: MIT *)
(* AtomeNuclear -- Rocq Layer 1 Proofs: L1_12_SelfShielding
 *
 * Models Carlvik (1967) two-term rational equivalence, two-band subgroup
 * effective cross-section bounds and background monotonicity, and SPH
 * equivalence clamping bounds:
 *   - Carlvik escape cross section positivity and bounds (C59)
 *   - Two-band subgroup effective XS range and monotonicity (C60)
 *   - SPH factor positivity and clamping bounds (C61)
 *)

From Stdlib Require Import Reals Lra.

Open Scope R_scope.

(* - definitions section                                                    - *)

(* Exact Carlvik (1967) escape cross section for Dancoff c, chord l, xs sf. *)
Definition carlvik_sigma_e (c l sf : R) : R :=
  ((1 - c) * (sf * l + 6)) / (l * (sf * l + 4 + 2 * c)).

(* Two-band subgroup effective cross section with weight p in (0, 1). *)
Definition subgroup_eff_2 (p s1 s2 s0 : R) : R :=
  let w1 := p / (s1 + s0) in
  let w2 := (1 - p) / (s2 + s0) in
  (w1 * s1 + w2 * s2) / (w1 + w2).

(* Clamping a real value into [lo, hi]. *)
Definition clamp_r (lo hi x : R) : R :=
  if Rlt_dec x lo then lo
  else if Rlt_dec hi x then hi
  else x.

(* - headline theorems section                                              - *)

(* C59: Carlvik escape XS is strictly positive and bounded by 1.5*(1-c)/l. *)
Theorem carlvik_sigma_e_bounds :
  forall c l sf : R,
    0 <= c -> c < 1 ->
    0 < l ->
    0 <= sf ->
    (1 - c) / l < carlvik_sigma_e c l sf /\
    carlvik_sigma_e c l sf <= (3 / 2) * (1 - c) / l.
Proof.
  intros c l sf Hc0 Hc1 Hl Hsf.
  unfold carlvik_sigma_e.
  set (x := sf * l).
  assert (Hx : 0 <= x) by (unfold x; nra).
  assert (Hl_nz : l <> 0) by lra.
  assert (Hd_pos : 0 < x + 4 + 2 * c) by lra.
  assert (Hd_nz : x + 4 + 2 * c <> 0) by lra.
  assert (Hden : 0 < l * (x + 4 + 2 * c)) by nra.
  split.
  - apply Rmult_lt_reg_r with (r := l * (x + 4 + 2 * c)); [exact Hden |].
    field_simplify; nra.
  - apply Rmult_le_reg_r with (r := l * (x + 4 + 2 * c)); [exact Hden |].
    field_simplify; nra.
Qed.

(* C60: Two-band subgroup effective XS lies in [s1, s2] for s1 <= s2. *)
Theorem subgroup_eff_2_bounds :
  forall p s1 s2 s0 : R,
    0 < p -> p < 1 ->
    0 <= s1 -> s1 <= s2 ->
    0 < s0 ->
    s1 <= subgroup_eff_2 p s1 s2 s0 /\
    subgroup_eff_2 p s1 s2 s0 <= s2.
Proof.
  intros p s1 s2 s0 Hp0 Hp1 Hs1 Hs12 Hs0.
  unfold subgroup_eff_2.
  assert (Hd1 : 0 < s1 + s0) by lra.
  assert (Hd2 : 0 < s2 + s0) by lra.
  assert (Hw1 : 0 < p / (s1 + s0)) by (apply Rdiv_lt_0_compat; lra).
  assert (Hw2 : 0 < (1 - p) / (s2 + s0)) by (apply Rdiv_lt_0_compat; lra).
  assert (Hdw : 0 < p / (s1 + s0) + (1 - p) / (s2 + s0)) by lra.
  split.
  - apply Rmult_le_reg_r with (r := p / (s1 + s0) + (1 - p) / (s2 + s0));
      [exact Hdw |].
    unfold Rdiv.
    rewrite Rmult_assoc, Rinv_l, Rmult_1_r by lra.
    nra.
  - apply Rmult_le_reg_r with (r := p / (s1 + s0) + (1 - p) / (s2 + s0));
      [exact Hdw |].
    unfold Rdiv.
    rewrite Rmult_assoc, Rinv_l, Rmult_1_r by lra.
    nra.
Qed.

(* C60: Two-band subgroup effective XS is monotone in background s0. *)
Theorem subgroup_eff_2_monotone_s0 :
  forall p s1 s2 s0a s0b : R,
    0 < p -> p < 1 ->
    0 <= s1 -> s1 <= s2 ->
    0 < s0a -> s0a <= s0b ->
    subgroup_eff_2 p s1 s2 s0a <= subgroup_eff_2 p s1 s2 s0b.
Proof.
  intros p s1 s2 s0a s0b Hp0 Hp1 Hs1 Hs12 Ha Hab.
  assert (Hda1 : s1 + s0a <> 0) by lra.
  assert (Hda2 : s2 + s0a <> 0) by lra.
  assert (Hdb1 : s1 + s0b <> 0) by lra.
  assert (Hdb2 : s2 + s0b <> 0) by lra.
  assert (Hpa : 0 < p * (s2 + s0a) + (1 - p) * (s1 + s0a)) by nra.
  assert (Hpb : 0 < p * (s2 + s0b) + (1 - p) * (s1 + s0b)) by nra.
  assert (Hpa_nz : p * (s2 + s0a) + (1 - p) * (s1 + s0a) <> 0) by lra.
  assert (Hpb_nz : p * (s2 + s0b) + (1 - p) * (s1 + s0b) <> 0) by lra.
  assert (Hwa_nz : p / (s1 + s0a) + (1 - p) / (s2 + s0a) <> 0).
  { apply Rgt_not_eq.
    apply Rplus_lt_0_compat; apply Rdiv_lt_0_compat; lra. }
  assert (Hwb_nz : p / (s1 + s0b) + (1 - p) / (s2 + s0b) <> 0).
  { apply Rgt_not_eq.
    apply Rplus_lt_0_compat; apply Rdiv_lt_0_compat; lra. }
  assert (Hdiff :
    subgroup_eff_2 p s1 s2 s0b - subgroup_eff_2 p s1 s2 s0a =
    (p * (1 - p) * (s2 - s1) * (s2 - s1) * (s0b - s0a)) /
    ((p * (s2 + s0a) + (1 - p) * (s1 + s0a)) *
     (p * (s2 + s0b) + (1 - p) * (s1 + s0b)))).
  { unfold subgroup_eff_2. field. repeat split; assumption. }
  assert (Hnum : 0 <= p * (1 - p) * (s2 - s1) * (s2 - s1) * (s0b - s0a)).
  { replace (p * (1 - p) * (s2 - s1) * (s2 - s1) * (s0b - s0a))
      with (p * (1 - p) * ((s2 - s1) * (s2 - s1)) * (s0b - s0a)) by ring.
    repeat apply Rmult_le_pos; nra. }
  assert (Hden_pos :
    0 < (p * (s2 + s0a) + (1 - p) * (s1 + s0a)) *
        (p * (s2 + s0b) + (1 - p) * (s1 + s0b))) by nra.
  assert (Hfrac :
    0 <= (p * (1 - p) * (s2 - s1) * (s2 - s1) * (s0b - s0a)) /
         ((p * (s2 + s0a) + (1 - p) * (s1 + s0a)) *
          (p * (s2 + s0b) + (1 - p) * (s1 + s0b)))).
  { unfold Rdiv.
    apply Rmult_le_pos; [exact Hnum |].
    apply Rlt_le, Rinv_0_lt_compat, Hden_pos. }
  lra.
Qed.

(* C61: Clamping preserves positivity and [lo, hi] bounds. *)
Theorem sph_clamp_bounds_pos :
  forall lo hi x : R,
    0 < lo -> lo <= hi ->
    0 < clamp_r lo hi x /\
    lo <= clamp_r lo hi x /\
    clamp_r lo hi x <= hi.
Proof.
  intros lo hi x Hlo Hlh.
  unfold clamp_r.
  destruct (Rlt_dec x lo) as [Hxl | Hxl]; [lra |].
  destruct (Rlt_dec hi x) as [Hhx | Hhx]; lra.
Qed.
