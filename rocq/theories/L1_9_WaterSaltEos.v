(* SPDX-License-Identifier: MIT *)
(* AtomeNuclear -- Rocq Layer 1 Proofs: L1_9_WaterSaltEos
 *
 * Models coolant equations of state and core feedback/discontinuity bounds:
 *   - Subcooled liquid water density positivity and enthalpy strict monotonicity
 *     on `[273.15, 623.15] K`
 *   - Helium ideal/real-gas density positivity
 *   - FLiBe (`2413.0 - 0.488 * T`) and NaF-ZrF4 (`3650.0 - 0.88 * T`) molten
 *     salt density positivity and strict temperature decrease
 *   - Arrhenius molten-salt viscosity positivity
 *   - OECD/NEA liquid lead density (`11441.0 - 1.2795 * T`) positivity and
 *     strict temperature decrease on `[600.6, 1500.0] K`
 *   - Assembly discontinuity factor (ADF) ratio bounds and identity (C51)
 *   - Critical soluble boron bisection termination and bracket preservation (C52)
 *)

From Stdlib Require Import Unicode.Utf8 Reals ZArith Lra Lia.

Open Scope R_scope.

(* - definitions section                                                    - *)

(* Subcooled liquid-water correlation validity range `[273.15, 623.15] K`. *)
Definition water_t_min : R := 27315 / 100.
Definition water_t_max : R := 62315 / 100.

(* Quadratic subcooled liquid-water density correlation `[kg/m^3]`. *)
Definition water_subcooled_density (T : R) : R :=
  let dT := T - water_t_min in
  1000 - (1 / 4) * dT - (28 / 10000) * dT * dT.

(* Quadratic subcooled liquid-water specific enthalpy correlation `[J/kg]`. *)
Definition water_subcooled_enthalpy (T : R) : R :=
  let dT := T - water_t_min in
  4184 * dT + (3 / 2) * dT * dT.

(* Real-gas helium density `[kg/m^3]`. *)
Definition helium_ideal_density (P T Z R_He : R) : R :=
  P / (Z * R_He * T).

(* FLiBe molten-salt linear density `[kg/m^3]` on `[732, 1400] K`. *)
Definition salt_flibe_density (T : R) : R :=
  2413 - (488 / 1000) * T.

(* NaF-ZrF4 molten-salt linear density `[kg/m^3]` on `[773, 1300] K`. *)
Definition salt_nafzrf4_density (T : R) : R :=
  3650 - (88 / 100) * T.

(* Arrhenius molten-salt dynamic viscosity `[Pa*s]`. *)
Definition salt_arrhenius_viscosity (A B T : R) : R :=
  A * exp (B / T).

(* OECD/NEA liquid lead linear density `[kg/m^3]` on `[600.6, 1500] K`. *)
Definition lead_density (T : R) : R :=
  11441 - (12795 / 10000) * T.

(* Midpoint of a soluble-boron search bracket `[lo, hi]`. *)
Definition boron_midpoint (lo hi : R) : R :=
  (lo + hi) / 2.

(* - helper lemmas section                                                  - *)

(* Elementary exponential dominance: `INR k < 2 ^ k` for every `k : nat`. *)
Lemma inr_lt_two_pow :
  ∀ k : nat, INR k < 2 ^ k.
Proof.
  induction k as [| k IH].
  - simpl. lra.
  - destruct k as [| k'].
    + simpl. lra.
    + rewrite S_INR. change (2 ^ S (S k')) with (2 * 2 ^ S k').
      assert (Hge : 1 <= INR (S k')) by (rewrite S_INR; pose proof (pos_INR k'); lra).
      lra.
Qed.

(* - water and helium theorems section                                      - *)

(* Headline: subcooled liquid-water density stays strictly positive on
 * `[273.15, 623.15] K`. *)
Theorem water_subcooled_density_pos :
  ∀ T : R,
    water_t_min <= T →
    T <= water_t_max →
    0 < water_subcooled_density T.
Proof.
  intros T Hlo Hhi.
  unfold water_subcooled_density, water_t_min, water_t_max in *.
  nra.
Qed.

(* Headline: subcooled liquid-water specific enthalpy is strictly increasing
 * on `[273.15, 623.15] K`. *)
Theorem water_enthalpy_strictly_increasing :
  ∀ T1 T2 : R,
    water_t_min <= T1 →
    T1 < T2 →
    T2 <= water_t_max →
    water_subcooled_enthalpy T1 < water_subcooled_enthalpy T2.
Proof.
  intros T1 T2 Hlo Hlt Hhi.
  unfold water_subcooled_enthalpy, water_t_min, water_t_max in *.
  nra.
Qed.

(* Headline: helium density `P / (Z * R_He * T)` is strictly positive for
 * strictly positive pressure, temperature, compressibility, and gas constant. *)
Theorem helium_ideal_density_pos :
  ∀ P T Z R_He : R,
    0 < P →
    0 < T →
    0 < Z →
    0 < R_He →
    0 < helium_ideal_density P T Z R_He.
Proof.
  intros P T Z R_He HP HT HZ HR.
  unfold helium_ideal_density.
  apply Rdiv_lt_0_compat; [exact HP |].
  apply Rmult_lt_0_compat; [| exact HT].
  apply Rmult_lt_0_compat; assumption.
Qed.

(* - molten salt and lead theorems section                                  - *)

(* Headline: FLiBe density is strictly positive on `[732, 1400] K` and
 * strictly decreasing with temperature. *)
Theorem salt_flibe_density_pos_and_decreasing :
  (∀ T : R, 732 <= T → T <= 1400 → 0 < salt_flibe_density T) ∧
  (∀ T1 T2 : R, T1 < T2 → salt_flibe_density T2 < salt_flibe_density T1).
Proof.
  unfold salt_flibe_density.
  split.
  - intros T Hlo Hhi. lra.
  - intros T1 T2 Hlt. lra.
Qed.

(* Headline: NaF-ZrF4 density is strictly positive on `[773, 1300] K` and
 * strictly decreasing with temperature. *)
Theorem salt_nafzrf4_density_pos_and_decreasing :
  (∀ T : R, 773 <= T → T <= 1300 → 0 < salt_nafzrf4_density T) ∧
  (∀ T1 T2 : R, T1 < T2 → salt_nafzrf4_density T2 < salt_nafzrf4_density T1).
Proof.
  unfold salt_nafzrf4_density.
  split.
  - intros T Hlo Hhi. lra.
  - intros T1 T2 Hlt. lra.
Qed.

(* Headline: Arrhenius molten-salt viscosity `A * exp (B / T)` is strictly
 * positive whenever `A > 0` and `T > 0`. *)
Theorem salt_arrhenius_viscosity_pos :
  ∀ A B T : R,
    0 < A →
    0 < T →
    0 < salt_arrhenius_viscosity A B T.
Proof.
  intros A B T HA _.
  unfold salt_arrhenius_viscosity.
  apply Rmult_lt_0_compat; [exact HA | apply exp_pos].
Qed.

(* Headline: OECD/NEA liquid lead density is strictly positive on
 * `[600.6, 1500] K` and strictly decreasing with temperature. *)
Theorem lead_density_pos_and_decreasing :
  (∀ T : R, 6006 / 10 <= T → T <= 1500 → 0 < lead_density T) ∧
  (∀ T1 T2 : R, T1 < T2 → lead_density T2 < lead_density T1).
Proof.
  unfold lead_density.
  split.
  - intros T Hlo Hhi. lra.
  - intros T1 T2 Hlt. lra.
Qed.

(* - adf and boron theorems section                                         - *)

(* Headline (C51): assembly discontinuity factor ratios remain bounded in
 * `[f_min / f_max, f_max / f_min]` and reduce to `1` at unit ADFs. *)
Theorem adf_ratio_bounds_and_identity :
  ∀ f_min fL fR f_max : R,
    0 < f_min →
    f_min <= fL →
    fL <= f_max →
    f_min <= fR →
    fR <= f_max →
    f_min / f_max <= fL / fR ∧
    fL / fR <= f_max / f_min ∧
    (fL = 1 ∧ fR = 1 → fL / fR = 1).
Proof.
  intros f_min fL fR f_max Hfmin HfL_lo HfL_hi HfR_lo HfR_hi.
  assert (HfR_pos : 0 < fR) by lra.
  assert (Hfmax_pos : 0 < f_max) by lra.
  repeat split.
  - apply Rmult_le_reg_r with (r := f_max * fR).
    + apply Rmult_lt_0_compat; assumption.
    + replace (f_min / f_max * (f_max * fR)) with (f_min * fR) by (field; lra).
      replace (fL / fR * (f_max * fR)) with (fL * f_max) by (field; lra).
      nra.
  - apply Rmult_le_reg_r with (r := f_min * fR).
    + apply Rmult_lt_0_compat; assumption.
    + replace (fL / fR * (f_min * fR)) with (fL * f_min) by (field; lra).
      replace (f_max / f_min * (f_min * fR)) with (f_max * fR) by (field; lra).
      nra.
  - intros [-> ->].
    field.
Qed.

(* Headline (C52): bisection midpoint updates preserve bracket containment
 * inside `[0, cb_max]` and halve the bracket width. *)
Theorem boron_bracket_midpoint_preserves :
  ∀ lo hi cb_max : R,
    0 <= lo →
    lo < hi →
    hi <= cb_max →
    let mid := boron_midpoint lo hi in
    lo < mid ∧
    mid < hi ∧
    0 <= lo ∧ mid <= cb_max ∧
    0 <= mid ∧ hi <= cb_max ∧
    mid - lo = (hi - lo) / 2 ∧
    hi - mid = (hi - lo) / 2.
Proof.
  intros lo hi cb_max Hlo Hlt Hhi.
  simpl. unfold boron_midpoint.
  repeat split; lra.
Qed.

(* Headline (C52): repeated halving of any valid soluble-boron bracket
 * `[lo, hi] ⊆ [0, cb_max]` terminates strictly below any tolerance `tol > 0`. *)
Theorem boron_bracket_halving_terminates :
  ∀ lo hi cb_max tol : R,
    0 <= lo →
    lo < hi →
    hi <= cb_max →
    0 < tol →
    ∃ k : nat, (hi - lo) * (/ 2) ^ k < tol.
Proof.
  intros lo hi cb_max tol _ Hlt _ Htol.
  set (w := hi - lo).
  assert (Hw_pos : 0 < w) by (unfold w; lra).
  set (q := w / tol).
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
  { assert (Hdom := inr_lt_two_pow k).
    rewrite Hk_eq in Hdom. unfold z in Hdom. lra. }
  assert (Hpow_pos : 0 < 2 ^ k) by (apply pow_lt; lra).
  assert (Hprod : w < tol * 2 ^ k).
  { unfold q in Hpow_gt.
    apply Rmult_lt_compat_r with (r := tol) in Hpow_gt; [| exact Htol].
    assert (Heq : w / tol * tol = w) by (field; lra).
    lra. }
  rewrite pow_inv.
  apply Rmult_lt_compat_r with (r := / (2 ^ k)) in Hprod;
    [| apply Rinv_0_lt_compat; exact Hpow_pos].
  assert (Heq2 : tol * 2 ^ k * / (2 ^ k) = tol) by (field; lra).
  lra.
Qed.
