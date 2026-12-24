(* SPDX-License-Identifier: MIT *)
(* AtomeNuclear -- Rocq Layer 1 Proofs: L1_5_Damping
 *
 * Models the odCMFD prolongation damping ladder in
 * `crates/atome-nuclear-kernel/src/damping.rs` (C28).
 *
 * Proves admissibility bounds `level in {0, 1, 2, 3}`, restoration of full
 * prolongation after three calm cycles, exact equivalence with the floating-
 * point halve/double rule, and exact IEEE-754 binary64 representability of
 * every relaxation factor `omega = 2^-level`.
 *)

From Stdlib Require Import Utf8 Reals ZArith Lia Lra.
From Flocq Require Import Core.Core.

Open Scope R_scope.

(* - definitions section                                                    - *)

(* Next damping level after a spike (deepen, cap 3) or calm cycle (lift, floor 0). *)
Definition damping_level_next (level : nat) (spike : bool) : nat :=
  if spike then
    if Nat.ltb level 3%nat then S level else 3%nat
  else
    match level with
    | 0%nat => 0%nat
    | S k => k
    end.

(* Level transition after one calm (spike-free) cycle. *)
Definition calm_step (level : nat) : nat :=
  damping_level_next level false.

(* Relaxation factor `omega = 2^-level` for admissible levels `0..=3`. *)
Definition damping_omega (level : nat) : R :=
  match level with
  | 0%nat => 1
  | 1%nat => / 2
  | 2%nat => / 4
  | _ => / 8
  end.

(* - theorems section                                                       - *)

(* Headline: the damping ladder always remains inside `0..=3`. *)
Theorem damping_level_next_bounds :
  ∀ level spike,
    (level <= 3)%nat →
    (damping_level_next level spike <= 3)%nat.
Proof.
  intros level spike Hlev.
  unfold damping_level_next.
  destruct spike.
  - destruct (Nat.ltb level 3) eqn:Hlt.
    + apply Nat.ltb_lt in Hlt. lia.
    + lia.
  - destruct level; lia.
Qed.

(* Headline: three calm cycles from any admissible level restore `level = 0`. *)
Theorem damping_calm_3_restores_zero :
  ∀ level,
    (level <= 3)%nat →
    calm_step (calm_step (calm_step level)) = 0%nat.
Proof.
  intros level Hlev.
  do 4 (destruct level as [| level]; [reflexivity |]).
  lia.
Qed.

(* Headline: the discrete ladder matches `max(w/2, 1/8)` and `min(2w, 1)` exactly,
 * and `omega = 1` holds iff `level = 0`. *)
Theorem damping_omega_step_exact :
  ∀ level,
    (level <= 3)%nat →
    damping_omega (damping_level_next level true) =
      Rmax (damping_omega level * (/ 2)) (/ 8) ∧
    damping_omega (damping_level_next level false) =
      Rmin (damping_omega level * 2) 1 ∧
    (damping_omega level = 1 ↔ level = 0%nat).
Proof.
  intros level Hlev.
  destruct level as [| [| [| [| k]]]].
  - simpl. split; [rewrite Rmax_left; lra |].
    split; [rewrite Rmin_right; lra |].
    split; intros _; reflexivity.
  - simpl. split; [rewrite Rmax_left; lra |].
    split; [rewrite Rmin_left; lra |].
    split; [lra | discriminate].
  - simpl. split; [rewrite Rmax_left; lra |].
    split; [rewrite Rmin_left; lra |].
    split; [lra | discriminate].
  - simpl. split; [rewrite Rmax_right; lra |].
    split; [rewrite Rmin_left; lra |].
    split; [lra | discriminate].
  - lia.
Qed.

(* Headline: every relaxation factor `omega = 2^-level` is exact in binary64. *)
Theorem damping_omega_b64_exact :
  ∀ level,
    generic_format radix2 (FLT_exp (-1074) 53) (damping_omega level).
Proof.
  intro level.
  destruct level as [| [| [| k]]]; simpl.
  - replace 1 with (bpow radix2 0) by reflexivity.
    apply generic_format_bpow. unfold FLT_exp. lia.
  - replace (/ 2) with (bpow radix2 (-1)) by (simpl; lra).
    apply generic_format_bpow. unfold FLT_exp. lia.
  - replace (/ 4) with (bpow radix2 (-2)) by (simpl; lra).
    apply generic_format_bpow. unfold FLT_exp. lia.
  - replace (/ 8) with (bpow radix2 (-3)) by (simpl; lra).
    apply generic_format_bpow. unfold FLT_exp. lia.
Qed.
