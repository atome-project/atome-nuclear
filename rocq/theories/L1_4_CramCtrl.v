(* SPDX-License-Identifier: MIT *)
(* AtomeNuclear -- Rocq Layer 1 Proofs: L1_4_CramCtrl
 *
 * Models the CRAM substep controller and pole-pair schedule in
 * `crates/atome-nuclear-kernel/src/cram_ctrl.rs` (C10).
 *
 * Proves exact complex-pole pair counts for orders K in {14, 16}, positivity of
 * the total triangular-solve count, strict positivity of each substep `dt / m`,
 * and exact macro-step reconstruction `m * (dt / m) = dt` over R.
 *)

From Stdlib Require Import Utf8 Reals Lra Lia.

Open Scope R_scope.

(* - definitions section                                                    - *)

(* Maps CRAM approximation order `K in {14, 16}` to complex-pole pair count. *)
Definition cram_half_order (order : nat) : option nat :=
  match order with
  | 14%nat => Some 7%nat
  | 16%nat => Some 8%nat
  | _ => None
  end.

(* Total triangular solves executed across `m_sub` substeps and `half_order` poles. *)
Definition cram_total_solves (half_order m_sub : nat) : nat :=
  (m_sub * half_order)%nat.

(* Real substep length `h = dt / m_sub`. *)
Definition cram_substep (dt : R) (m_sub : nat) : R :=
  dt / INR m_sub.

(* - theorems section                                                       - *)

(* Headline: `cram_half_order` returns 7 for 14, 8 for 16, and None otherwise. *)
Theorem cram_half_order_spec :
  ∀ order,
    match cram_half_order order with
    | Some h => (order = 14%nat ∧ h = 7%nat) ∨ (order = 16%nat ∧ h = 8%nat)
    | None => order <> 14%nat ∧ order <> 16%nat
    end.
Proof.
  intro order.
  destruct (Nat.eq_dec order 14%nat) as [-> | H14].
  - simpl. left. split; reflexivity.
  - destruct (Nat.eq_dec order 16%nat) as [-> | H16].
    + simpl. right. split; reflexivity.
    + unfold cram_half_order.
      do 17 (destruct order as [| order]; [try (split; congruence); exfalso; lia |]).
      split; lia.
Qed.

(* Headline: positive pole-pair and substep counts imply at least one solve. *)
Theorem cram_total_solves_pos :
  ∀ half_order m_sub,
    (1 <= half_order)%nat →
    (1 <= m_sub)%nat →
    (1 <= cram_total_solves half_order m_sub)%nat.
Proof.
  intros half_order m_sub Hhalf Hm.
  unfold cram_total_solves.
  nia.
Qed.

(* Headline: `dt > 0` and `m_sub >= 1` imply strictly positive substep `h > 0`. *)
Theorem cram_substep_pos :
  ∀ dt m_sub,
    0 < dt →
    (1 <= m_sub)%nat →
    0 < cram_substep dt m_sub.
Proof.
  intros dt m_sub Hdt Hm.
  unfold cram_substep.
  apply Rdiv_lt_0_compat.
  - exact Hdt.
  - apply lt_0_INR. lia.
Qed.

(* Headline: `m_sub` substeps reconstruct the macro-step `dt` identically in R. *)
Theorem cram_substep_reconstruct :
  ∀ dt m_sub,
    0 < dt →
    (1 <= m_sub)%nat →
    INR m_sub * cram_substep dt m_sub = dt.
Proof.
  intros dt m_sub _ Hm.
  unfold cram_substep.
  assert (Hnz : INR m_sub <> 0) by (apply not_0_INR; lia).
  field. exact Hnz.
Qed.
