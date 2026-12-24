(* SPDX-License-Identifier: MIT *)
(* AtomeNuclear -- Rocq Layer 1 Proofs: L1_6_Stall
 *
 * Models stall-aware stopping rules in
 * `crates/atome-nuclear-kernel/src/stall.rs` (C32).
 *
 * Proves progress-record monotonicity, exact overflow-free fallback latency,
 * soundness of the radial pin Picard stopping rule against tolerance/shrinking/
 * floor checks, and non-negativity of the TDMA round-off floor.
 *)

From Stdlib Require Import Utf8 Reals Lia Lra.

Open Scope R_scope.

(* - definitions section                                                    - *)

(* Updated CMFD progress-record cycle after a single iteration. *)
Definition progress_best_cycle (best cycle : nat) (renewed : bool) : nat :=
  if renewed then cycle else best.

(* Overflow-free no-progress fallback predicate matching `cycle - best >= window`. *)
Definition no_progress (cycle best window : nat) : bool :=
  Nat.leb window (cycle - best).

(* Declarative model of `picard_stop_below` on valid real inputs. *)
Definition picard_stop_prop (max_diff prev_diff tol floor : R) : Prop :=
  (0 <= max_diff ∧ 0 < tol) ∧
  (max_diff < tol ∨ (0 <= floor ∧ max_diff <= floor ∧ prev_diff <= max_diff)).

(* TDMA round-off floor model returning 0 for non-positive peak temperature. *)
Definition picard_round_off_floor (n_shells : nat) (t_max eps : R) : R :=
  if Rle_dec t_max 0 then 0 else 8 * INR n_shells * eps * t_max.

(* - theorems section                                                       - *)

(* Headline: the recorded best cycle never exceeds the current cycle. *)
Theorem progress_best_cycle_le :
  ∀ best cycle renewed,
    (best <= cycle)%nat →
    (progress_best_cycle best cycle renewed <= cycle)%nat.
Proof.
  intros best cycle renewed Hle.
  unfold progress_best_cycle.
  destruct renewed; lia.
Qed.

(* Headline: `no_progress` triggers iff `window` cycles elapsed since `best`. *)
Theorem no_progress_latency_exact :
  ∀ best cycle window,
    (best <= cycle)%nat →
    (no_progress cycle best window = true ↔ (best + window <= cycle)%nat).
Proof.
  intros best cycle window Hle.
  unfold no_progress.
  rewrite Nat.leb_le.
  lia.
Qed.

(* Headline: `picard_stop_prop` accepts below `tol`, never stops shrinking
 * iterates above `tol`, and never stops above `floor` when `max_diff >= tol`. *)
Theorem picard_stop_below_sound :
  ∀ max_diff prev_diff tol floor,
    0 <= max_diff →
    0 < tol →
    0 <= floor →
    (max_diff < tol → picard_stop_prop max_diff prev_diff tol floor) ∧
    (tol <= max_diff → max_diff < prev_diff →
      ¬ picard_stop_prop max_diff prev_diff tol floor) ∧
    (tol <= max_diff → floor < max_diff →
      ¬ picard_stop_prop max_diff prev_diff tol floor).
Proof.
  intros max_diff prev_diff tol floor Hmd Htol Hfl.
  unfold picard_stop_prop.
  repeat split.
  - exact Hmd.
  - exact Htol.
  - left. exact H.
  - intros Hge Hsh [_ [Hlt | [_ [_ Hprev]]]]; lra.
  - intros Hge Hgt [_ [Hlt | [_ [Hle _]]]]; lra.
Qed.

(* Headline: the Picard round-off floor is always non-negative for `eps >= 0`. *)
Theorem picard_round_off_floor_nonneg :
  ∀ n_shells t_max eps,
    0 <= eps →
    0 <= picard_round_off_floor n_shells t_max eps.
Proof.
  intros n_shells t_max eps Heps.
  unfold picard_round_off_floor.
  destruct (Rle_dec t_max 0) as [_ | Hpos].
  - lra.
  - apply Rnot_le_lt in Hpos.
    assert (Hn : 0 <= INR n_shells) by apply pos_INR.
    apply Rmult_le_pos;
      [apply Rmult_le_pos; [apply Rmult_le_pos; [lra | exact Hn] | exact Heps] | lra].
Qed.
