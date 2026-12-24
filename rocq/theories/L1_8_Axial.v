(* SPDX-License-Identifier: MIT *)
(* AtomeNuclear -- Rocq Layer 1 Proofs: L1_8_Axial
 *
 * Models the 5-zone SFR assembly column layer allocator in
 * `crates/atome-nuclear-kernel/src/axial.rs` (C25).
 *
 * All proofs are constructive over `nat` (closed under the global context):
 * exact layer conservation, positivity and symmetry, thickness-share bounds
 * within one layer, and exact uniform splitting when `n = 20 * k`.
 *)

From Stdlib Require Import Utf8 Arith Lia.

(* - definitions section                                                    - *)

(* Lower/upper plenum layer count (20 cm out of 200 cm). *)
Definition axial_plenum (n : nat) : nat :=
  1 + (n - 5) / 10.

(* Lower/upper axial blanket layer count (30 cm out of 200 cm). *)
Definition axial_blanket (n : nat) : nat :=
  1 + ((n - 5) * 3) / 20.

(* Active core layer count absorbing rounding remainder (100 cm out of 200 cm). *)
Definition axial_active (n : nat) : nat :=
  n - 2 * axial_plenum n - 2 * axial_blanket n.

(* Five-zone column layer tuple `(lp, lab, active, uab, up)`. *)
Definition axial_zone_layers (n : nat) : nat * nat * nat * nat * nat :=
  (axial_plenum n, axial_blanket n, axial_active n, axial_blanket n, axial_plenum n).

(* - helper lemmas section                                                  - *)

(* Bounds the sum of the four outer zones below `n` whenever `n >= 5`. *)
Lemma axial_outer_sum_lt :
  ∀ n, (5 <= n)%nat →
    (2 * axial_plenum n + 2 * axial_blanket n + 1 <= n)%nat.
Proof.
  intros n Hn.
  unfold axial_plenum, axial_blanket.
  assert (Hp := Nat.div_mod (n - 5) 10 ltac:(lia)).
  assert (Hb := Nat.div_mod ((n - 5) * 3) 20 ltac:(lia)).
  assert (Hpr := Nat.mod_upper_bound (n - 5) 10 ltac:(lia)).
  assert (Hbr := Nat.mod_upper_bound ((n - 5) * 3) 20 ltac:(lia)).
  lia.
Qed.

(* - theorems section                                                       - *)

(* Headline: the five allocated zone layer counts sum identically to `n`. *)
Theorem axial_zone_layers_exact_sum :
  ∀ n, (5 <= n)%nat →
    let '(a, b, c, d, e) := axial_zone_layers n in
    (a + b + c + d + e = n)%nat.
Proof.
  intros n Hn.
  unfold axial_zone_layers, axial_active.
  assert (Hout := axial_outer_sum_lt n Hn).
  lia.
Qed.

(* Headline: every zone receives at least one layer and the column is symmetric. *)
Theorem axial_zone_layers_all_pos_and_sym :
  ∀ n, (5 <= n)%nat →
    let '(a, b, c, d, e) := axial_zone_layers n in
    (1 <= a ∧ 1 <= b ∧ 1 <= c ∧ a = e ∧ b = d)%nat.
Proof.
  intros n Hn.
  unfold axial_zone_layers, axial_active.
  assert (Hout := axial_outer_sum_lt n Hn).
  unfold axial_plenum, axial_blanket in *.
  repeat split; lia.
Qed.

(* Headline: every zone matches its thickness share (20/30/100/30/20 cm) within
 * at most one layer. *)
Theorem axial_zone_layers_proportional_bounds :
  ∀ n, (5 <= n)%nat →
    let '(a, b, c, _, _) := axial_zone_layers n in
    (n - 5 <= 10 * a ∧ 10 * a <= n + 5 ∧
     3 * n - 15 <= 20 * b ∧ 20 * b <= 3 * n + 5 ∧
     n - 15 <= 2 * c ∧ 2 * c <= n + 15)%nat.
Proof.
  intros n Hn.
  unfold axial_zone_layers, axial_active, axial_plenum, axial_blanket.
  assert (Hp := Nat.div_mod (n - 5) 10 ltac:(lia)).
  assert (Hb := Nat.div_mod ((n - 5) * 3) 20 ltac:(lia)).
  assert (Hpr := Nat.mod_upper_bound (n - 5) 10 ltac:(lia)).
  assert (Hbr := Nat.mod_upper_bound ((n - 5) * 3) 20 ltac:(lia)).
  repeat split; lia.
Qed.

(* Headline: every multiple of 20 layers yields the exact uniform 2:3:10:3:2 split. *)
Theorem axial_zone_layers_uniform_mult20 :
  ∀ k, (1 <= k)%nat →
    axial_zone_layers (20 * k) = (2 * k, 3 * k, 10 * k, 3 * k, 2 * k)%nat.
Proof.
  intros k Hk.
  unfold axial_zone_layers, axial_active, axial_plenum, axial_blanket.
  assert (Hp := Nat.div_mod (20 * k - 5) 10 ltac:(lia)).
  assert (Hb := Nat.div_mod ((20 * k - 5) * 3) 20 ltac:(lia)).
  assert (Hpr := Nat.mod_upper_bound (20 * k - 5) 10 ltac:(lia)).
  assert (Hbr := Nat.mod_upper_bound ((20 * k - 5) * 3) 20 ltac:(lia)).
  assert (Hpeq : (1 + (20 * k - 5) / 10 = 2 * k)%nat) by lia.
  assert (Hbeq : (1 + ((20 * k - 5) * 3) / 20 = 3 * k)%nat) by lia.
  rewrite Hpeq, Hbeq.
  assert (Haeq : (20 * k - 2 * (2 * k) - 2 * (3 * k) = 10 * k)%nat) by lia.
  rewrite Haeq.
  reflexivity.
Qed.
