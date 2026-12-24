(* SPDX-License-Identifier: MIT *)
(* AtomeNuclear -- Rocq Layer 1 Proofs: L1_3_Bateman
 *
 * Models post-CRAM nuclide density non-negativity clamping in
 * `crates/atome-nuclear-kernel/src/bateman.rs` (C9).
 *
 * Proves entrywise non-negativity, exact clamped-loss accounting, idempotence,
 * vector sum conservation, monotonicity bound, and exact IEEE-754 binary64
 * representability preservation under Flocq `FLT_exp (-1074) 53`.
 *)

From Stdlib Require Import Utf8 Reals ZArith Lra List.
From Flocq Require Import Core.Core.

Import ListNotations.
Open Scope R_scope.

(* - definitions section                                                    - *)

(* Clamps negative floating-point noise `x < 0` to `0`, keeping `x >= 0`. *)
Definition clamp_nonneg (x : R) : R :=
  if Rle_dec 0 x then x else 0.

(* Non-negative magnitude removed when clamping `x` (`-x` if `x < 0`, else `0`). *)
Definition clamp_loss (x : R) : R :=
  if Rle_dec 0 x then 0 else -x.

(* Sum of all entries in a real-valued nuclide density vector. *)
Fixpoint list_sum_R (xs : list R) : R :=
  match xs with
  | [] => 0
  | x :: rest => x + list_sum_R rest
  end.

(* - elementwise theorems section                                           - *)

(* Headline: clamped densities are always non-negative (`N_k >= 0`). *)
Theorem clamp_nonneg_ge_zero :
  ∀ x, 0 <= clamp_nonneg x.
Proof.
  intro x. unfold clamp_nonneg.
  destruct (Rle_dec 0 x); lra.
Qed.

(* Headline: removed negative magnitude is always non-negative. *)
Theorem clamp_loss_ge_zero :
  ∀ x, 0 <= clamp_loss x.
Proof.
  intro x. unfold clamp_loss.
  destruct (Rle_dec 0 x); lra.
Qed.

(* Headline: exact entrywise accounting `clamp_nonneg x - clamp_loss x = x`. *)
Theorem clamp_exact_accounting :
  ∀ x, clamp_nonneg x - clamp_loss x = x.
Proof.
  intro x. unfold clamp_nonneg, clamp_loss.
  destruct (Rle_dec 0 x); lra.
Qed.

(* Headline: clamping twice equals clamping once. *)
Theorem clamp_idempotent :
  ∀ x, clamp_nonneg (clamp_nonneg x) = clamp_nonneg x.
Proof.
  intro x. unfold clamp_nonneg.
  destruct (Rle_dec 0 x) as [Hpos | Hneg].
  - destruct (Rle_dec 0 x); [reflexivity | contradiction].
  - destruct (Rle_dec 0 0); [reflexivity | lra].
Qed.

(* - vector conservation section                                            - *)

(* Headline: mapping `clamp_nonneg` over any vector yields all entries `>= 0`. *)
Theorem clamp_list_all_nonneg :
  ∀ xs, Forall (λ y, 0 <= y) (map clamp_nonneg xs).
Proof.
  induction xs as [| x rest IH]; simpl.
  - constructor.
  - constructor; [apply clamp_nonneg_ge_zero | exact IH].
Qed.

(* Headline: exact vector conservation `sum(clamp) - sum(loss) = sum(x)`. *)
Theorem clamp_list_exact_conservation :
  ∀ xs,
    list_sum_R (map clamp_nonneg xs) - list_sum_R (map clamp_loss xs) =
    list_sum_R xs.
Proof.
  induction xs as [| x rest IH]; simpl.
  - lra.
  - assert (H := clamp_exact_accounting x).
    lra.
Qed.

(* Helper lemma: total clamped negative magnitude across a vector is `>= 0`. *)
Lemma list_sum_R_loss_nonneg :
  ∀ xs, 0 <= list_sum_R (map clamp_loss xs).
Proof.
  induction xs as [| x rest IH]; simpl.
  - lra.
  - assert (H := clamp_loss_ge_zero x).
    lra.
Qed.

(* Headline: clamping can never decrease the total summed density. *)
Theorem clamp_list_sum_monotone_bound :
  ∀ xs, list_sum_R xs <= list_sum_R (map clamp_nonneg xs).
Proof.
  intro xs.
  assert (Hcons := clamp_list_exact_conservation xs).
  assert (Hloss := list_sum_R_loss_nonneg xs).
  lra.
Qed.

(* - binary64 exactness section                                             - *)

(* Headline: clamping introduces zero rounding error on IEEE-754 `binary64`
 * values because both `x` and `0` are exact in `FLT_exp (-1074) 53`. *)
Theorem clamp_nonneg_f64_exact :
  ∀ x,
    generic_format radix2 (FLT_exp (-1074) 53) x →
    generic_format radix2 (FLT_exp (-1074) 53) (clamp_nonneg x).
Proof.
  intros x Hfmt. unfold clamp_nonneg.
  destruct (Rle_dec 0 x).
  - exact Hfmt.
  - apply generic_format_0.
Qed.
