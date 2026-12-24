(* SPDX-License-Identifier: MIT *)
(* AtomeNuclear -- Rocq Layer 1 Proofs: L1_2_ZaiCodec
 *
 * Constructive binary-integer (Z) specification of the canonical nuclide codec
 * in `crates/atome-nuclear-kernel/src/zai.rs` (C1):
 *   ZAI = 10000 * Z + 10 * A + M
 *
 * Proves upper bounds, roundtrip bijectivity in both directions, injectivity
 * on valid IUPAC triples, and disjointness from reserved lumped fission
 * product (LFP) keys in [9_900_000, 9_909_999].
 *
 * Using binary `Z` avoids unary Peano stack blowup on large decimal constants
 * while matching the exact integer arithmetic checked by Creusot.
 *)

From Stdlib Require Import Utf8 ZArith Lia.

Open Scope Z_scope.

(* - constants section                                                      - *)

(* Maximum supported IUPAC atomic number `Z`. *)
Definition Z_MAX : Z := 118.

(* Maximum supported mass number `A`. *)
Definition A_MAX : Z := 300.

(* Maximum supported isomeric state digit `M`. *)
Definition M_MAX : Z := 9.

(* Upper bound on valid encoded physical `(Z, A, M)` keys (`1_183_009`). *)
Definition MAX_PHYSICAL_ZAI : Z := Z_MAX * 10000 + A_MAX * 10 + M_MAX.

(* Inclusive range reserved for lumped fission product (`LFP`) pseudo-nuclides. *)
Definition LFP_MIN : Z := 9900000.
Definition LFP_MAX : Z := 9909999.

(* - definitions section                                                    - *)

(* Predicate characterizing valid IUPAC nuclide triples `(Z, A, M)`. *)
Definition valid_nuclide (z a m : Z) : Prop :=
  0 <= z <= Z_MAX ∧ 0 <= a <= A_MAX ∧ 0 <= m <= M_MAX.

(* Predicate characterizing valid encoded physical `ZAI` keys (note the explicit
 * middle-field check rejecting invalid mass numbers `A in 301..=999`). *)
Definition valid_physical_zai (zai : Z) : Prop :=
  0 <= zai <= MAX_PHYSICAL_ZAI ∧ (zai mod 10000) / 10 <= A_MAX.

(* Predicate identifying reserved lumped fission product keys. *)
Definition is_lfp_zai (zai : Z) : Prop :=
  LFP_MIN <= zai <= LFP_MAX.

(* Encodes `(Z, A, M)` into the packed decimal key `10000*Z + 10*A + M`. *)
Definition zai_encode (z a m : Z) : Z :=
  z * 10000 + a * 10 + m.

(* Decodes a packed decimal key back into `(Z, A, M)` by Euclidean division. *)
Definition zai_decode (zai : Z) : Z * Z * Z :=
  (zai / 10000, (zai mod 10000) / 10, zai mod 10).

(* - lemmas section                                                         - *)

(* Helper lemma recovering each decimal digit field via Euclidean div/mod. *)
Lemma zai_div_mod_encode :
  ∀ z a m,
    0 <= z →
    0 <= a <= A_MAX →
    0 <= m <= M_MAX →
    zai_encode z a m / 10000 = z ∧
    (zai_encode z a m mod 10000) / 10 = a ∧
    zai_encode z a m mod 10 = m.
Proof.
  intros z a m Hz Ha Hm.
  unfold zai_encode, A_MAX, M_MAX in *.
  assert (Hsmall : 0 <= a * 10 + m < 10000) by lia.
  assert (Hrew : z * 10000 + a * 10 + m = (a * 10 + m) + z * 10000) by lia.
  repeat split.
  - rewrite Hrew.
    rewrite Z.div_add by lia.
    rewrite (Z.div_small (a * 10 + m) 10000 Hsmall).
    lia.
  - rewrite Hrew.
    rewrite Z.mod_add by lia.
    rewrite (Z.mod_small (a * 10 + m) 10000 Hsmall).
    assert (Hrew2 : a * 10 + m = m + a * 10) by lia.
    rewrite Hrew2.
    rewrite Z.div_add by lia.
    rewrite (Z.div_small m 10) by lia.
    lia.
  - assert (Hrew3 : z * 10000 + a * 10 + m = m + (z * 1000 + a) * 10) by lia.
    rewrite Hrew3.
    rewrite Z.mod_add by lia.
    rewrite (Z.mod_small m 10) by lia.
    reflexivity.
Qed.

(* - theorems section                                                       - *)

(* Headline: every valid triple encodes into `[0, MAX_PHYSICAL_ZAI]`. *)
Theorem zai_encode_bounds :
  ∀ z a m,
    valid_nuclide z a m →
    0 <= zai_encode z a m <= MAX_PHYSICAL_ZAI.
Proof.
  intros z a m [Hz [Ha Hm]].
  unfold zai_encode, MAX_PHYSICAL_ZAI, Z_MAX, A_MAX, M_MAX in *.
  lia.
Qed.

(* Headline: encoding preserves `valid_physical_zai` (incl. `A <= 300`). *)
Theorem zai_encode_valid_physical :
  ∀ z a m,
    valid_nuclide z a m →
    valid_physical_zai (zai_encode z a m).
Proof.
  intros z a m Hval.
  unfold valid_physical_zai.
  split.
  - apply zai_encode_bounds. exact Hval.
  - destruct Hval as [Hz [Ha Hm]].
    destruct (zai_div_mod_encode z a m (proj1 Hz) Ha Hm) as [_ [Hmid _]].
    rewrite Hmid. exact (proj2 Ha).
Qed.

(* Headline (left inverse): decoding an encoded valid triple recovers `(Z, A, M)`. *)
Theorem zai_decode_encode_roundtrip :
  ∀ z a m,
    valid_nuclide z a m →
    zai_decode (zai_encode z a m) = (z, a, m).
Proof.
  intros z a m [Hz [Ha Hm]].
  destruct (zai_div_mod_encode z a m (proj1 Hz) Ha Hm) as [Hz' [Ha' Hm']].
  unfold zai_decode.
  rewrite Hz', Ha', Hm'.
  reflexivity.
Qed.

(* Headline (right inverse): every valid physical key decodes to a valid triple
 * whose re-encoding reproduces the original key. *)
Theorem zai_encode_decode_roundtrip :
  ∀ zai,
    valid_physical_zai zai →
    let '(z, a, m) := zai_decode zai in
    valid_nuclide z a m ∧ zai_encode z a m = zai.
Proof.
  intros zai [Hrange Hmid].
  unfold zai_decode, valid_nuclide, zai_encode, MAX_PHYSICAL_ZAI, Z_MAX, A_MAX, M_MAX in *.
  assert (Hdm1 : zai = 10000 * (zai / 10000) + zai mod 10000)
    by (apply Z.div_mod; lia).
  assert (Hdm2 : zai mod 10000 = 10 * ((zai mod 10000) / 10) + (zai mod 10000) mod 10)
    by (apply Z.div_mod; lia).
  assert (Hmod10k : 0 <= zai mod 10000 < 10000)
    by (apply Z.mod_pos_bound; lia).
  assert (Hmod_eq : (zai mod 10000) mod 10 = zai mod 10).
  { replace 10000 with (1000 * 10) by lia.
    assert (H1 : zai = zai mod (1000 * 10) + (zai / (1000 * 10)) * (1000 * 10))
      by (pose proof (Z.div_mod zai (1000 * 10) ltac:(lia)); lia).
    rewrite H1 at 2.
    replace (zai mod (1000 * 10) + zai / (1000 * 10) * (1000 * 10))
      with (zai mod (1000 * 10) + (zai / (1000 * 10) * 1000) * 10) by lia.
    rewrite Z.mod_add by lia.
    reflexivity. }
  assert (Hz_pos : 0 <= zai / 10000) by (apply Z.div_pos; lia).
  (* `118 * 10000 < 1_183_009 < 119 * 10000`, so strict upper bound `< 119` yields `<= 118`. *)
  assert (Hz_le : zai / 10000 <= 118).
  { assert (zai / 10000 < 119) by (apply Z.div_lt_upper_bound; lia). lia. }
  assert (Ha_pos : 0 <= (zai mod 10000) / 10) by (apply Z.div_pos; lia).
  assert (Hm_bound : 0 <= zai mod 10 < 10) by (apply Z.mod_pos_bound; lia).
  split.
  - repeat split; lia.
  - lia.
Qed.

(* Headline: distinct valid IUPAC triples never collide on the same `ZAI` key. *)
Theorem zai_encode_injective :
  ∀ z1 a1 m1 z2 a2 m2,
    valid_nuclide z1 a1 m1 →
    valid_nuclide z2 a2 m2 →
    zai_encode z1 a1 m1 = zai_encode z2 a2 m2 →
    z1 = z2 ∧ a1 = a2 ∧ m1 = m2.
Proof.
  intros z1 a1 m1 z2 a2 m2 H1 H2 Heq.
  assert (Hdec : zai_decode (zai_encode z1 a1 m1) = zai_decode (zai_encode z2 a2 m2))
    by (rewrite Heq; reflexivity).
  rewrite (zai_decode_encode_roundtrip z1 a1 m1 H1) in Hdec.
  rewrite (zai_decode_encode_roundtrip z2 a2 m2 H2) in Hdec.
  inversion Hdec.
  auto.
Qed.

(* Headline: physical IUPAC keys and reserved LFP keys are strictly disjoint. *)
Theorem zai_physical_lfp_disjoint :
  ∀ zai,
    valid_physical_zai zai →
    ¬ is_lfp_zai zai.
Proof.
  intros zai [Hle _] [Hlfp _].
  unfold MAX_PHYSICAL_ZAI, Z_MAX, A_MAX, M_MAX, LFP_MIN in *.
  lia.
Qed.
