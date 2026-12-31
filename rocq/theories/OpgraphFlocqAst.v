(* SPDX-License-Identifier: MIT *)
(* GENERATED FILE -- do not edit by hand. *)
(* Source : opgraph live ExprDag mirrors (export_opgraph_flocq) *)
(* SHA256 (canonical ExprDag sexprs): 013814e2df7730c07b8b1f497ab3eb389ef57ee17dcdae1aaf4d2514cdb3c4d2 *)
(* Regenerate via: cargo run --manifest-path opgraph/Cargo.toml --bin export_opgraph_flocq *)

From Stdlib Require Import Reals ZArith Lra Lia List String Ratan Rpower.
From Flocq Require Import Core.Core Core.Defs IEEE754.BinarySingleNaN IEEE754.Binary IEEE754.Bits.

Import ListNotations.
Open Scope Z_scope.

(* - ast syntax section                                                     - *)

Inductive op_expr : Type :=
  | EVar : string -> op_expr
  | EConst : Z -> Z -> op_expr
  | EAdd : op_expr -> op_expr -> op_expr
  | ESub : op_expr -> op_expr -> op_expr
  | EMul : op_expr -> op_expr -> op_expr
  | EDiv : op_expr -> op_expr -> op_expr
  | ENeg : op_expr -> op_expr
  | EFma : op_expr -> op_expr -> op_expr -> op_expr
  | EAbs : op_expr -> op_expr
  | ESqrt : op_expr -> op_expr
  | EMax : op_expr -> op_expr -> op_expr
  | EMin : op_expr -> op_expr -> op_expr
  | EExp : op_expr -> op_expr
  | EPow : op_expr -> op_expr -> op_expr
  | EAtan : op_expr -> op_expr
  | ELdexp : op_expr -> Z -> op_expr.

(* - semantics section                                                      - *)

Fixpoint eval_real (env : string -> R) (e : op_expr) : R :=
  match e with
  | EVar s => env s
  | EConst m k => F2R (Float radix2 m k)
  | EAdd a b => (eval_real env a + eval_real env b)%R
  | ESub a b => (eval_real env a - eval_real env b)%R
  | EMul a b => (eval_real env a * eval_real env b)%R
  | EDiv a b => (eval_real env a / eval_real env b)%R
  | ENeg a => (- eval_real env a)%R
  | EFma a b c => (eval_real env a * eval_real env b + eval_real env c)%R
  | EAbs a => Rabs (eval_real env a)
  | ESqrt a => sqrt (eval_real env a)
  | EMax a b => Rmax (eval_real env a) (eval_real env b)
  | EMin a b => Rmin (eval_real env a) (eval_real env b)
  | EExp a => exp (eval_real env a)
  | EPow a b => Rpower (eval_real env a) (eval_real env b)
  | EAtan a => atan (eval_real env a)
  | ELdexp a k => (eval_real env a * bpow radix2 k)%R
  end.

Definition is_dyadic_binary64 (m k : Z) : Prop :=
  generic_format radix2 (FLT_exp (-1074) 53) (F2R (Float radix2 m k)) /\
  Z.abs m < 2 ^ 53 /\
  -1074 <= k <= 971.

Definition rnd64 (x : R) : R :=
  round radix2 (FLT_exp (-1074) 53) ZnearestE x.

(* Real-valued IEEE-754 binary64 rounding semantics matching Layer 1
   `round radix2 (FLT_exp (-1074) 53) ZnearestE`. Preserves single-rounding
   `EFma` (`rnd64 (a * b + c)`) versus unfused `EAdd (EMul a b) c`
   (`rnd64 (rnd64 (a * b) + c)`). *)
Fixpoint eval_rnd (env : string -> R) (e : op_expr) : R :=
  match e with
  | EVar s => env s
  | EConst m k => F2R (Float radix2 m k)
  | EAdd a b => rnd64 (eval_rnd env a + eval_rnd env b)%R
  | ESub a b => rnd64 (eval_rnd env a - eval_rnd env b)%R
  | EMul a b => rnd64 (eval_rnd env a * eval_rnd env b)%R
  | EDiv a b => rnd64 (eval_rnd env a / eval_rnd env b)%R
  | ENeg a => (- eval_rnd env a)%R
  | EFma a b c =>
      rnd64 (eval_rnd env a * eval_rnd env b + eval_rnd env c)%R
  | EAbs a => Rabs (eval_rnd env a)
  | ESqrt a => rnd64 (sqrt (eval_rnd env a))
  | EMax a b => Rmax (eval_rnd env a) (eval_rnd env b)
  | EMin a b => Rmin (eval_rnd env a) (eval_rnd env b)
  | EExp a => rnd64 (exp (eval_rnd env a))
  | EPow a b => rnd64 (Rpower (eval_rnd env a) (eval_rnd env b))
  | EAtan a => rnd64 (atan (eval_rnd env a))
  | ELdexp a k => rnd64 (eval_rnd env a * bpow radix2 k)%R
  end.

Fixpoint op_expr_consts_binary64 (e : op_expr) : Prop :=
  match e with
  | EVar _ => True
  | EConst m k => is_dyadic_binary64 m k
  | EAdd a b | ESub a b | EMul a b | EDiv a b
  | EMax a b | EMin a b | EPow a b =>
      op_expr_consts_binary64 a /\ op_expr_consts_binary64 b
  | EFma a b c =>
      op_expr_consts_binary64 a /\
      op_expr_consts_binary64 b /\
      op_expr_consts_binary64 c
  | ENeg a | EAbs a | ESqrt a | EExp a | EAtan a | ELdexp a _ =>
      op_expr_consts_binary64 a
  end.

#[local] Definition b64_prec_gt_0 : (0 < 53)%Z := eq_refl.
#[local] Definition b64_prec_lt_emax : (53 < 1024)%Z := eq_refl.

Definition b64_default_nan : binary64 := proj1_sig default_nan_pl64.

Definition b64_const (m k : Z) : binary64 :=
  binary_normalize 53 1024 b64_prec_gt_0 b64_prec_lt_emax mode_NE m k false.

(* IEEE-754 binary64 evaluation under round-to-nearest-even for the core
   algebraic subset (Bplus, Bminus, Bmult, Bdiv, Bfma, Bopp, Babs, Bsqrt). *)
Fixpoint eval_b64 (env : string -> binary64) (e : op_expr) : binary64 :=
  match e with
  | EVar s => env s
  | EConst m k => b64_const m k
  | EAdd a b => b64_plus mode_NE (eval_b64 env a) (eval_b64 env b)
  | ESub a b => b64_minus mode_NE (eval_b64 env a) (eval_b64 env b)
  | EMul a b => b64_mult mode_NE (eval_b64 env a) (eval_b64 env b)
  | EDiv a b => b64_div mode_NE (eval_b64 env a) (eval_b64 env b)
  | ENeg a => b64_opp (eval_b64 env a)
  | EFma a b c =>
      b64_fma mode_NE (eval_b64 env a) (eval_b64 env b) (eval_b64 env c)
  | EAbs a => b64_abs (eval_b64 env a)
  | ESqrt a => b64_sqrt mode_NE (eval_b64 env a)
  | ELdexp a k => b64_mult mode_NE (eval_b64 env a) (b64_const 1 k)
  | EMax _ _ | EMin _ _ | EExp _ | EPow _ _ | EAtan _ => b64_default_nan
  end.

(* - exported kernel asts section                                           - *)

(* sp3_vec_axpy_f64_mirror (1 lane: alpha, x0, y0) *)
Definition ast_sp3_vec_axpy : op_expr :=
  EAdd (EVar "y0"%string) (EMul (EVar "alpha"%string) (EVar "x0"%string)).

(* subchannel_clad_k_mirror (316Ti clad thermal conductivity) *)
Definition ast_subchannel_clad_k : op_expr :=
  EAdd (EConst 5206161169240293 (-49)) (EMul (EConst 4528099209343391 (-58)) (EVar "t_k"%string)).

(* subchannel_mox_k_fast_mirror (fresh MOX, x=0.02, p=0.05, bu=0) *)
Definition ast_subchannel_mox_k_fast : op_expr :=
  let n0 := EConst 7205759403792794 (-57) in
  let n1 := EConst 4503599627370496 (-52) in
  let n2 := EVar "t_k"%string in
  let n3 := EDiv n1 n2 in
  let n4 := EConst 5764607523034235 (-58) in
  EMul (EAdd (EDiv (EConst 5214718008532297 (-52)) (EAdd (EAdd (EMul (EConst 6417629469002957 (-51)) n4) (EConst 5044031582654956 (-57))) (EMul (EAdd (EMul (EConst (-6594711006351165) (-63)) n4) (EConst 5275768805080932 (-64))) n2))) (EMul (EMul (EMul (EConst 7678853120000000 (-15)) (EExp (EMul (EConst (-8988507557068800) (-39)) n3))) (EMul n3 n3)) (EDiv n1 (ESqrt n2)))) (EDiv (ESub n1 n0) (EAdd n1 (EMul (EConst 4503599627370496 (-51)) n0))).

(* moc_sweep_ray_batch_f64_mirror (1-ray 1-seg psi_out, tau > 0) *)
Definition ast_moc_sweep_psi_out : op_expr :=
  let n0 := EVar "psi_in"%string in
  ESub n0 (EMul (ESub n0 (EVar "q_bar"%string)) (ESub (EConst 4503599627370496 (-52)) (EExp (ENeg (EMul (EMul (EVar "sig_t"%string) (EVar "seg_len"%string)) (EVar "inv_sin_theta"%string)))))).

(* moc_sweep_ray_batch_f64_mirror (1-ray 1-seg seg_flux_delta, tau > 0) *)
Definition ast_moc_sweep_flux_delta : op_expr :=
  let n0 := EVar "sig_t"%string in
  EDiv (EMul (EMul (ESub (EVar "psi_in"%string) (EVar "q_bar"%string)) (ESub (EConst 4503599627370496 (-52)) (EExp (ENeg (EMul (EMul n0 (EVar "seg_len"%string)) (EVar "inv_sin_theta"%string)))))) (EVar "ray_w"%string)) n0.

(* cmfd_fission_mirror (1-cell 2-group fission step, y[0]) *)
Definition ast_cmfd_fission : op_expr :=
  let n0 := EConst 4503599627370496 (-51) in
  EMul (EVar "emit0"%string) (EMul (EAdd (EAdd (EConst 0 0) (EMul (EVar "prod0"%string) (ESub (EVar "x0"%string) (EMul n0 (EVar "x1"%string))))) (EMul (EVar "prod1"%string) (ESub (EVar "x2"%string) (EMul n0 (EVar "x3"%string))))) (EVar "vol"%string)).

Definition all_opgraph_asts : list op_expr :=
  [ast_sp3_vec_axpy; ast_subchannel_clad_k; ast_subchannel_mox_k_fast; ast_moc_sweep_psi_out; ast_moc_sweep_flux_delta; ast_cmfd_fission].

(* - theorems section                                                       - *)

Lemma is_dyadic_binary64_intro :
  forall m k : Z,
    Z.abs m < 2 ^ 53 ->
    -1074 <= k <= 971 ->
    is_dyadic_binary64 m k.
Proof.
  intros m k Hm Hk.
  unfold is_dyadic_binary64.
  split; [| split; [exact Hm | exact Hk]].
  apply generic_format_FLT.
  apply (FLT_spec _ _ _ _ (Float radix2 m k)).
  - reflexivity.
  - simpl. exact Hm.
  - simpl. lia.
Qed.

Theorem opgraph_flocq_ast_count :
  List.length all_opgraph_asts = 6%nat.
Proof.
  reflexivity.
Qed.

Theorem opgraph_all_consts_binary64_format :
  Forall op_expr_consts_binary64 all_opgraph_asts.
Proof.
  unfold all_opgraph_asts,
    ast_sp3_vec_axpy,
    ast_subchannel_clad_k,
    ast_subchannel_mox_k_fast,
    ast_moc_sweep_psi_out,
    ast_moc_sweep_flux_delta,
    ast_cmfd_fission.
  simpl.
  repeat (exact I || (apply is_dyadic_binary64_intro; lia) || split || constructor).
Qed.

Theorem opgraph_sp3_axpy_real_eq :
  forall env,
    eval_real env ast_sp3_vec_axpy =
    (env "y0"%string + env "alpha"%string * env "x0"%string)%R.
Proof.
  intro env.
  reflexivity.
Qed.

Theorem opgraph_clad_k_real_pos :
  forall env,
    (27315 / 100 <= env "t_k"%string)%R ->
    (0 < eval_real env ast_subchannel_clad_k)%R.
Proof.
  intros env Ht.
  unfold eval_real, ast_subchannel_clad_k, F2R.
  simpl.
  lra.
Qed.

Theorem opgraph_sp3_axpy_rnd_format :
  forall env,
    generic_format radix2 (FLT_exp (-1074) 53)
      (eval_rnd env ast_sp3_vec_axpy).
Proof.
  intro env.
  unfold eval_rnd, ast_sp3_vec_axpy, rnd64.
  apply generic_format_round.
  - apply FLT_exp_valid. exact eq_refl.
  - apply valid_rnd_N.
Qed.

Theorem opgraph_clad_k_rnd_format :
  forall env,
    generic_format radix2 (FLT_exp (-1074) 53)
      (eval_rnd env ast_subchannel_clad_k).
Proof.
  intro env.
  unfold eval_rnd, ast_subchannel_clad_k, rnd64.
  apply generic_format_round.
  - apply FLT_exp_valid. exact eq_refl.
  - apply valid_rnd_N.
Qed.
