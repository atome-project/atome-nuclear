# `atome-nuclear/rocq/` — Layer 1 Machine-Checked Proofs (`AtomeNuclear`)

Out-of-tree **Dune** (`3.21` / `rocq 0.11`) Rocq `9.3.1` + Flocq `4.2.2` + Interval `4.11.5` build for the `9` nuclear Layer 1 theory modules (`48` audited headline theorems, **`72` total `Qed.`** including internal helper lemmas, `0 Admitted`).

## Provisioning the Pinned Opam Switch

By default, all Atome repositories share the single `atome-rocq` `opam` switch locked to the identical `atome-rocq.opam.switch` manifest (avoiding duplicate multi-GB switches and CI caches). If you need a separate switch, override `ROCQ_SWITCH=<name>`.

```bash
opam switch create atome-rocq ocaml-base-compiler.5.3.0
opam repo add --all-switches --set-default coq-released https://rocq-prover.org/opam/released
opam switch import --switch=atome-rocq rocq/atome-rocq.opam.switch
```

## Build & Audit Commands (from repo root)

```bash
make rocq                 # Out-of-tree Dune build under rocq/_build/
make check-rocq-switch    # Verify opam versions match rocq/atome-rocq.opam.switch
make check-axioms-strict  # Zero Admitted/admit./Abort./Axiom/Parameter/Conjecture
make check-assumptions    # Print Assumptions audit across 48 headline theorems (300s timeout)
make export-mox-k-check   # Verify MoxKCoeffs.v SHA-256 against Carbajo (2001) generator
make rocq-clean           # Remove rocq/_build/ and stray artifacts
```

## Modules

| File | Domain | Headline Theorems | Total `Qed.` |
| :--- | :--- | :---: | :---: |
| `theories/MoxKCoeffs.v` | Generated Carbajo (2001) 64×10 IEEE-754 dyadic table (`scripts/export_mox_k/`) | `2` | `2` |
| `theories/L1_1_ChebyshevClosures.v` | Degree-9 Chebyshev MOX `k(T)` `binary64` forward error & `<= 1e-8 K` bound | `10` | `30` |
| `theories/L1_2_ZaiCodec.v` | Canonical `ZAI = 10000*Z + 10*A + M` bijection & LFP disjointness (`zai.rs`, `C1`) | `6` | `7` |
| `theories/L1_3_Bateman.v` | Bateman density non-negativity clamping, conservation & `binary64` exactness (`bateman.rs`, `C9`) | `8` | `9` |
| `theories/L1_4_CramCtrl.v` | CRAM pole-pair count, solve positivity, substep positivity & reconstruction (`cram_ctrl.rs`, `C10`) | `4` | `4` |
| `theories/L1_5_Damping.v` | odCMFD damping ladder bounds, 3-calm restoration & exact `binary64` weights (`damping.rs`, `C28`) | `4` | `4` |
| `theories/L1_6_Stall.v` | Progress-record monotonicity, fallback latency & Picard stop soundness (`stall.rs`, `C32`) | `4` | `4` |
| `theories/L1_7_PcqmCtrl.v` | PCQM denominator/bounds, halving termination, BDF-2 consistency & quadratic exactness (`pcqm_ctrl.rs`, `C14`) | `6` | `7` |
| `theories/L1_8_Axial.v` | Constructive 5-zone SFR axial split conservation, symmetry, shares & `20*k` uniformity (`axial.rs`, `C25`) | `4` | `5` |
| **Total** | | **`48`** | **`72`** |
