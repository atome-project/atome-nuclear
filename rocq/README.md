# `atome-nuclear/rocq/` — Layer 1 Machine-Checked Proofs (`AtomeNuclear`)

Out-of-tree **Dune** (`3.25.0`, `dune-project` language `3.21` / `rocq 0.11`) Rocq `9.3.1` + Flocq `4.2.2` + Interval `4.11.5` development for **`12` nuclear Layer 1 theory modules**: **`63/63` audited headline theorems**, **`95` total `Qed.`** (including internal helper lemmas), **`0 Admitted`**, and **`10/10` switch-locked opam packages**.

## Provisioning the Pinned Opam Switch

By default, all Atome repositories share the single `atome-rocq` `opam` switch locked to `rocq/atome-rocq.opam.switch` (`10` tracked packages: `rocq-core 9.3.1`, `rocq-runtime 9.3.1`, `rocq-prover meta.1`, `rocq-stdlib 9.2.0`, `coq-flocq 4.2.2`, `coq-interval 4.11.5`, `coq-coquelicot 3.4.5`, `rocq-mathcomp-ssreflect 2.6.0`, `rocq-bignums 9.0.0+rocq9.2`, `dune 3.25.0`). Override with `ROCQ_SWITCH=<name>` if using a separate switch.

```bash
opam switch create atome-rocq ocaml-base-compiler.5.3.0
opam repo add --all-switches --set-default coq-released https://rocq-prover.org/opam/released
opam switch import --switch=atome-rocq rocq/atome-rocq.opam.switch
```

## Build & Audit Commands (from repo root)

```bash
ROCQ_SWITCH=atome-rocq make rocq           # Out-of-tree Dune build under rocq/_build/
ROCQ_SWITCH=atome-rocq make check-rocq-switch  # Verify 10/10 opam packages match switch lock
./scripts/check_rocq_style.sh              # Check SPDX, 80-col banners, ASCII <=/>=, no stray artifacts
make check-axioms-strict                   # Zero Admitted/admit./Abort./Axiom/Parameter/Conjecture
ROCQ_SWITCH=atome-rocq make check-assumptions  # Print Assumptions audit across all 63/63 headline theorems
make check-bridge-map                      # Verify doc/BRIDGE-MAP.md bijection against 63/63 theorems
make export-mox-k-check                    # Verify MoxKCoeffs.v SHA-256 against Carbajo (2001) generator
make rocq-clean                            # Remove rocq/_build/ and stray artifacts
```

## Modules

| File | Domain & Linked Rust Kernel | Headline Theorems | Total `Qed.` |
| :--- | :--- | :---: | :---: |
| `theories/MoxKCoeffs.v` | Generated Carbajo (2001) 64x10 IEEE-754 dyadic Chebyshev table (`scripts/export_mox_k/`, SHA-256 verified) | `2` | `2` |
| `theories/L1_1a_ChebyshevBase.v` | Analytic Carbajo (2001) MOX `k(T)` model, Chebyshev/Clenshaw algebra, trig bounds, and deg-9 Lipschitz (`closures.rs`) | `2` | `13` |
| `theories/L1_1b_ChebyshevBounds.v` | Dyadic decoding, unconditional `binary64` forward error, 64-panel `coq-interval` enclosure, and `<= 1e-8 K` bound (`closures.rs`) | `8` | `17` |
| `theories/L1_2_ZaiCodec.v` | Constructive `ZAI = 10000*Z + 10*A + M` bijection and LFP key disjointness (`zai.rs`, contract `C1`) | `6` | `7` |
| `theories/L1_3_Bateman.v` | Bateman density non-negativity clamping, exact conservation, and `binary64` representability (`bateman.rs`, contract `C9`) | `8` | `9` |
| `theories/L1_4_CramCtrl.v` | CRAM-14/16 pole-pair count, solve positivity, substep positivity, and macro-step reconstruction (`cram_ctrl.rs`, contract `C10`) | `4` | `4` |
| `theories/L1_5_Damping.v` | odCMFD prolongation damping ladder bounds, 3-calm-cycle restoration, and exact `binary64` weights (`damping.rs`, contract `C28`) | `4` | `4` |
| `theories/L1_6_Stall.v` | CMFD progress-record monotonicity, fallback latency, and pin-Picard stop/floor soundness (`stall.rs`, contract `C32`) | `4` | `4` |
| `theories/L1_7_PcqmCtrl.v` | PCQM denominator/step bounds, halving termination, BDF-2 consistency, and quadratic exactness (`pcqm_ctrl.rs`, contract `C14`) | `6` | `7` |
| `theories/L1_8_Axial.v` | Constructive 5-zone SFR axial layer conservation, symmetry, thickness shares, and `20*k` uniformity (`axial.rs`, contract `C25`) | `4` | `5` |
| `theories/L1_9_WaterSaltEos.v` | Multi-coolant EOS positivity/monotonicity (subcooled water, helium, `FLiBe`, `NaF-ZrF4`, liquid lead), ADF ratio bounds, and critical-boron bisection termination (`coolant_eos.rs`, `m20_contracts.rs`, contracts `C50`–`C52`) | `10` | `11` |
| `theories/L1_10_MocBurnup.v` | Cyclic MOC ray spacing, segment attenuation & angular flux positivity, assembly shuffle bijection, and cooling-decay nucleon conservation (`moc_rays.rs`, `multicycle.rs`, contracts `C53`–`C56`) | `5` | `12` |
| **Total (`12` modules)** | | **`63`** | **`95`** |

## Further Reading

- Verification layer architecture: [`doc/PROOF-LAYERS.md`](../doc/PROOF-LAYERS.md)
- Machine-checked theorem-to-code bridge map: [`doc/BRIDGE-MAP.md`](../doc/BRIDGE-MAP.md)
