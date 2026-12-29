# ChemScope study results

**The continue gate was not applied.**

- **Protocol:** [study-protocol.md](study-protocol.md), revision 1, frozen 2026-10-03 22:21 UTC (`results/chemscope-pilot-v1/evaluation-freeze-v1.json`).
- **Runs:** `results/chemscope-pilot-v1/evaluation-r1-hashseed-{0,1,2,3}`.
- **Execution:** sampled ideal local simulation, with no noise model and no quantum hardware. Every number below comes from those saved records.

## Decision

The frozen rule (protocol, *Continue gate*) says: "any failed planned row at an evaluation geometry disables the gate".

- Every replicate has two failed planned rows at an evaluation geometry, so the gate is **not applied**, and no continue or pivot claim is made from this evaluation.
- A complete primary setting does not restore the gate, and neither do successful replays.
- The failed rows stay in the denominators below.

| Replicate (`PYTHONHASHSEED`) | Planned rows | Completed | Failed | H4 correctness gate | Run status | Elapsed |
| --- | --- | --- | --- | --- | --- | --- |
| 0 (primary) | 1,103 | 1,101 | 2 | passed | `completed_with_failures` | 870 s |
| 1 | 1,103 | 1,101 | 2 | passed | `completed_with_failures` | 857 s |
| 2 | 1,103 | 1,101 | 2 | passed | `completed_with_failures` | 865 s |
| 3 | 1,103 | 1,101 | 2 | passed | `completed_with_failures` | 865 s |

The completed rows are 1,087 H₆ evaluation rows and 14 H₄ correctness-gate rows. The four replicates are repeated *preparations* of the same three held-out H₆ geometries under different hash seeds. They are not new, independent problem instances.

## The failed rows

The same two rows fail in every replicate. Both are H₆ at r = 2.2 Å, `uniform_valid`, per-spin cap 8, failing with `sqd_dense_disagreement`.

| Seed | Draws | Recorded \|E_SQD − E_dense\| (Ha) | Recorded `energy` | Inferred E_SQD (Ha) | Separate solver rerun |
| --- | --- | --- | --- | --- | --- |
| 210 | 512 | 5.80854e-3 | `null` | −2.353489228777 | −2.353489228777 (difference 0.0) |
| 220 | 2048 | 5.92763e-4 | `null` | −2.404530128414 | −2.404530128414 (difference 0.0) |

**How the SQD energy is obtained.**

- The SQD energy of a failed row is not recorded.
- The value shown is inferred as `dense_energy + sqd_dense_agreement`. That is valid because the dense value is the minimum eigenvalue of the same projected matrix.
- A separate call to the frozen solver reproduces the inferred value exactly.

**Mechanism: alpha–beta exchange parity.**

- **The symmetry.** ChemScope uses one string list for both spins. The selected determinant space is therefore closed under exchanging the alpha and beta strings, which maps the coefficient matrix C to Cᵀ.
  - The spin-free Hamiltonian commutes with this exchange.
  - So the projected Hamiltonian splits exactly into an exchange-even block (C = Cᵀ) and an exchange-odd block (C = −Cᵀ).
- **Which spin states were checked.** The diagnosis inspected the eight lowest eigenstates of the exact 400-dimensional sector of H₆ at 2.2 Å. Their computed ⟨S²⟩ values agree with integer-spin eigenvalues within numerical precision:
  - the even block holds S = 0 (the ground state, −2.8243417 Ha) and S = 2;
  - the odd block holds S = 1 (first excitation at −2.8182091 Ha, 6.1 mHa above the ground state).

  These eight states are consistent with Cᵀ = (−1)^S C in this coefficient convention. This check does not classify all 400 eigenstates or establish that arbitrary vectors in a degenerate eigenspace have pure total spin.
- **Truncated vectors are not pure spin states.** In each 64-determinant subspace (8 strings × 8 strings), exchange parity is still exact, but ⟨S²⟩ is fractional: 2.027 and 2.0001 for the lowest (odd) states, and 0.425 and 1.178 for the lowest even states. Calling them singlets or triplets would be wrong; "exchange-even" and "exchange-odd" are the accurate labels.
- **What went wrong in these two rows.** The lowest projected state is exchange-odd. The frozen solver (`qiskit_addon_sqd.fermion.solve_sci`, PySCF Davidson) starts from the closed-shell Hartree–Fock determinant (α = β = `000111`), which is exchange-even, and preserves parity. It returned the lowest even eigenvalue (6.7e-12 Ha from the dense even-block minimum). The independent dense check found the lower odd minimum, and the protocol correctly marked the rows failed.
- **The other rows.** In all 1,087 completed H₆ rows of every replicate, the lowest projected state is exchange-even. This was recalculated from the archived Hamiltonians with the NumPy solver in `app/numpy_projector/`.

## Reproducibility checks

- **Saved-artifact replays.** `scripts/verify_pilot.py` was run on the complete original runs without `--refit`, using each run's own source snapshot. All four runs were verified. Each replay covers 4 instances, 8 probability vectors, 183 draw streams and 1,101 completed rows, with a worst energy difference of 0.0 Ha.
  - **Coverage limit:** the verifier skips failed rows, and a replay is not new evidence.
- **The failed rows, checked separately.** In all four replicates, each failed row's selection follows from its saved draws, and solving it again reproduces the recorded disagreement.
- **What this repository contains.** The JSON records of the four runs are included. The larger binary files (circuits, probability vectors, raw draws and source snapshots) are left out. Internal review notes were removed from the freeze record and the run manifests. All settings, timings, hashes and results are as recorded.
- **Source hashes.** The hashes in the freeze record describe the source files at the time of the run. The files were later moved, and some paths and wording were changed, so not every hash matches this repository.

## Descriptive results at the primary setting (k = 6, S = 2,048)

These are descriptive only: the gate is not applied.

- The circuit source samples a UCC circuit whose 27 parameters were fitted classically against the archived Hamiltonian, in about 280 s per H₆ geometry.
- Its "samples" are local ideal-simulation draws from that circuit.
- Differences are mean absolute errors against the fixed-particle-sector minimum, in Ha.
- Circuit-versus-uniform intervals use the frozen adjusted percentiles (0.83/99.17); CISD intervals are descriptive 95%.

Replicate 0 (primary):

| Geometry | Circuit MAE | Uniform MAE | Improvement over uniform (uniform − circuit) | CISD error | Improvement over CISD (CISD − circuit) | Zero-parameter ablation |
| --- | --- | --- | --- | --- | --- | --- |
| r = 1.2 Å | 0.0770 | 0.1245 | 0.0475 [0.0396, 0.0545] | 0.0704 | −0.0066 [−0.0067, −0.0064] | 0.1450 |
| r = 1.8 Å | 0.1358 | 0.3444 | 0.2086 [0.1931, 0.2202] | 0.2029 | +0.0671 | 0.3811 |
| r = 2.2 Å | 0.4035 | 0.4836 | 0.0801 [0.0423, 0.1091] | 0.3256 | −0.0779 [−0.0906, −0.0659] | 0.5719 |

Positive means the circuit had the smaller error. The r = 1.8 Å CISD interval is degenerate: every circuit row there has the same selection.

**Preparation sensitivity across the four replicates.**

- **Replicates 1 and 3** reproduce replicate 0's fitted parameters exactly at every geometry.
- **Replicate 2** differs:
  - by at most 8.7e-4 rad at r = 1.2 and 1.8 Å;
  - at r = 2.2 Å, it selected the zero-parameter start, with a lower fitted energy (−2.809544 vs −2.803254 Ha) and parameters up to 1.09 rad apart.
- **Effect at r = 2.2 Å:** replicate 2's circuit MAE is **0.1942** (vs 0.4035), and circuit vs CISD becomes **+0.1314** (vs −0.0779).

The r = 2.2 Å comparison is therefore **preparation-sensitive**: the sign of the circuit-versus-CISD difference depends on which local optimum the classical fit reaches. The comparisons at r = 2.2 Å with cap 8 (512 and 2,048 draws) are incomplete in every replicate, because of the failed rows.

## Resource accounting

Replicate 0, local elapsed wall time; queue and network time do not apply.

| Geometry | Circuit fit | Objective calls | CISD solve | Logical circuit | Repeated work (all diagonalizations) |
| --- | --- | --- | --- | --- | --- |
| H₄ r = 1.0 Å (correctness gate) | 12.0 s | 1,076 | 0.009 s | 8 qubits, 368 CX | under 0.02 s |
| H₆ r = 1.2 Å | 291.4 s | 4,000 | 0.015 s | 12 qubits, 27 parameters, 1,152 CX, depth 1,353 | under 0.8 s |
| H₆ r = 1.8 Å | 286.5 s | 4,000 | 0.012 s | same | under 0.7 s |
| H₆ r = 2.2 Å | 274.7 s | 4,000 | 0.016 s | same | under 0.7 s |

- **Cost comparison.** The classical circuit fit dominates the cost of the quantum source, about 280 s per H₆ geometry, against milliseconds for CISD.
- **What the gate counts mean.** They are logical gates in a Qiskit basis, not IonQ native or compiled costs.
- **Totals.** Each full run took 857–870 s, with peak resident memory 0.31–0.35 GB.

## Spin contamination (recorded, not constrained)

The protocol reports ⟨S²⟩ and does not constrain it. ⟨S²⟩ is computed from the dense lowest eigenvector, embedded in the full sector.

| Replicate | H₆ rows with ⟨S²⟩ > 0.1 | Maximum H₆ ⟨S²⟩ |
| --- | --- | --- |
| 0, 1, 3 | 377 of 1,087 | 2.274 |
| 2 | 379 of 1,087 | 2.834 |

None of the 14 H₄ rows exceeds 0.1, so the whole-run counts are the same numbers out of 1,101.

## Solver fixes tried on evaluation data

After the evaluation, two possible fixes were tried on the evaluation data. No saved result was changed.

1. `solve_sci(spin_sq=0)` on five completed rows. The reported energy changes reached 6.65e-2 Ha in a spin-contaminated, exchange-even row.
2. A symmetry-broken Davidson guess on the two failed rows. It reached the odd minimum for seed 210 but not for seed 220.

Any future revision must acknowledge this and choose its solver independently of these outcomes.

## Future revision

The scientific target stays **the lowest projected energy in the fixed-particle sector**, with ⟨S²⟩ inspected separately.

- **Validate first.** A revision must first validate, on development cases only, a solver that reliably reaches that *original* projected minimum in both exchange parities. Examples are a dense solve or Davidson roots or guesses in each parity.
- **Then evaluate fresh.** After that, declare an appropriate new evaluation.
- **What is not a fix.** A spin penalty, or redefining the target as the lowest exchange-even state, would be a change of scientific target, not a harmless repair.

No revision-2 work has been done.

## What this result does not show

- **No gate outcome:** neither a passed nor a failed continue gate.
- **No quantum advantage.** This is local ideal simulation of a classically fitted circuit.
- **No generality** beyond these three H₆ geometries in STO-3G.
- **No hardware conclusion.**
