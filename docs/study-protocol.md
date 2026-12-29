# ChemScope study protocol

This document fixes the method of the study before the evaluation was run. Its name in the saved records is `chemscope-pilot-v1`, revision 1, frozen on 2026-10-03.

- The wording was edited for this repository. The method is unchanged.
- When the protocol was frozen, no evaluation seed or geometry had run.
- Any change to the method after the evaluation requires a new protocol version and a fresh evaluation.
- Execution is sampled ideal local simulation: exact Qiskit statevector probabilities, then NumPy draws. No noise model or quantum hardware is involved.

## Question and decision rule

With the same Hamiltonian and the same limit on the subspace, do samples from a classically optimized circuit select better configurations than uniform random sampling, and how do they compare with a classical chemistry method?

- **Molecules:** a linear chain of n hydrogen atoms, with atom `i` at `(0, 0, i·r)`. H₄ at r = 1.0 Å checks the pipeline. H₆ at r = 1.0 and 1.5 Å is for development, and H₆ at r = 1.2, 1.8 and 2.2 Å is for evaluation.
- **Seeds:** 101 to 105 for development and 201 to 220 for evaluation.
- **Primary metric:** mean absolute energy error with at most 6 strings per spin and 2,048 draws, for each geometry.
- **Continue gate:** the circuit must reduce the mean error of uniform sampling by at least 20% and 0.005 Ha on at least two evaluation geometries, with the adjusted intervals of those improvements above zero. Beating CISD is not required.

## Revision 1: decisions before evaluation

No evaluation geometry, evaluation seed or reference energy informed these decisions.

1. **Fit budget: 200 → 2000 calls per start.**
   - The development fits were unconverged: every 200-call start was still improving at its last call. They were also fragile: last-bit Hamiltonian differences changed the retained fit.
   - The decision rule used objective values only (`scripts/budget_study.py`). It selected the smallest budget whose retained energy is within `1e-6` Ha of the 4000-call result, with hash seeds 0 and 2 agreeing within `1e-6` Ha, at both development geometries.
   - That budget is 2000. COBYLA reached its trust-region floor between 1846 and 3081 calls. All starts and hash seeds reached the same minimum within `6e-12` Ha.
   - The two-start fit took about 330 seconds per H₆ geometry in the paired development runs, within the unchanged 15-minute limit.
   - The ansatz, starts, `rhobeg`, `tol` and the limit are unchanged.
2. **Preparation replicates.** Evaluation runs under four hash seeds; replicate 0 is primary. See *Grid, statistics and decisions*.
3. **Spin.** Report ⟨S²⟩ only. There is no spin-constrained arm.
4. **Draft choices confirmed as written:**
   - synthesis basis and level;
   - COBYLA `rhobeg` and `tol`;
   - stream entropy;
   - CISD weight floor;
   - excitation order;
   - fixed-hash-seed requirement;
   - strict gate rule.

## Environment

- Python 3.12, with the versions in `requirements-study.txt`.
- Main packages: PySCF 2.14.0, Qiskit 2.5.2, Qiskit Nature 0.8.0, `qiskit-addon-sqd` 0.13.1, NumPy 2.5.3 and SciPy 1.18.1.

## Instances, orbitals and references

**Geometry and SCF**

- Linear Hₙ, as described above.
- Basis STO-3G, neutral, PySCF `spin=0`, no frozen orbitals.
- RHF with `conv_tol=1e-12`; unconverged RHF is a failure.

**Molecular-orbital integrals**

- Canonical orbitals in ascending energy order.
- `h1 = Cᵀ h C`; `eri` is `(pq|rs)` in chemists' notation as a full four-index array.
- Nuclear repulsion is added exactly once to every total energy.

**Reference energy**

- The reference is the lowest eigenvalue of the dense determinant Hamiltonian over the full fixed sector: 36 determinants for H₄ and 400 for H₆.
- The matrix is built column by column with PySCF `direct_spin1.contract_2e`.
- PySCF's FCI solver must agree within `1e-9` Ha. ⟨S²⟩ of the reference state is reported.

**Qubit Hamiltonian**

- Qiskit Nature `ElectronicEnergy.from_raw_integrals(h1, eri)` mapped by `JordanWignerMapper`.
- Restricted to the sector, it must equal the determinant Hamiltonian elementwise within `1e-10`.
- No sign map is needed: both use alpha creation operators left of beta, in ascending orbital order. This was checked on H₄ before implementation.

## Bit and string conventions

**Qubit layout**

- Spin orbital `k < n` is alpha orbital `k` on qubit `k`.
- Spin orbital `k ≥ n` is beta orbital `k − n` on qubit `k`.

**Outcome strings**

- For outcome integer `x`: alpha string = `x mod 2ⁿ`, beta string = `x >> n`.
- Displayed bitstrings read `q[2n−1] … q0`, so the alpha block is on the right, as SQD expects.
- A spin string is a PySCF integer in which bit `p` means orbital `p` is occupied.

**Hartree–Fock**

| Instance | HF outcome | Each HF spin string |
| --- | --- | --- |
| H₄ | `00110011` | 3 |
| H₆ | `000111000111` | 7 |

## Circuit samples

**Excitation list.** This order is frozen:

1. Alpha singles `(i)→(a)`, lexicographic in `(i, a)` over occupied `i < Nα` and virtual `a ≥ Nα`.
2. Beta singles in the same order, on spin orbitals `n+i → n+a`.
3. Paired doubles `(i, n+i) → (a, n+a)`, lexicographic in `(i, a)`.

| Instance | Alpha singles | Beta singles | Paired doubles | Parameters |
| --- | ---: | ---: | ---: | ---: |
| H₄ | 4 | 4 | 4 | 12 |
| H₆ | 9 | 9 | 9 | 27 |

**Ansatz**

- Qiskit Nature `UCC(num_spatial_orbitals, num_particles, excitations=<that list>, qubit_mapper=JordanWignerMapper(), initial_state=HartreeFock(...))`, with `reps=1`, `preserve_spin=True` and `include_imaginary=False`.
- For excitation `(occ, unocc)`, Qiskit Nature forms `D = a†_occ … a_unocc …` and applies `exp(θ(D − D†))`.

**Synthesis.** The frozen circuit is `transpile(ucc, basis_gates=["cx", "rz", "sx", "x"], optimization_level=1, seed_transpiler=0)`, keeping parameters symbolic.

- That synthesized circuit is the only one used for energies, probabilities, the QPY archive and resource counts.
- Simulating unsynthesized evolution gates took 13 s per energy evaluation at H₆, versus 0.06 s synthesized.
- Each excitation's Pauli terms commute, so first-order synthesis is exact. Tests check equality with the unsynthesized circuit.
- Gate counts are logical estimates in this basis, not IonQ native or compiled costs.

**Parameter fit**

- The objective is `Statevector(bound circuit).expectation_value(H_qubit) + E_nuc`.
- Optimizer: SciPy COBYLA with `maxiter=2000` objective calls per start, `rhobeg=0.2` and `tol=1e-6`. An objective-call counter also enforces the cap. The first draft allowed 200 calls; revision 1 raised it to 2000.
- SciPy's PRIMA COBYLA silently raises a budget below `num_parameters + 2`, so the fit rejects such budgets. H₆ needs at least 29 and H₄ at least 14.
- Two starts: zeros, and `normal(0, 0.05)` from `default_rng(901)`.
- A 15-minute total wall-clock limit covers both starts. Reaching it is a recorded preparation failure for that geometry, with no fallback.
- Each start's result is its lowest evaluated objective. The lower of the two starts is retained (ties keep the zero start).
- Every completed call's parameters, energy and elapsed time are archived. Checkpoints preserve completed calls when an exception or keyboard interruption exits a start. The time limit is checked before and after each objective; an overrun is a failure even on the last call.
- FCI energies and coefficients never enter the fit, selection or stopping.

**Preparation ablation.** Zero parameters, which prepares the Hartree–Fock state.

**Sampling**

- Born probabilities are computed as `abs(state.data)**2` over all `2^(2n)` outcomes. Validation requires finite, nonnegative values with total mass within `1e-12` of one; the vector is then normalized.
- Draws use `Generator.choice(2^(2n), size=2048, p=…)`. `S=512` uses the first 512 draws.
- Every raw draw is retained.

## Uniform-valid samples

Each draw takes one row of `Generator.integers(0, C(n, Nα), size=(2048, 2))`. Column 0 indexes the alpha string and column 1 the beta string, both in PySCF `make_strings` order. Prefixes give `S=512`.

## Random streams

- Each stream is `default_rng(SeedSequence([run_seed, num_atoms, round(1000·r), method_id]))`. The full `SeedSequence` is passed, never a 32-bit reduction.
- Method ids: optimized circuit 0, zero-parameter circuit 1, uniform-valid 2.
- Development run seeds are 101–105; evaluation run seeds are 201–220.

## Reproducibility

**Hash seed.** Recorded runs require a fixed integer `PYTHONHASHSEED`. The
command-line runner refuses otherwise, and the evaluation stage refuses even when
called as a library.

- Qiskit Nature's Jordan–Wigner accumulation order follows Python string hashing. Under random hash seeds, the term order and the last bit of the coefficients change between processes.
- The original 200-call fit was not converged and amplified those 1e-15 differences into different fitted parameters. The 2000-call fit of revision 1 converged robustly at the development geometries.
- With a fixed seed, a rerun reproduces every fit call, probability vector, draw, selection, energy and the summary bit for bit on the recorded machine. Wall-clock timings are excluded.

**Archived objective.** The exact qubit Hamiltonian is archived per geometry as Pauli labels plus coefficients. `verify_pilot.py --refit` reruns COBYLA from that archive and the QPY circuit, and requires every call to match the saved trace exactly.

**Limits.** Neither the seed nor the archive makes results platform-independent. A different operating system, BLAS or package version may produce a different fit. The archived parameters, QPY circuit and probability vectors are the authoritative record of the prepared circuit.

## Selection rule

1. Drop draws whose alpha or beta Hamming weight is not `(Nα, Nβ)`, counting them as invalid. Each draw's validity flag is saved with the raw draws. Each kept draw adds 1 to its alpha string and 1 to its beta string in one pooled tally.
2. Form a shared list of at most `k` strings: the Hartree–Fock string first, then observed strings by descending count, with ties broken by ascending integer encoding.
3. Never pad with unobserved strings. A shorter list is reported as underfilled.
4. Use the same list for both spins, so the dimension is `len(list)²`.

**CISD source**

- Restricted PySCF CISD (`conv_tol=1e-10`) on the same RHF orbitals; unconverged CISD is a failure.
- `cisd.to_fcivec` gives the CISD determinant coefficients.
- Each string's pooled weight is the sum of its alpha marginal and beta marginal of `c²`.
- The same HF-first, descending-weight rule applies, admitting only strings with weight above `1e-14`.
- The full CISD solve time and the untruncated CISD energy are reported separately.

## Projected diagonalization

- **Solver:** `qiskit_addon_sqd.fermion.solve_sci((strings, strings), h1, eri, n, (Nα, Nβ))`, given sorted unique strings. Its electronic energy plus `E_nuc` is the reported energy, and the asserted dimension is `len(list)²`.
- **Cross-check:** for every diagonalization, the lowest eigenvalue of the matching principal submatrix of the dense determinant Hamiltonian. A disagreement above `1e-8` Ha marks that diagonalization failed; there is no substitution.
- **Error:** `E_projected − E_reference`. A value below `−1e-9` Ha is reported as a variational-bound violation.
- **Spin:** ⟨S²⟩ comes from the dense eigenvector embedded in the full sector.
- **Recovery:** none in this primary pilot.

## Grid, statistics and decisions

**Grid**

- Methods: optimized circuit, zero-parameter circuit, uniform-valid and CISD-informed. CISD is computed once per geometry and cap.
- Budgets `S ∈ {512, 2048}` and caps `k ∈ {4, 6, 8}` for H₆.
- H₄ uses `k ∈ {2, 6}`; `k=6` is the full space there.

**H₄ correctness gate.** Every condition must hold:

- The full-space projected energy, dense reference and PySCF FCI agree within `1e-7` Ha.
- The checks above all pass.
- No unexplained below-reference result occurs.

Development and evaluation stop if this gate fails.

**Statistics**

- The primary metric is mean absolute error at `k=6, S=2048` per geometry.
- Rows are complete repetitions; the bootstrap uses 10,000 resamples with seed `20261001`.
- Circuit and uniform rows are resampled jointly. CISD stays fixed while circuit rows are resampled.
- Circuit-versus-uniform intervals use percentiles `100/120` and `100 − 100/120`. CISD intervals are descriptive 95%.
- These percentile bootstrap intervals are approximate sampling intervals conditional on each prepared circuit. The adjusted percentiles do not establish exact finite-sample familywise coverage.

**Continue gate.** It is computed only for a complete, valid evaluation, using the thresholds above. Any failed planned row at an evaluation geometry disables the gate. That covers sampling, zero-parameter, uniform and CISD rows, and any RHF, reference, Hamiltonian or fit failure. Development reports the same statistics descriptively and never applies it.

Any flagged variational-bound violation at an evaluation geometry also disables the gate. The entire row plan, including unattempted geometries, is saved before the correctness gate. Raw draws are saved before projected diagonalization, so a later interruption retains its inputs.

**Preparation replicates** (revision 1). Evaluation runs four complete times, as separate run directories, with `PYTHONHASHSEED` 0, 1, 2 and 3.

- Replicate 0 is primary, and the continue gate uses replicate 0 only.
- Replicates 1–3 are a pre-declared robustness report: the spread of the primary metric and of the circuit-versus-CISD differences, and whether the gate outcome agrees.
- A gate outcome that differs across replicates is reported as preparation-sensitive.
- The hash seed perturbs the Jordan–Wigner coefficients only at roundoff level. These replicates therefore test numerical robustness of the prepared circuit, not optimizer-start diversity.

## Records

**Command:** `PYTHONHASHSEED=0 PYTHONPATH=src python -m chemscope.pilot --stage {development,evaluation} [--output DIR] [--freeze FREEZE.json]`, run from the repository root.

- A new output directory is required.
- The runner copies the source, this protocol and the package files into the output, together with their hashes.
- The evaluation needs a freeze record which matches the current source. `scripts/freeze_protocol.py` writes one.

**Retained artifacts**

- Integrals, the archived qubit Hamiltonian, and an explicit qubit-to-spin-orbital map.
- Circuits as QPY, optimizer traces and probability vectors.
- Every raw draw, with its validity flag.
- Selections, energies and ⟨S²⟩ for every row.
- Timings and failures.
- A summary, plus a resource ledger. The ledger separates one-time costs (RHF, circuit fit, CISD) from repeated sampling, counting and selection, and diagonalization costs. It also covers scoring-only reference costs, logical circuit resources and peak resident memory.
- Shared counting and sampling operations are charged once. Component timings cover recorded work; total elapsed time in the manifest also includes setup, serialization and other unitemized overhead.

A replay of saved artifacts verifies a run; it is not new evidence.
