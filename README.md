# ChemScope: Quantum vs Classical Molecular Energy

This repository compares four ways to choose the electron configurations for a small molecular energy calculation:

- samples from an optimized quantum circuit, simulated with Qiskit;
- uniform random samples;
- the most important configurations from CISD, a classical chemistry method; and
- samples from the same circuit without optimization.

Every source gets the same limit on the number of configurations. The repository contains the Python code of the study, the saved results, and a web page to explore them.

ChemScope was submitted to the [Qollab x IonQ Hackathon 2026](https://qollab.xyz/explore/hackathon-2026/acenet). The judged version is on [Qollab](https://qollab.xyz/u/MUmairAB/chemscope-do-quantum-samples-e).

## Demo video

Click the picture to watch the video on [YouTube](https://youtu.be/QpWndh45b3Y).

[![Watch the ChemScope demo on YouTube](figures/demo_video.jpg)](https://youtu.be/QpWndh45b3Y)

## 1. Problem

The exact energy of a molecule depends on all possible ways to place its electrons, and the number of these configurations grows very fast with the size of the molecule. A common solution is to keep only the important configurations and to solve the problem inside this small set.

Sample-based quantum diagonalization (SQD) takes the set from the measurements of a quantum circuit. A good result can come from the quantum samples, but it can also come from the classical solver that follows them. ChemScope keeps the solver and the size of the set fixed and changes only the source of the configurations.

![The four sources, the small set of configurations, and the classical solver](figures/how_it_works.png)

## 2. Method

We use a chain of six hydrogen atoms (H<sub>6</sub>) with a distance of 1.2, 1.8, or 2.2 Å between the atoms. In the STO-3G basis, it needs 12 qubits and has 400 configurations.

1. **Circuit** (`src/chemscope/circuits.py`): a UCC circuit with 27 parameters and 1,152 CNOT gates. The parameters are fitted on a classical computer to minimize the energy.
2. **Sampling** (`src/chemscope/sources.py`): each sampled source gives 2,048 samples, and this is repeated with 20 seeds. CISD needs no samples.
3. **Selection** (`src/chemscope/sources.py`): we keep at most 6 electron arrangements for each spin, which gives at most 36 of the 400 configurations.
4. **Energy** (`src/chemscope/subspace.py`): the problem is solved inside the selected set with `qiskit-addon-sqd`. Every result is compared with a second, dense solver.
5. **Error**: the difference between this energy and the exact energy from all 400 configurations.

The method, the seeds, and the rule for claiming an improvement were fixed before the final runs. They are described in the [study protocol](docs/study-protocol.md).

## 3. Results

The table shows the mean absolute error in Hartree (Ha). Lower is better.

| Distance | Optimized circuit | Uniform random | CISD | Circuit without optimization |
| --- | --- | --- | --- | --- |
| 1.2 Å | 0.0770 | 0.1245 | **0.0704** | 0.1450 |
| 1.8 Å | **0.1358** | 0.3444 | 0.2029 | 0.3811 |
| 2.2 Å | 0.4035 | 0.4836 | **0.3256** | 0.5719 |

- The optimized circuit has a lower error than uniform sampling at all three distances.
- CISD has a lower error than the circuit at two of the three distances.
- Fitting the circuit takes 275 to 291 seconds for each distance, while CISD takes less than 0.02 seconds.

### Error of each source

![Mean absolute error of the four sources at the three distances](figures/accuracy_by_source.png)

### Reliability

We prepared the circuit four times. At 2.2 Å, one of these preparations ended with different parameters and an error of 0.1942 instead of 0.4035. This reverses the comparison with CISD, so the result at this distance depends on the fit.

In each preparation, 2 of the 1,103 planned calculations failed the check with the dense solver. According to our protocol, no improvement can be claimed when a planned calculation fails. For this reason, we only describe the numbers above and do not claim an improvement.

![Results of the four preparations and the two failed calculations](figures/reliability.png)

The complete results and the reason for the failures are in the [study results](docs/study-results.md).

## 4. Web page

The page guides the user through the saved results in six steps: Molecule, Budget, Compare, Cost, Reliability, and Summary. It checks the SHA-256 hash of every saved file before it shows a result.

It also has a small live experiment. It runs a circuit for a chain of four hydrogen atoms (H<sub>4</sub>) on Qiskit's local simulator and compares the result with three classical selections.

![The Compare step of the web page](figures/web_page.png)

## 5. Limitations

- All results come from ideal simulation without noise. On current devices, noise would affect a circuit with 1,152 CNOT gates.
- There is no quantum advantage. H<sub>6</sub> is small enough to solve exactly, and we fit the circuit by simulating its full state, which is not possible for large molecules.
- The study covers three distances of one molecule in a small basis, so it does not show how the methods compare for other molecules.
- The fit stopped at its limit of 2,000 calls per start, so better parameters may exist.
- After the final runs, we tried two solver fixes on the same data. No saved result was changed, and the trials are described in the [study results](docs/study-results.md).

## 6. Repository structure

```text
run_app.py       Starts the web page on your computer
app/             Web page, checks of the saved files, and the live H4 experiment
src/chemscope/   Code of the study: molecules, circuits, sampling, and energies
scripts/         Fixing the protocol, checking a finished run, and the fit budget
results/         Saved results of the four preparations
docs/            Study protocol and study results
tests/           Checks of the web page, the live experiment, and the study
figures/         Figures in this README
```

## 7. Setup

Python 3.12 is required for the study. The web page also works with newer versions.

```bash
git clone https://github.com/MUmairAB/ChemScope-Quantum-vs-Classical-Molecular-Energy.git
cd ChemScope-Quantum-vs-Classical-Molecular-Energy
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## 8. Running the code

Start the web page and open http://127.0.0.1:8000 in the browser:

```bash
python run_app.py
```

Run the tests of the web page. The last command needs [Node.js](https://nodejs.org/) 20 or newer:

```bash
python -m pytest tests/app
node --test tests/web/*.test.js
```

The study needs more packages. PySCF is one of them, and it works only on Linux and macOS:

```bash
pip install -r requirements-study.txt
python -m pytest tests/study
```

The development runs took about 11 minutes on our computer:

```bash
export PYTHONPATH=src PYTHONHASHSEED=0
python -m chemscope.pilot --stage development
```

The final runs took about 15 minutes for each preparation. They start only with a file that contains the hashes of the current code, so the method cannot change unnoticed:

```bash
python scripts/freeze_protocol.py freeze.json
python -m chemscope.pilot --stage evaluation --freeze freeze.json
```

## 9. References

- Robledo-Moreno et al., *Chemistry Beyond the Scale of Exact Diagonalization on a Quantum-Centric Supercomputer*, Science Advances 11, eadu9991 (2025), [arXiv:2405.05068](https://arxiv.org/abs/2405.05068)
- [Qiskit addon: sample-based quantum diagonalization (SQD)](https://qiskit.github.io/qiskit-addon-sqd/)
- [PySCF](https://pyscf.org/), Python-based Simulations of Chemistry Framework

## 10. License

[MIT](LICENSE)
