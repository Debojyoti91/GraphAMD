# Test report

## Phase 3 local release candidate

The full suite ran from the `9403c33` lineage with the archive, raw ZINC source, exact-chemistry checks, selected checkpoints and latent replay enabled. macOS 27.2.1 arm64, Python 3.11.18, conda-forge RDKit 2026.09.3 and CPU PyTorch 2.14.1 provided the scientific runtime.

| Suite | Phase 2 passed | Phase 3 passed | Failed | Skipped |
| --- | ---: | ---: | ---: | ---: |
| CPU unit and integration | 124 | 125 | 0 | 0 |
| Archive and source regression | 26 | 29 | 0 | 1 |
| Full pytest | 150 | 154 | 0 | 1 |

The full run took 148.50 seconds and emitted one joblib physical-core-detection warning. The only skip was the new 40-row Module 26 regression because its historical per-motif CSV was absent. The four Module 26 aggregate results still passed. The other new checks cover Murcko extraction, original Colab source integrity, all 50,000 Step 2 held-out inference pairs and ten Step 4A ZINC support rows. The Phase 2 qualification and ring-first boundary tests passed in the full run.

| Instrumented run | Executed lines | Executed branches |
| --- | ---: | ---: |
| CPU unit and integration only | 2,968 / 5,227 (56.78%) | 639 / 1,460 (43.77%) |
| Archive and source regressions only | 949 / 5,227 (18.16%) | 203 / 1,460 (13.90%) |
| Package figure and table commands only | 949 / 5,227 (18.16%) | 140 / 1,460 (9.59%) |

Each row uses the complete installed package as its denominator and is measured independently. The CPU suite executed the same 2,968 package lines and 639 branches as Phase 2. The denominator increased with the new replay and table commands. The seven recovered Colab rendering commands were exercised separately and their source is outside these package coverage numbers. Coverage JSON and execution logs are under `outputs/phase3/`.

| Release verification | Result |
| --- | --- |
| `ruff check .` | Passed |
| `ruff format --check .` | Passed |
| `python -m build` | Isolated wheel and sdist build passed using the local build wheelhouse |
| `python -m twine check dist/*` | Both distributions passed |
| Fresh wheel | Installed in a clean Python 3.11 environment with verified PyPI RDKit 2025.09.6. `pip check`, installed-package import, table CLI and direct scaffold probe passed outside the checkout. |
| Package publication commands | Four Figure 1 export formats, five SDFs, five standard PyMOL crops and five publication PyMOL crops matched staged bytes. Seventeen archived SVG exports were verified separately from four package redraws. The Table 1 and Step 4A ZINC support table commands completed. |
| Recovered Colab renderers | Seven of seven command variants completed. The regenerated SVGs had different bytes from the archive originals. Fifty-four regenerated source CSVs passed numerical comparison at `rtol=atol=1e-10`. Two additional CSVs were staged from the simplified Figure 4 inputs. |
| Recovered Step 4D read-only table cell | Three original tables regenerated and matched their archived values at `rtol=atol=1e-10`, with 8 overall rows, 80 per-target rows and 100 exclusive-molecule comparison rows. |

The [Phase 3 scientific regression report](SCIENTIFIC_REGRESSION_REPORT.json) distinguishes these archive results from final-edition verification. The manuscript, SI and independent inventories were absent.

## Phase 2 baseline

Scientific tests ran on macOS arm64 with Python 3.11.18, conda-forge RDKit 2026.09.3, NumPy 2.4.6, pandas 2.3.3 and CPU PyTorch 2.14.1. The isolated verification environment installed pytest 9.2.0, pytest-cov 7.1.0, coverage.py 7.18.0, Ruff 0.17.7, build 1.6.1 and Twine 7.0.0.

| Suite | `dcf53ee` passed | Phase 2 passed | Failed | Skipped |
| --- | ---: | ---: | ---: | ---: |
| unit | 85 | 121 | 0 | 0 |
| integration | 1 | 3 | 0 | 0 |
| regression | 21 | 26 | 0 | 0 |
| Total | 107 | 150 | 0 | 0 |

The archive suite enabled source-identity rebuild, exact chemistry, large checkpoints and latent endpoint verification. The added tests cover invalid chemistry, scientific gate boundaries, ring/bond competition, surrogate behavior, residual transforms, prototype lookup, benchmark accounting, matched-depth yields and publication source records. The CPU run emitted one joblib warning about physical core detection.

## Line and branch coverage

| Run | Lines | Branches |
| --- | ---: | ---: |
| Baseline CPU with the same coverage.py instrument | 46.23% | 32.17% |
| Phase 2 CPU unit and integration | 57.58% | 44.19% |
| Phase 2 CPU with all authorized archive regressions | 62.64% | 50.90% |
| Phase 2 full tests plus measured figure and table commands | 80.33% | 62.93% |

The Phase 1 fallback reported 45.19% using standard-library tracing. The baseline above was rerun with the same coverage.py counters as Phase 2. All installed package modules are included. Figure and table coverage was recorded separately with the verified CLI runs and Figure 1 environment. GPU-only orchestration and external program execution were outside the coverage measured here.

| Scientific scope | Baseline CPU lines / branches | Phase 2 CPU lines / branches | CPU + archive lines / branches |
| --- | ---: | ---: | ---: |
| Standardization, structural predicates and graph preprocessing | 48.85% / 44.83% | 91.30% / 79.31% | 91.65% / 80.46% |
| Molecular identity | 95.00% / 83.33% | 95.00% / 83.33% | 95.00% / 83.33% |
| O/S structural predicates and gating | 92.31% / 71.43% | 92.31% / 71.43% | 92.31% / 71.43% |
| Fingerprint and secondary chemistry | 95.35% / 50.00% | 97.67% / 75.00% | 97.67% / 75.00% |
| Molecular qualification | 85.48% / 68.75% | 88.71% / 81.25% | 88.71% / 81.25% |
| Ring-first reconstruction | 56.64% / 38.57% | 82.01% / 72.86% | 82.01% / 72.86% |
| Reconstruction calibration | 71.00% / 52.44% | 71.00% / 52.44% | 71.00% / 52.44% |
| Residual coordinate transformations | 65.58% / 54.55% | 99.35% / 95.45% | 99.35% / 95.45% |
| Surrogate optimization | 78.43% / 56.25% | 100.00% / 100.00% | 100.00% / 100.00% |
| Prototype retrieval, transport and distillation | 89.53% / 81.25% | 97.38% / 81.25% | 97.38% / 81.25% |
| Paired statistics | 90.70% / 77.78% | 100.00% / 100.00% | 100.00% / 100.00% |
| Matched-depth subsampling | Added | 100.00% / 100.00% | 100.00% / 100.00% |
| Returned-string diagnostic | Added | 100.00% / 100.00% | 100.00% / 100.00% |
| Archive, donor-relative novelty and benchmark accounting | 0.00% / 0.00% | 26.69% / 6.48% | 95.95% / 87.96% |
| REINVENT4 accounting and statistics | 57.30% / 46.43% | 88.76% / 85.71% | 88.76% / 85.71% |
| Benchmark timing and budgets | 90.00% / 50.00% | 100.00% / 100.00% | 100.00% / 100.00% |
| Graph DiT protocol and sampling interface | 50.00% / 12.50% | 88.89% / 62.50% | 88.89% / 62.50% |

The Phase 2 combined measurement included publication commands and is retained as historical data. Its largest gaps included dataset splitting, training policy, condition expansion and the PyTorch data interface.

Line-level HTML, XML, JSON and terminal missing-line reports are in `outputs/phase2-coverage-cpu*`, `outputs/phase2-coverage-full*` and `outputs/phase2-coverage-combined*`.

## Package and release checks

| Check | Result |
| --- | --- |
| Ruff lint and format | Passed with explicit Pyflakes and standard serious pycodestyle rules. The repository-wide formatter changed layout. The existing science tests and byte-identity checks were rerun after formatting. |
| Build | Wheel and sdist built via isolated `python -m build` using a local build-dependency wheelhouse. |
| Twine | `python -m twine check --strict` passed for both distributions. |
| Fresh wheel installation | Passed in a separate Python 3.11 virtual environment with PyPI RDKit 2025.09.6, NumPy 2.4.6 and pandas 2.3.3. `pip check` passed. Import and CLI were verified outside the checkout. |
| README quick start | Passed in the installed wheel environment. Printed `aromatic_n`, `pyrimidine`, `diazine`, `n_rich` and `strict_n_rich`. |
| Alternate PyPI environment | RDKit 2026.9.3 from PyPI raised `RuntimeError: bad any cast` in a direct RDKit Murcko-scaffold smoke probe on macOS arm64, using both Python 3.11 and Python 3.14. The working conda-forge build passed the full scientific suite. |
| Artwork and publication checks | Four Figure 1 formats, five SDFs and five standard PyMOL crops regenerated byte-identically. Figures 2–5 rendered archive-backed variants, and 17 historical SVGs matched manifest digests. Table 1 matches the earlier manuscript’s core numeric columns. |

All GPU training, external-tool benchmarking and original hardware timing reruns remain pending. The [scientific report](SCIENTIFIC_REGRESSION_REPORT.json) records the archived-input checks and open provenance items.
