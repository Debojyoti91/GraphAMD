# GraphAMD

**GraphAMD (Graph-based Amortized Molecular Design)** trains a motif- and property-guided molecular generator from your own CSV. It also preserves the research implementation for **Structural controllability and molecular novelty in property-guided de novo generation of drug-like aza-heterocycles**.

A shared conditional graph variational autoencoder (CVAE) represents molecules for ten overlapping aza-heterocycle requests. An offline ensemble of surrogate rankers guides bounded optimization of class-associated latent starts. A residual MLP learns the teacher’s endpoint corrections and applies them in a single forward pass. The same decoder converts either endpoint to atom and bond probabilities, and the selected ring-first reconstruction builds candidate molecules for chemical evaluation.

## Install

GraphAMD requires Python 3.10 or later. Once the distribution is published, install it with the package name `graphamd`.

```sh
pip install graphamd
```

For a local checkout, install from the repository root. The verified Apple Silicon profile uses Python 3.11 and the PyPI `rdkit==2025.9.6` wheel. On that profile, include `'rdkit==2025.9.6'` in the install command below.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install .
graphamd --help
```

```python
import graphamd

print(graphamd.__version__)
```

Use the `training` extra for PyTorch and model commands, `visualization` for plotting, `benchmarks` for Graph DiT, and `development` for tests and packaging. The package-index syntax is `pip install 'graphamd[training]'`. Use `python -m pip install '.[training]'` from a checkout. The `amortized_molgen` Python namespace and `amortized-molgen` command remain available through the GraphAMD distribution.

Historical chemistry uses a specific conda-forge RDKit 2026.09.3 build. The PyPI wheel for that version fails Murcko scaffold extraction on the tested Apple Silicon environments. [Environment compatibility and installation instructions](reproducibility/ENVIRONMENT_COMPATIBILITY.md).

## A. General-purpose training with your own data

Install the training extra and run the included CPU example from a source checkout.

```sh
python -m pip install '.[training]'
graphamd run --config examples/general-purpose/config.json
```

The example writes to `examples/general-purpose/run/`. The workflow trains all models from the supplied CSV and runs without historical datasets, checkpoints, or a Zenodo download. The 30-molecule example is a functional smoke test. Point `dataset.csv` at your own data, then configure the ordered motifs, property objectives, graph vocabulary and model dimensions in JSON. Exact novelty is reported only against an explicit `qualification.reference_csv`.

For your own configuration, use `graphamd run --config config.json`. The Python API is available as `graphamd.workflow`. Individual CLI stages are `preprocess`, `train-cvae`, `train-surrogates`, `optimize`, `train-student`, `generate` and `evaluate`. [Configuration, Python API and graph limitations](docs/workflow.md).

## B. Historical manuscript reproduction with Zenodo artifacts

The historical manuscript workflow uses the frozen model artifacts and experimental records staged for a separate Zenodo deposit. The DOI is pending. With an authorized copy of the staged files, preserve the archive directory layout and set `AMG_ARCHIVE_ROOT` to its root. The replay command reaggregates the recorded results, including the prototype-assisted FiLM common-origin analysis. [Deposit inventory and verification](docs/zenodo.md).

```sh
graphamd reproduce "$AMG_ARCHIVE_ROOT" --analysis common_origin
```

### Historical checkpoint-based generation

Set the variables below to authorized local copies of the frozen epoch-three CVAE, Module 21 student, target-normalization NPZ, starting-coordinate NPY and graph-eligible source CSV.

```sh
python -m pip install '.[training]'
python examples/generate_from_starts.py \
  --cvae "$CVAE_CHECKPOINT" --student "$MLP_CHECKPOINT" \
  --normalization "$TARGET_NORMALIZATION" --starts "$STARTS_NPY" \
  --source "$SOURCE_GRAPHS" --request pyrimidine --output outputs/attempts.jsonl
```

`STARTS_NPY` is a NumPy `(N, 128)` array of base coordinates. The example applies the historical student and reconstruction to the supplied starts. Use the recorded target-associated bank with the locked initialization settings for historical generation. It emits one qualification record per attempt, including invalid outputs. The scientific analyses deduplicate by canonical identity within each request.

### Historical qualification and interpretation

| Quantity | Operational meaning |
| --- | --- |
| Chemical validity | Successful sanitization and molecular representation |
| Motif compliance | The requested predicate is present in a valid product |
| Drug-likeness | QED ≥ 0.25, molecular weight ≤ 500 Da, logP ≤ 5, HBD ≤ 5, and HBA ≤ 10 |
| Exact source-relative novelty | Canonical graph identity is absent from the graph-eligible ZINC reference |
| Distinct qualified yield | Valid, motif-compliant, drug-like and source-novel identities counted once per request and divided by all attempts |
| Scaffold richness | Number of distinct Bemis–Murcko scaffolds within the stated scope |
| Donor-relative novelty | Product identity is absent from the union of the prototype donor banks |
| Productivity | Distinct qualified output per minute within the stated timing boundary |

The historical model uses a non-isomeric graph identity. A later restandardization audit reduces the historical student’s within-request count from 9,331 to 9,330. PAINS, Brenk and synthetic accessibility are secondary diagnostics. These computed criteria provide no evidence of biological efficacy, synthesis success or safety.

## Reproduce and test

From the repository root, install the test dependencies and run the CPU suite. On Apple Silicon, include the same RDKit pin when installing extras for ordinary use.

```sh
python -m pip install -e '.[development,visualization]'
python -m pytest tests/unit tests/integration
```

Archive replay uses row-level records. Repeating training and generation requires the original inputs, compatible checkpoints and runtime. Archive-dependent regressions use `AMG_ARCHIVE_ROOT` and the flags documented in the guide. Research archives, datasets, checkpoints, manuscript files and publication artwork are separate from the software distribution. [Reproduction guide](reproducibility/REPRODUCTION_GUIDE.md) · [Known limitations](reproducibility/KNOWN_LIMITATIONS.md) · [Benchmark protocols](docs/benchmarks.md).

`graphamd reproduce ARCHIVE_ROOT` uses the historical replay path. The existing `audit` command and positional `preprocess SOURCE_CSV OUTPUT_ROOT` invocation remain available through both command names. [Historical artifact and Zenodo staging guide](docs/zenodo.md).

## Citation and license

Cite the software as **Das, Debojyoti. GraphAMD (Graph-based Amortized Molecular Design), v0.2.0.** [Software citation](CITATION.cff).

The dependency and method references are listed in [Software citations](reproducibility/SOFTWARE_CITATIONS.md) and [Manuscript citation additions](reproducibility/MISSING_MANUSCRIPT_CITATIONS.md). The project license is pending owner approval. [Release checklist](reproducibility/RELEASE_CHECKLIST.md).
