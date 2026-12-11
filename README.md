# Amortized molecular generation

Research software for **Structural controllability and molecular novelty in property-guided de novo generation of drug-like aza-heterocycles**.

A shared conditional graph variational autoencoder (CVAE) represents molecules for ten overlapping aza-heterocycle requests. An offline ensemble of surrogate rankers guides bounded optimization of class-associated latent starts. A residual MLP learns the teacher’s endpoint corrections and applies them in a single forward pass. The same decoder converts either endpoint to atom and bond probabilities, and the selected ring-first reconstruction builds candidate molecules for chemical evaluation.

## Install

Run these commands from the repository root with Python 3.10 or later. The verified Apple Silicon profile uses Python 3.11 and the PyPI `rdkit==2025.9.6` wheel. On Apple Silicon, include `'rdkit==2025.9.6'` in the install command below.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install .
amortized-molgen --help
```

```python
from amortized_molgen.chemistry.identity import get_molecule
from amortized_molgen.chemistry.preprocessing import (
    motif_labels_from_summary,
    motif_summary_from_mol,
)

molecule = get_molecule("n1cnccc1")
labels = motif_labels_from_summary(motif_summary_from_mol(molecule))
print([motif for motif, present in labels.items() if present])
```

Use `.[training]` for PyTorch and the model interfaces, `.[visualization]` for plotting, `.[benchmarks]` for the Graph DiT dependency, and `.[development]` for tests and packaging. Install with `-e` if you are editing the package. You can install the package and run the example above without the research archive or model weights.

Historical chemistry uses a specific conda-forge RDKit 2026.09.3 build. The PyPI wheel for that version fails Murcko scaffold extraction on the tested Apple Silicon environments. [Environment compatibility and installation instructions](reproducibility/ENVIRONMENT_COMPATIBILITY.md).

## Checkpoint-based generation

Set the variables below to authorized local copies of the frozen epoch-three CVAE, Module 21 student, target-normalization NPZ, starting-coordinate NPY and graph-eligible source CSV.

```sh
python -m pip install '.[training]'
python examples/generate_from_starts.py \
  --cvae "$CVAE_CHECKPOINT" --student "$MLP_CHECKPOINT" \
  --normalization "$TARGET_NORMALIZATION" --starts "$STARTS_NPY" \
  --source "$SOURCE_GRAPHS" --request pyrimidine --output outputs/attempts.jsonl
```

`STARTS_NPY` is a NumPy `(N, 128)` array of base coordinates. The example applies the historical student and reconstruction to the supplied starts. Use the recorded target-associated bank with the locked initialization settings for historical generation. It emits one qualification record per attempt, including invalid outputs. The scientific analyses deduplicate by canonical identity within each request.

## Qualification and interpretation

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

## Citation and license

The dependency and method references are listed in [Software citations](reproducibility/SOFTWARE_CITATIONS.md) and [Manuscript citation additions](reproducibility/MISSING_MANUSCRIPT_CITATIONS.md). The project citation and license are pending owner approval. [Release checklist](reproducibility/RELEASE_CHECKLIST.md).
