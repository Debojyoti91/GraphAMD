# Changelog

## 0.2.0

- Adopted GraphAMD (Graph-based Amortized Molecular Design) as the software name, with `graphamd` for installation, Python imports and command-line use. Kept the `amortized_molgen` namespace and `amortized-molgen` command.
- Added the archive-independent JSON workflow and Python API for CSV preprocessing, CVAE training, surrogate fitting, bounded teacher optimization, residual training, generation and evaluation.
- Added configurable ordered motif and property registries, graph vocabularies, partitioned latent banks and portable, restricted-load checkpoints.
- Added explicit novelty references and evaluation that retains every attempt.
- Documented the separate Zenodo staging bundle for the frozen models and archived manuscript analyses.
- Restored the historical reproducibility directory to the path used by the archived-source regression, scripts and documentation. The files retained their original bytes.
- Preserved the legacy CLI forms and the original model dimensions, scientific defaults and SHA-256 requirements in historical mode. Generic preprocessing applies stricter graph eligibility and its own split and qualification settings.
- Excluded generated outputs, dependency caches and build metadata from the release tree.

## 0.1.0 · Release candidate

- Python package and CLI for aza-heterocycle preprocessing, checkpoint-based generation, and chemical qualification.
- Teacher optimization, residual student inference, ring-first reconstruction, and structural-control implementations.
- CPU tests, archive regression tests, and historical figure and table replay tools.
- Historical reproduction requires authorized datasets, checkpoints, and compatible software environments. See [Known limitations](reproducibility/KNOWN_LIMITATIONS.md).
