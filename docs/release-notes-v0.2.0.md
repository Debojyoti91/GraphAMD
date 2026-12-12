# GraphAMD v0.2.0

GraphAMD (Graph-based Amortized Molecular Design) trains a motif- and property-guided generator from a user-supplied molecular CSV. The release includes configurable preprocessing and splits, an ordered motif and property registry, CVAE and surrogate training, bounded teacher optimization, residual distillation, generation and evaluation.

- The distribution is named `graphamd`. Use the `graphamd` CLI or the `graphamd.workflow` Python API. The `amortized-molgen` and `amortized_molgen` interfaces remain available. Generic checkpoints store numeric arrays and JSON metadata with pickle disabled.
- Generate from SMILES anchors, supplied latent coordinates or condition-associated banks. Compare base, teacher and student decoding on matched starts. Evaluation retains invalid and duplicate attempts and computes exact novelty against an explicit reference.
- Reproduce historical analyses with the legacy commands and SHA-256-pinned loaders. The historical implementation and numerical fixtures trace to `307a039`. The selected reproduction artifacts have been staged for a separate Zenodo deposit.

## Get started

```sh
python -m pip install '.[training]'
graphamd run --config examples/general-purpose/config.json
```

The 30-molecule CSV example is a functional smoke test. Production-scale performance remains unmeasured for the general-purpose workflow. The [workflow guide](workflow.md) explains configuration and [the Zenodo guide](zenodo.md) describes the historical replay inventory.

The package-index installation command after publication is `pip install graphamd`. Use `pip install 'graphamd[training]'` for model commands. [Software citation](../CITATION.cff).
