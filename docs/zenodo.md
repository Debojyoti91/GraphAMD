# GraphAMD historical manuscript artifacts for Zenodo

The historical deposit accompanying GraphAMD (Graph-based Amortized Molecular Design) is staged for author review. Its DOI and distribution terms are pending. The software release and general-purpose CSV workflow are available independently of this data bundle.

The staging manifest lists the verified research files in their historical archive-relative paths. The five core files total 296,484,781 bytes and match the SHA-256 digests in the [historical artifact manifest](../reproducibility/ARTIFACT_MANIFEST.json) from commit `307a039`.

| Core file | Role |
| --- | --- |
| `cvae_only_best_validation_checkpoint.pt` | Selected epoch-three CVAE |
| `MODULE21_DIRECT_RESIDUAL_MLP_BEST.pt` | Selected amortized residual MLP |
| `MODULE21_TARGET_NORMALIZATION.npz` | Per-target latent normalization |
| `MODULE21_FINAL_HELDOUT_LATENTS.npz` | Matched held-out latents for endpoint replay |
| `PREPROCESSING_graph_dataset.csv` | Canonical graph-eligible ZINC reference |

The other staged files cover the archived `reproduce` analyses and include locked configuration and figure provenance. For the prototype-assisted FiLM common-origin result, the selected Module 27 run is `run_20261208_092442`. Its `ALL_ATTEMPTS.csv.gz`, `DONOR_METADATA.csv` and the six-panel Figure 5 `Figure5_selected_molecules.csv` are the direct replay inputs. The bundle also includes the run configuration, original driver and helper modules, the standalone CVAE decoder verified against the driver's SHA-256, and the Figure 5 identity and chemistry audit records.

The archive contains the Module 27 FiLM checkpoints, ten numerical donor banks and graph-grouped split. Their frozen digests were unavailable in the historical manifest and figure provenance, so those files remain outside the verified stage. The independent Module 26 `SOURCE_POSITIVITY_PER_MOTIF.csv` was unavailable. For the requirements of historical retraining and artwork replay, see the [reproduction guide](../reproducibility/REPRODUCTION_GUIDE.md).

Use the bundle's `SHA256SUMS` to verify all staged files. The package's verification script checks the research files against the curated manifest, and the replay command reads the selected common-origin records.

```sh
python scripts/verify_artifacts.py \
  --manifest "$AMG_ARCHIVE_ROOT/ARTIFACT_MANIFEST.json" \
  --archive "$AMG_ARCHIVE_ROOT"

graphamd reproduce "$AMG_ARCHIVE_ROOT" --analysis common_origin
```
