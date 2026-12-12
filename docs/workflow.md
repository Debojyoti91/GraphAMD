# Train GraphAMD from your own dataset

Install with `python -m pip install '.[training]'` from a source checkout. The [worked JSON configuration](../examples/general-purpose/config.json) uses a 30-molecule illustrative dataset and an 8-dimensional latent space. Its measurements are synthetic. All paths in the configuration resolve relative to the JSON file.

```sh
graphamd run --config examples/general-purpose/config.json
```

Use `graphamd run --config config.json` with your own configuration. The individual stages share the configuration and its `workdir`. The legacy `amortized-molgen` command also accepts these stages and options.

| CLI command | Main files in the working directory |
| --- | --- |
| `preprocess` | `dataset.npz` and `preprocessing.jsonl` |
| `train-cvae` | `cvae.npz`, `cvae-latest.npz` and `cvae-metrics.json` |
| `train-surrogates` | `latent-banks.npz`, `surrogates.npz` and `surrogate-metrics.json` |
| `optimize` | `teacher-pairs.npz` and `teacher-metrics.json` |
| `train-student` | `student.npz` and `student-metrics.json` |
| `generate` | `attempts.jsonl` and `generation.json` |
| `evaluate` | `evaluated.jsonl` and `evaluation.json` |

Each accepts `--config CONFIG.json`. `evaluate --attempts FILE.jsonl` accepts external attempts with a `smiles` field and optional `request` and `method` fields. A missing `request` uses the first registry entry.

## Configure the experiment

| Section | Settings |
| --- | --- |
| Top level | `workdir`, `seed`, `device` and optional `cpu_threads`. Device choices are `cpu`, `mps`, `cuda`, `cuda:INDEX` and `auto`. Auto selects available CUDA, then MPS, then CPU. |
| `dataset` | `csv`, `smiles_column`, `split` (`molecule` or `scaffold`), `fractions` in train/validation/test order, `filters`, `require_motif` and optional `max_rows`. Filters use inclusive property ranges. Missing values fail a filter. |
| `graph` | `min_atoms`, `max_atoms`, `atom_types`, `bond_channels`, `standardization` and `stereo`. Defaults use the original channel order and dimensions, with up to 37 atoms. |
| `conditions` | Ordered entries with `name`, `kind` and `value`. Use a SMARTS pattern, a historical motif name, or the registered name of a trusted Python predicate. |
| `properties` | Named annotations with a `column`, an RDKit `descriptor`, a registered `function`, or a column and a computed evaluator. |
| `objectives` | One entry per property, with `name`, `goal` and optional `weight` and `scale`. A `target` goal uses a `target` value. A `range` goal takes `minimum` and/or `maximum`. `maximize` and `minimize` use a linear score. |
| `cvae` | `latent_dim`, `encoder_hidden`, `decoder_hidden`, `condition_embed_dim`, `auxiliary_hidden`, `kl_warmup_epochs`, `min_kl_weight`, `max_kl_weight`, reconstruction and auxiliary loss weights, and AdamW settings. |
| `surrogates` | `ensemble_size`, `hidden_dim`, `layers`, `condition_embed_dim`, `dropout`, `bank_limit`, per-partition outcome counts, `neighborhood_scales`, `include_decoded_outcomes`, `minimum_scale`, gradient clipping and AdamW settings. |
| `teacher` | `candidate_count`, `candidate_local_scales`, `max_correction_rms`, `gradient_steps`, `gradient_step_size`, `uncertainty_penalty`, `displacement_penalty`, `validity_weight`, `structural_weight`, `quality_weight`, `novelty_weight`, `jitter_scale`, `batch_size` and per-partition pair counts. |
| `student` | `hidden_dim`, `residual_blocks`, `dropout`, `minimum_scale`, `correction_strength` and AdamW settings. The latent dimension and condition count come from the shared CVAE and ordered registry. |
| `generation` | `requests`, `methods`, `count`, `batch_size`, `anchors` or `latents_npy`, optional `correction_strength`, `jitter_scale`, reconstruction `threshold`, `decode_mode`, `budget_mode` and `budget_multiplier`. |
| `qualification` | `reference_csv`, `reference_smiles_column`, `limits`, `require_structural_compliance`, `require_novel`, `scaffold_mode` (`typed` or `generic`) and `require_novel_scaffold`. |

All three trainers accept `epochs`, `batch_size`, `learning_rate`, `weight_decay`, `patience` and `min_delta`. CVAE reconstruction options are `reconstruction_loss_weight`, `no_bond_weight`, `real_bond_weight`, `pad_atom_weight` and `real_atom_weight`. Auxiliary weights are `motif_loss_weight` and `qed_loss_weight`. Positive motif labels form separate one-hot training requests while the auxiliary probe learns the full multi-label vector. Unmatched rows retained in preprocessing use a zero condition vector. An empty custom registry uses the single `__unconditional__` request. Generation uses one condition per request. A SMARTS pattern can describe a specific combined substructure as one named condition.

Use `"condition_profile": "historical"` to select the ten original aza-heterocycle predicates in their frozen order. To mix a subset with custom motifs, use `"kind": "historical"` and set its `value` to the original motif name. For Python functions, supply `functions={"functional_group_v1": callable}` in Python or pass `--function functional_group_v1=my_module:is_present` to each relevant CLI invocation. Predicate functions take an RDKit molecule and return a boolean. Property functions return a numeric value. Use versioned identifiers for custom callable definitions and make the same implementation available wherever a model is used. Configurations and checkpoints store identifiers. Code is loaded only through an explicit local registration.

The built-in properties are `mw`, `logp`, `qed`, `hbd`, `hba`, `tpsa` and `heavy_atoms`. Other RDKit descriptors are available by their case-sensitive RDKit names, such as `MolMR`. Finite CSV measurements take precedence on encoded training molecules. If a measurement and evaluator share a name, both must use the same units and definition. A CSV-only property can guide the teacher through the surrogate fitted on encoded measured molecules. Generated products have no measured value for that property. Qualification marks the corresponding criterion unknown until a computed evaluator is supplied in the experiment's registry.

## Chemistry and split semantics

- Standardization options are `preserve`, `cleanup`, `cleanup_parent` and `cleanup_parent_uncharge`. Canonical identity uses non-isomeric SMILES with atom maps removed. Stereo can be ignored and collapsed or rejected. Stereo-specific graph channels and SMARTS are unsupported.
- The generic graph accepts single connected neutral molecules with supported atoms and bonds. It rejects remaining formal charges, isotope labels, radicals, disconnected products and explicit hydrogen nodes. The graph stores elements and typed bonds. It has no channels for charges, explicit hydrogen counts or stereo. Aromatic and explicit-hydrogen forms can fail to round-trip.
- `PAD` is the first atom channel and `UNK` is optional. Unsupported atoms are filtered. Element selection can include elements with a positive RDKit default valence. Reconstruction uses the archived valence limits for historical elements and RDKit valence limits for additional ones. Eligibility does not establish that a novel element, organometallic or unusual valence pattern will decode reliably.
- `NO_BOND` is the first bond channel. The remaining channels can be any ordered nonempty subset of `SINGLE`, `DOUBLE`, `TRIPLE` and `AROMATIC`. The same ring-first algorithm receives those probabilities in its expected channel order. Reconstruction can keep the largest sanitizable fragment. Dense graph costs grow quadratically with `max_atoms`.
- The first accepted row per canonical identity supplies its measured values and graph. The preprocessing log records rejected and duplicate source rows. Splits are assigned after deduplication. Scaffold mode keeps each generic Bemis–Murcko scaffold in one split and gives each acyclic molecule its own group. Split fractions are approximate when group sizes constrain assignment. Failed generic Murcko extraction raises a clear error, since an identity fallback could leak scaffold families across splits.
- Each condition needs two distinct training molecules for the surrogate bank. Validation and test each need at least one condition-associated molecule overall. Per-condition support is recorded for all partitions, including zero support. Molecule or scaffold groups never cross partitions. Teacher pairs can resample anchors within a partition to meet the configured budget.
- The CVAE preserves the original graph reconstruction, KL, motif and QED losses. Model selection evaluates posterior means with a fixed maximum KL weight. `train-cvae --resume` restores optimizer and Torch RNG state from `cvae-latest.npz`. Epoch count can increase. Resume uses the original dataset, architecture, device and training settings.
- The surrogate ensemble reuses the original residual-ranker trunk, binary and QED losses. Additional heads fit supervised continuous objectives. It learns from encoded molecules and, by default, molecules decoded at sampled neighboring coordinates. Train-bank statistics normalize every partition. A configured teacher novelty weight uses an explicitly supplied reference with held-out dataset identities removed for surrogate fitting. Final evaluation uses the full explicit reference. Unknown labels are masked in training.
- The teacher uses the original local candidate search and projected gradient refinement with an explicit bound on correction RMS in train-bank standardized coordinates. The student fits standardized residuals and selects by validation loss. Train-only per-condition normalization is saved with the student. Dataset, upstream model and pair hashes describe the fit lineage. Identical seeds support repeatable runs on the same software and device. Cross-platform bitwise equality is not guaranteed.

## Python API

```python
from graphamd.workflow import (
    evaluate, generate, load_checkpoint, load_config, optimize, preprocess,
    train_cvae, train_student, train_surrogates,
)

cfg = load_config("examples/general-purpose/config.json")
dataset = preprocess(cfg)
cvae = train_cvae(cfg, dataset=dataset)
surrogates = train_surrogates(cfg, dataset=dataset, cvae=cvae)
pairs = optimize(cfg, dataset=dataset, cvae=cvae, surrogates=surrogates)
student = train_student(cfg, dataset=dataset, pairs=pairs)
attempts = generate(cfg, cvae=cvae, student=student, surrogates=surrogates)
records, summary = evaluate(cfg, attempts)
```

`run(cfg)` performs the same sequence and returns the evaluated records and summary. `PipelineConfig.from_mapping(mapping)` validates a Python dictionary. `load_checkpoint(path, kind="student", sha256=expected_hash)` reads numeric NumPy arrays and JSON metadata with pickle disabled. It checks model dimensions, state and normalization. Optional SHA-256 verification can pin published generic files. Generation can use local copies of published checkpoints via the Python API or the CLI checkpoint and checksum options. Checkpoints from the archived paper use the [separate historical loaders](../README.md#historical-checkpoint-based-generation).

Set `generation.methods` to any combination of `base`, `student` and `teacher` to compare endpoints on identical starts. Supply a list of `anchors` or a NumPy `latents_npy` matrix of shape `(N, latent_dim)`. The corresponding Python arguments are `anchors=` and `starts=`. Supplied inputs produce one attempt per input, request and method. With neither, `count` samples the corresponding training bank per request. Student inference needs the selected CVAE and the student checkpoint. Teacher inference additionally needs the surrogate ensemble. Bank sampling requires the compatible latent-bank file, even when the dataset is unavailable.

Qualification records every attempted decode and marks duplicates within each method and request. The default chemical limits use MW ≤ 500, LogP ≤ 5, QED ≥ 0.25, HBD ≤ 5 and HBA ≤ 10. List ranges in `qualification.limits` to set different bounds. Novelty compares non-isomeric identity with an explicitly supplied reference standardized under the same policy. With no reference, records contain `null` novelty. Scaffold summaries count distinct scaffolds among valid and qualified products. Reference scaffold novelty remains unknown for acyclic products or when reference scaffold coverage is incomplete. Distinct qualified yield uses all attempted generations as the denominator.
