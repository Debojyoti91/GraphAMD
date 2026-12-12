# Reproduction guide

## Inputs and environment

Use the [historical or ordinary installation profile](ENVIRONMENT_COMPATIBILITY.md) before running chemistry. The archived scientific verification used the conda-forge RDKit 2026.09.3 build. Figure 1 requires the separate recorded render environment. Set `AMG_ARCHIVE_ROOT` to an authorized local copy of the archive. The [artifact manifest](ARTIFACT_MANIFEST.json) provides relative file locations and checksums.

The final manuscript, supplement and independent item inventory are needed to confirm final-edition correspondence. Keep these inputs outside Git. If you have the independent Module 26 reference CSV, set `AMG_MATCHED_DEPTH_REFERENCE` to its path for the exact per-request regression.

```sh
AMG_ARCHIVE_ROOT="$AMG_ARCHIVE_ROOT" \
  python -m pytest -rs tests/regression/test_module26_archive.py

python -m amortized_molgen.evaluation.step2 "$AMG_ARCHIVE_ROOT" outputs/step2-replay
python -m amortized_molgen.visualization.tables recompute-step4a-zinc \
  "$AMG_ARCHIVE_ROOT" outputs/STEP4A_TARGET_SUPPORT_recomputed.csv
```

The Step 2 command writes the recovered checkpoint's CPU inference results in an NPZ and a JSON metrics summary. It checks the SHA-256 of the checkpoint, held-out fixture and normalization before use. The Step 4A command computes the ten-row ZINC support table from the eligible registry. The table's QED medians inherit the archive registry's seven-decimal precision.

The [recovered cells](original_colab/MANIFEST.json) can be loaded as Python source into a Colab cell in their original project tree. See the [driver inventory](SOURCE_INVENTORY.md#phase-3-recovered-colab-source) for the exact source, checkpoint and output lineage. Use a writable copy of the archive for original experiment cells. Full GPU retraining and benchmark reruns require separate author approval.

The local adapter reruns the original plotting logic against the read-only archive path. It redirects outputs and suppresses the Colab mount, inline previews and file download. The Figure 5 correction reads and packages the existing simplified Figure 4 files. Install `CairoSVG` and `lxml` for the six-panel variant. Use a different output directory for each variant.

```sh
for cell in figures_main_v2 figures_main_v3 figures_supplementary_s01_s12 \
    figures_4_5_29g_27 figure5_simplified_correction figure4_chemical_quality \
    figures_4_5_final_six_panel; do
  python scripts/replay_original_figures.py "$cell" "$AMG_ARCHIVE_ROOT" \
    "outputs/colab-figures/$cell" || exit
done
```

Replay the archived Step 4D diversity tables with `python scripts/replay_original_figures.py step4d_readonly_diversity "$AMG_ARCHIVE_ROOT" outputs/step4d-diversity`. The recovered cell verifies matched anchors and reaggregates the eight frozen methods.

Use [the figure and table crosswalk](FIGURE_TABLE_REPRODUCTION.csv) for the status of each requested publication ID. Rendering a historical variant establishes reproducibility for that variant. Final-edition correspondence requires the designated manuscript and SI.


## Mode A · Recompute from experimental records

Use a local directory containing the authorized experimental artifacts. The manifest records paths relative to the research root and SHA-256 values. Scientific records are read as streams and compressed rows are decompressed on demand.

```sh
mkdir -p outputs
amortized-molgen audit "$AMG_ARCHIVE_ROOT" --output outputs/results.json
AMG_ARCHIVE_ROOT="$AMG_ARCHIVE_ROOT" \
  AMG_ZINC_CSV="$RAW_ZINC_CSV" \
  AMG_VERIFY_CHECKPOINTS=1 AMG_EXACT_CHEMISTRY=1 AMG_VERIFY_LATENTS=1 \
  python -m pytest tests/regression -v
```

The raw source rebuild uses the original ZINC CSV and the original graph eligibility rule. The canonicalization test performs a separate source and product identity rebuild. Locked model checks load the epoch-three CVAE and original Module 21 MLP strictly on CPU after verifying the bytes. The benchmark totals reaggregate the 2,500-attempt-per-request records and per-request timing measurements. Biological properties and experimental validation are outside these archive analyses.

For one analysis use `--analysis NAME`. The scientific regression report identifies the calculations that replay archived labels and the calculations that reevaluate molecular strings.

### Matched-depth and returned-string diagnostics

```sh
amortized-molgen audit "$AMG_ARCHIVE_ROOT" --analysis matched_depth \
  --analysis failure_modes --output outputs/phase2-archival-analyses.json
```

The matched-depth replay verifies the Module 26 compressed archive SHA-256. It keeps the 50,000 `B_fixed_MLP` attempts in archive order, samples 200 attempts without replacement per request in 1,000 repetitions, and uses a single NumPy `default_rng(20261231)` stream in arm, requested motif, repetition order. Each sampled attempt stays in the denominator. Qualified canonical identities count once within each request and repetition. The reported central 95% range spans the 2.5th and 97.5th percentiles of the repetition yields. Cohort membership and chemical qualification use the archived flags. A separate `--analysis source_positivity` checks the source labels against the graph inventory. All four aggregate means and intervals matched the supplied references. Verification against the 40 external per-motif reference rows is pending.

The returned-string analysis independently parses and sanitizes the 25,000 returned strings or empty attempts for each of Graph DiT and CVAE–MLP. Its regression compares the complete diagnostic counts with the archived Module 30C report. The historical screen's failure reasons remain a separate recorded field.

### Figures

```sh
scripts/reproduce_figures.sh "$AMG_ARCHIVE_ROOT" "$FIGURE1_INPUTS" outputs/figures
AMG_FIGURE1_INPUTS="$FIGURE1_INPUTS" AMG_FIGURE1_OUTPUT=outputs/figure1 \
  python -m amortized_molgen.visualization.figure1
```

The first command exports the archived SVGs for Figures 1–5 and S1–S12 and renders the available archive-based variants of Figures 2–5. Final panel and layout equivalence for Figures 2–5 is pending. Figure 5 in the earlier local manuscript covers O/S adaptation, and the archive renderer covers common-origin structures. The second command reconstructs the author-staged Figure 1 from the 2D depictions, graph tensors, molecular records, 3D views and integrity manifest. Its SVG, PDF, PNG and TIFF match the supplied exports byte-for-byte. Use RDKit 2024.09.6, Matplotlib 3.11.2 and the historical fonts. Run with `PYTHONPATH=src` and the historical Python interpreter for this isolated artwork workflow.

To ray-trace the historical publication conformers, stage the five SDFs and `provenance/conformer_generation.csv` in a writable copy with the original relative layout. Point `AMG_FIGURE1_INPUTS` to that copy. Run `python -m amortized_molgen.visualization.render_molecules --publication` with `PYMOL_PYTHON` set to a PyMOL-enabled interpreter when needed. Omitting `--publication` regenerates identities, conformers and standard ray-traced views using the Figure 1 source records in that writable copy. Review the archived audit inputs before executing that path. The model’s non-isomeric representation and the visualization’s specified stereochemistry serve separate purposes.

### Tables

```sh
python -m amortized_molgen.visualization.tables recompute-main \
  "$AMG_ARCHIVE_ROOT" outputs/Table1_recomputed.csv
python -m amortized_molgen.visualization.tables historical \
  "$SUPPLEMENTARY_DOCX" outputs/historical-tables
```

The table command accepts an authorized manuscript or supplement DOCX and extracts numbered tables, omitting one-cell equation numbering. The Phase 1 snapshot has S1–S19. The author-reported final SI has S1–S34. The designated latest document was absent, so the final numbering, computational table classifications and source cross-references remain pending. Use the [item mapping](MANUSCRIPT_MAPPING.csv) for the verified scope of each entry.

## Mode B · Original models, training and generation

Use the specified epoch-three CVAE, Module 21 MLP and selected ring-first policy in [historical.json](../configs/historical.json). Do not substitute a later checkpoint. The selected epoch reflects the historical run and does not establish optimality.

1. Preprocess the original ZINC CSV with `amortized-molgen preprocess INPUT_CSV OUTPUT_ROOT`. The full graph arrays require several gigabytes of RAM and local storage.
2. Use the molecule-level split and condition-expansion modules with the archive’s locked profile and settings. The training-policy and PyTorch data interfaces retain the original loss-weight and sampler contracts.
3. Locate the original training drivers using the [source inventory](SOURCE_INVENTORY.md) and [manuscript mapping](MANUSCRIPT_MAPPING.csv). The recovered model and optimization modules provide component-level entry points. Full training orchestration and GPU reruns still require the original drivers, input banks, checkpoints and environment.
4. Use `examples/generate_from_starts.py` for checkpoint-based inference. Supply the authorized normalization and start coordinates explicitly.
5. Use the archived REINVENT4 and Graph DiT drivers in their recorded dependency environments. Graph DiT generation must restore training timestep scale and use the archived atom/bond vocabulary and node-count distribution. Benchmark replay on the original A100 hardware remains separate from the CPU regression suite.

### Environments

- **Linux CPU** uses the standard venv setup and CPU-only PyTorch installed first. The GitHub Actions definition documents these commands.
- **macOS** uses the working conda-forge RDKit build for the historical CPU tests. Figure 1 uses the separate PyMOL-enabled Python when ray-tracing.
- **Google Colab** needs a supplied read-only data root and a separate output root. Original one-cell launcher behavior is described in the inventory. The installable package does not mount Google Drive.
- **NVIDIA GPU** requires matching PyTorch/CUDA and Graph DiT dependencies for the intended study. Module 29G records torch 2.14.1+cu130, CUDA 13.0, RDKit 2026.09.3 and torch-molecule 0.2.1. Those pins describe the archived run, with portable minimum versions declared separately in the package.
