# Environment compatibility

## RDKit Murcko scaffold reproduction

Run `python scripts/probe_rdkit_murcko.py` from the repository. The script imports RDKit directly and calls `Chem.MurckoDecompose` on pyridine (`c1ccncc1`). The expected canonical scaffold is `c1ccncc1`. The two failing wheels parse the molecule, then raise `RuntimeError: bad any cast` inside `Chem.MurckoDecompose`.

All four runs used macOS 27.2.1 (26B131), native arm64.

| Distribution and build | Python | RDKit runtime | Actual result |
| --- | --- | --- | --- |
| PyPI `cp311-cp311-macosx_11_0_arm64` | 3.11.18 | 2026.09.3 | `RuntimeError: bad any cast` |
| PyPI `cp314-cp314-macosx_11_0_arm64` | 3.14.6 | 2026.09.3 | `RuntimeError: bad any cast` |
| conda-forge `osx-arm64`, `py311h938412e_0` | 3.11.18 | 2026.09.3 | `c1ccncc1` |
| PyPI `cp311-cp311-macosx_11_0_arm64` | 3.11.18 | 2025.09.6 | `c1ccncc1` |

The same RDKit release and Python version give different results by distribution. The exception is reproducible without importing this repository and points to the macOS wheel build. An upstream report records the same failure in PyPI 2026.9.2 and discusses compiler flags. The audit did not isolate the particular compiler flag or rebuild the wheel. The package still uses the historical Murcko definition. [RDKit issue #9836](https://github.com/rdkit/rdkit/issues/9836), [PyPI release files](https://pypi.org/project/rdkit/2026.9.3/#files).

## Historical scientific reproduction on Apple Silicon

Reuse the already validated conda-forge environment where available. For a new native arm64 environment, select the exact RDKit build and confirm the scaffold probe before running the archive tests.

```sh
conda create -n amg-historical --override-channels -c conda-forge \
  --strict-channel-priority 'python=3.11.18' pip \
  'rdkit=2026.09.3=py311h938412e_0' 'numpy=2.4.6' 'pandas=2.3.3'
conda activate amg-historical
python -m pip install -e '.[development,visualization]'
python scripts/probe_rdkit_murcko.py
conda list rdkit
```

The archived working conda package has SHA-256 `01d1e94ad4dd6ec2651e015b559cd457e287aa9bf241e5af023ba70b49088e32`. Scientific CPU verification also used PyTorch 2.14.1 and scikit-learn 1.9.1. The conda build string is specific to macOS arm64. Figure 1 conformer and artwork replay uses the separate RDKit 2024.09.6 and PyMOL 3.1.8 setup described in the [reproduction guide](REPRODUCTION_GUIDE.md).

## Ordinary wheel installation on Apple Silicon

From the repository root, use a clean Python 3.11 environment with the verified PyPI RDKit wheel.

```sh
python3.11 -m venv .venv-use
source .venv-use/bin/activate
python -m pip install 'rdkit==2025.9.6' .
python -m pip check
python scripts/probe_rdkit_murcko.py
amortized-molgen --help
```

For a prebuilt package, substitute the path to the wheel for `.`. For a development install, append `-e '.[development,visualization]'` in place of `.`. This profile supports ordinary use. Use the conda-forge profile for archived numeric reproduction. On other platforms, use the standard dependencies and run the scaffold probe before chemistry workflows.

## General conda development environment

From the repository root, run `conda env create -f environment.yml` and `conda activate amortized-molgen`. The environment file uses the current available conda-forge dependencies. Use the pinned environment above for the historical verification profile.
