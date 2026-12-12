
# ============================================================================
# STEP 4A — INDEPENDENT CHEMBL 37 OXO/THIO HETEROCYCLE DATASET AUDIT
# SINGLE GOOGLE COLAB CELL — ALL EXPERIMENTAL LOGIC INCLUDED
# Original ZINC source is read-only.
# This REPLACES the internal ZINC-only Step 4A audit.
# Does not train, adapt, optimize, decode, or inspect test performance.
# ============================================================================

from __future__ import annotations

import os
import sys
import json
import hashlib
import subprocess
import time
import gzip

from pathlib import Path
from collections import Counter

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from IPython.display import display
from google.colab import drive

try:
    from rdkit import Chem, rdBase
    from rdkit.Chem.Scaffolds import MurckoScaffold
except ImportError:
    subprocess.check_call([
        sys.executable, "-m", "pip", "install", "-q", "rdkit"
    ])
    from rdkit import Chem, rdBase
    from rdkit.Chem.Scaffolds import MurckoScaffold


# ============================================================================
# 1. PROJECT CONFIGURATION
# ============================================================================

ROOT = Path(
    "/content/drive/MyDrive/gen_CADD_data/"
    "druglike_CVAE_WGAN_motifseeded_MANUSCRIPT_FINAL"
)

if not ROOT.is_dir():
    drive.mount("/content/drive")

assert ROOT.is_dir(), f"Missing Drive project: {ROOT}"

SOURCE = (
    ROOT
    / "MULTIMOTIF_PACKAGE_PREPROCESSING_V1"
    / "PREPROCESSING_graph_arrays.npz"
)

LIBRARY = (
    ROOT
    / "MULTIMOTIF_GENERATOR_PACKAGE"
    / "src"
)

OUT = (
    ROOT
    / "MULTIMOTIF_STEP4A_CHEMBL37_OXO_THIO_EXTERNAL_AUDIT_V1"
)

DATA = ROOT / "MULTIMOTIF_PUBLIC_DATA_CHEMBL37"

OUT.mkdir(parents=True, exist_ok=True)
DATA.mkdir(parents=True, exist_ok=True)

assert LIBRARY.is_dir(), f"Original package missing: {LIBRARY}"

sys.path.insert(0, str(LIBRARY))

from multimotif_generator import preprocessing


# Fixed public release. Do not silently change to "latest".
CHEMBL_URL = (
    "https://ftp.ebi.ac.uk/pub/databases/chembl/"
    "ChEMBLdb/releases/chembl_37/"
    "chembl_37_chemreps.txt.gz"
)

CHEMBL_FILE = DATA / "chembl_37_chemreps.txt.gz"

RELEASE = 37
CHUNK_ROWS = 50000

# Requested external anchor candidates per target.
# This is not yet a molecular generation budget.
TARGET_SAMPLE = 1000
MIN_EXTERNAL_SAMPLE = 200

SEED = 42037

ALLOWED = {
    "C", "O", "S", "F", "Cl", "Br", "I"
}

TARGETS = (
    "oxo_any_ring",
    "oxo_aromatic_five",
    "oxo_fused_aromatic",
    "oxo_saturated_five",
    "oxo_saturated_six",
    "oxo_dioxa_five",
    "thio_any_ring",
    "thio_aromatic_five",
    "thio_saturated_five",
    "thio_saturated_six",
)

assert len(TARGETS) == 10


# ============================================================================
# 2. FROZEN SOURCE VERIFICATION
# ============================================================================

def sha256(path):

    digest = hashlib.sha256()

    with open(path, "rb") as stream:
        for block in iter(
            lambda: stream.read(4 * 1024 * 1024),
            b"",
        ):
            digest.update(block)

    return digest.hexdigest()


def atomic_json(data, path):

    temp = path.with_name(path.name + ".tmp")

    temp.write_text(
        json.dumps(
            data,
            indent=2,
            sort_keys=True,
        ) + "\n"
    )

    os.replace(temp, path)


def atomic_csv(df, path):

    temp = path.with_name(path.name + ".tmp")

    df.to_csv(
        temp,
        index=False,
        compression=(
            "gzip" if path.suffix == ".gz"
            else None
        ),
    )

    os.replace(temp, path)


assert SOURCE.is_file(), (
    f"Missing original ZINC source: {SOURCE}"
)

EXPECTED_SOURCE_SHA = (
    "59a0be670e2d3aafc70e430cacc2fba2364600db17db75c574e130d73d1848bd"
)

assert sha256(SOURCE) == EXPECTED_SOURCE_SHA, (
    "Original ZINC source identity changed."
)

with np.load(
    SOURCE,
    allow_pickle=False,
) as arrays:

    source_smiles = set(
        arrays["graph_key_smiles"]
        .astype(str)
        .tolist()
    )

assert len(source_smiles) >= 90000

print("=" * 78)
print("STEP 4A — CHEMBL 37 EXTERNAL GENERALIZATION AUDIT")
print("=" * 78)

print("Original ZINC identities:", len(source_smiles))
print("External source: ChEMBL 37")
print("Targets:", len(TARGETS))
print("Output:", OUT)
print("=" * 78)


# ============================================================================
# 3. ORIGINAL SOURCE SCAFFOLD REFERENCE
# ============================================================================

ref_file = (
    OUT / "ORIGINAL_SOURCE_SCAFFOLDS.txt.gz"
)

ref_meta = (
    OUT / "ORIGINAL_SOURCE_SCAFFOLDS.meta.json"
)

cache_valid = (
    ref_file.exists()
    and ref_meta.exists()
    and json.loads(
        ref_meta.read_text()
    ).get("source_sha256") == sha256(SOURCE)
)

if cache_valid:

    with gzip.open(ref_file, "rt") as stream:

        source_scaffolds = {
            line.strip()
            for line in stream
            if line.strip()
        }

else:

    source_scaffolds = set()

    for j, sm in enumerate(source_smiles, 1):

        mol = Chem.MolFromSmiles(sm)

        if mol is None:
            continue

        scaffold = (
            MurckoScaffold.MurckoScaffoldSmiles(
                mol=mol
            )
        )

        if scaffold:
            source_scaffolds.add(scaffold)

        if j % 30000 == 0:

            print(
                "Reference scaffolds:",
                j,
                "/",
                len(source_smiles),
                flush=True,
            )

    temp = ref_file.with_name(
        ref_file.name + ".tmp"
    )

    with gzip.open(temp, "wt") as stream:

        for scaffold in sorted(source_scaffolds):
            stream.write(scaffold + "\n")

    os.replace(temp, ref_file)

    atomic_json(
        {
            "source_sha256": sha256(SOURCE),
            "molecules": len(source_smiles),
            "scaffolds": len(source_scaffolds),
        },
        ref_meta,
    )

assert len(source_scaffolds) > 1000

print(
    "Original Murcko scaffolds:",
    len(source_scaffolds),
)


# ============================================================================
# 4. DOWNLOAD OFFICIAL CHEMBL 37 STRUCTURES
# ============================================================================

if (
    not CHEMBL_FILE.is_file()
    or CHEMBL_FILE.stat().st_size < 100_000_000
):

    print(
        "Downloading ChEMBL 37 chemical representations..."
    )

    subprocess.run(
        [
            "curl",
            "-fL",
            "-C", "-",
            "--retry", "6",
            "--retry-delay", "5",
            "--connect-timeout", "40",
            "-o", str(CHEMBL_FILE),
            CHEMBL_URL,
        ],
        check=True,
    )

assert CHEMBL_FILE.stat().st_size > 100_000_000, (
    "ChEMBL download absent or incomplete."
)

# Validate gzip data including end-of-file CRC.

try:

    with gzip.open(CHEMBL_FILE, "rb") as stream:

        while stream.read(4 * 1024 * 1024):
            pass

except (OSError, EOFError):

    print(
        "Corrupt gzip detected; downloading a fresh copy.",
        flush=True,
    )

    CHEMBL_FILE.unlink(missing_ok=True)

    subprocess.run(
        [
            "curl",
            "-fL",
            "--retry", "6",
            "--retry-delay", "5",
            "--connect-timeout", "40",
            "-o", str(CHEMBL_FILE),
            CHEMBL_URL,
        ],
        check=True,
    )

    with gzip.open(CHEMBL_FILE, "rb") as stream:

        while stream.read(4 * 1024 * 1024):
            pass


CHEMBL_SHA = sha256(CHEMBL_FILE)

print(
    "ChEMBL 37 compressed size:",
    round(CHEMBL_FILE.stat().st_size / 1e6, 1),
    "MB",
)

print("ChEMBL SHA256:", CHEMBL_SHA)


# ============================================================================
# 5. EXPERIMENTAL PROVENANCE LOCK
# ============================================================================

provenance = {
    "experiment": (
        "Step 4A independent oxo/thio "
        "heterocycle external-data audit"
    ),

    "dataset": (
        "ChEMBL chemical representations release 37"
    ),

    "url": CHEMBL_URL,

    "compressed_sha256": CHEMBL_SHA,

    "source_graph_sha256": sha256(SOURCE),

    "original_zinc_molecules": len(source_smiles),

    "original_zinc_scaffolds": len(source_scaffolds),

    "standardization": (
        "Original project RDKit cleanup_parent_uncharge "
        "and stereo-free canonical identity"
    ),

    "strict_element_vocabulary": sorted(ALLOWED),

    "heavy_atom_range": [3, 37],

    "no_N_anywhere": True,

    "mixed_oxygen_sulfur_ring_families_excluded": True,

    "ten_target_names": list(TARGETS),

    "external_sample_per_target_requested": TARGET_SAMPLE,

    "sample_seed": SEED,

    "study_phase": (
        "External candidate audit only. "
        "No model-test performance evaluated."
    ),

    "license_note": (
        "ChEMBL CC BY-SA 3.0. Retain release attribution "
        "and review redistribution obligations."
    ),

    "rdkit_version": rdBase.rdkitVersion,

    "package_preprocessing_sha256": sha256(
        Path(preprocessing.__file__)
    ),
}

lock_path = OUT / "STEP4A_SOURCE_LOCK.json"

if lock_path.exists():

    assert json.loads(
        lock_path.read_text()
    ) == provenance, (
        "Source/protocol changed. "
        "Use a new output directory."
    )

else:

    atomic_json(
        provenance,
        lock_path,
    )


# ============================================================================
# 6. OXO / THIO HETEROCYCLE CLASSIFICATION
# ============================================================================

def motif_bits(mol):

    atoms = list(mol.GetAtoms())

    elements = {
        atom.GetSymbol()
        for atom in atoms
    }

    if not elements.issubset(ALLOWED):
        return None

    if any(
        atom.GetSymbol() == "N"
        for atom in atoms
    ):
        return None

    if not (
        3 <= mol.GetNumHeavyAtoms() <= 37
    ):
        return None

    rings = [
        frozenset(ring)
        for ring in mol.GetRingInfo().AtomRings()
    ]

    if not rings:
        return None

    ring_atoms = frozenset().union(*rings)

    ring_elements = {
        atoms[index].GetSymbol()
        for index in ring_atoms
    }

    has_o = "O" in ring_elements
    has_s = "S" in ring_elements

    # Require O-ring or S-ring chemistry, but not both.
    if has_o == has_s:
        return None

    def includes(ring, symbol):

        return any(
            atoms[index].GetSymbol() == symbol
            for index in ring
        )

    def single_bond_ring(ring):

        return all(
            mol.GetBondBetweenAtoms(a, b).GetBondType()
            == Chem.BondType.SINGLE

            for a in ring
            for b in ring

            if a < b
            and mol.GetBondBetweenAtoms(a, b) is not None
        )

    def aromatic_five(ring, symbol):

        return (
            len(ring) == 5
            and includes(ring, symbol)
            and all(
                atoms[index].GetIsAromatic()
                for index in ring
            )
        )

    def fused_six_carbon_aromatic(ring):

        return any(
            len(other_ring) == 6
            and len(
                ring.intersection(other_ring)
            ) >= 2
            and all(
                atoms[index].GetSymbol() == "C"
                and atoms[index].GetIsAromatic()

                for index in other_ring
            )

            for other_ring in rings
            if other_ring != ring
        )

    if has_o:

        oxygen_rings = [
            ring
            for ring in rings
            if includes(ring, "O")
        ]

        aromatic_rings = [
            ring
            for ring in oxygen_rings
            if aromatic_five(ring, "O")
        ]

        return (
            1,

            bool(aromatic_rings),

            any(
                fused_six_carbon_aromatic(ring)
                for ring in aromatic_rings
            ),

            any(
                len(ring) == 5
                and single_bond_ring(ring)
                for ring in oxygen_rings
            ),

            any(
                len(ring) == 6
                and single_bond_ring(ring)
                for ring in oxygen_rings
            ),

            any(
                len(ring) == 5
                and sum(
                    atoms[index].GetSymbol() == "O"
                    for index in ring
                ) >= 2
                for ring in oxygen_rings
            ),

            0, 0, 0, 0,
        )

    sulfur_rings = [
        ring
        for ring in rings
        if includes(ring, "S")
    ]

    aromatic_rings = [
        ring
        for ring in sulfur_rings
        if aromatic_five(ring, "S")
    ]

    return (
        0, 0, 0, 0, 0, 0,

        1,

        bool(aromatic_rings),

        any(
            len(ring) == 5
            and single_bond_ring(ring)
            for ring in sulfur_rings
        ),

        any(
            len(ring) == 6
            and single_bond_ring(ring)
            for ring in sulfur_rings
        ),
    )


# ============================================================================
# 7. STREAMING CHEMBL PROCESSING
# ============================================================================

CHUNKS = OUT / "SOURCE_CHUNKS"
CHUNKS.mkdir(exist_ok=True)

file_parts = []

metrics = Counter()

start_time = time.time()

iterator = pd.read_csv(
    CHEMBL_FILE,
    compression="gzip",
    sep="\t",
    dtype=str,
    usecols=[
        "chembl_id",
        "canonical_smiles",
    ],
    chunksize=CHUNK_ROWS,
    keep_default_na=False,
    on_bad_lines="error",
)

for block, df in enumerate(iterator):

    output_path = (
        CHUNKS / f"eligible_{block:04d}.csv.gz"
    )

    meta_path = (
        CHUNKS / f"eligible_{block:04d}.json"
    )

    if (
        output_path.exists()
        and meta_path.exists()
    ):

        meta = json.loads(
            meta_path.read_text()
        )

        valid_cache = (
            meta.get("raw_sha256") == CHEMBL_SHA

            and meta.get("n_input") == len(df)

            and meta.get("output_sha256")
            == sha256(output_path)
        )

        if valid_cache:

            file_parts.append(output_path)

            metrics.update(
                meta["counts"]
            )

            print(
                f"REUSED {block:03d}, "
                f"input rows {len(df):,}",
                flush=True,
            )

            continue

    records_chunk = []
    counts = Counter()

    counts["raw_rows"] = len(df)

    for chembl_id, raw in df[
        ["chembl_id", "canonical_smiles"]
    ].itertuples(index=False, name=None):

        if not raw:

            counts["empty_smiles"] += 1
            continue

        # Fast prefilter: nitrogen-free chemistry.
        if "N" in raw or "n" in raw:

            counts["nitrogen_string_prefilter"] += 1
            continue

        try:

            mol = Chem.MolFromSmiles(raw)

            if mol is None:

                counts["unparseable"] += 1
                continue

            standardized, status, _ = (
                preprocessing.standardize_mol(
                    mol,
                    "cleanup_parent_uncharge",
                )
            )

            if (
                status != "ok"
                or standardized is None
            ):

                counts["failed_standardization"] += 1
                continue

            bits = motif_bits(standardized)

            if bits is None:

                counts["outside_O_S_domain"] += 1
                continue

            canonical = (
                preprocessing.canonical_smiles(
                    standardized,
                    isomeric=False,
                )
            )

            if not canonical:

                counts["no_canonical_smiles"] += 1
                continue

            scaffold = (
                MurckoScaffold.MurckoScaffoldSmiles(
                    mol=standardized
                )
            )

            exact_overlap = (
                canonical in source_smiles
            )

            scaffold_overlap = bool(
                scaffold
                and scaffold in source_scaffolds
            )

            counts["eligible_chembl_records"] += 1

            counts[
                "source_exact_overlap_records"
            ] += int(exact_overlap)

            counts[
                "source_scaffold_overlap_records"
            ] += int(scaffold_overlap)

            records_chunk.append(
                (
                    chembl_id,
                    canonical,
                    scaffold,
                    int(exact_overlap),
                    int(scaffold_overlap),
                    *[int(value) for value in bits],
                )
            )

        except Exception:

            counts["processing_exceptions"] += 1
            continue

    out_df = pd.DataFrame(
        records_chunk,
        columns=(
            [
                "chembl_id",
                "canonical_smiles",
                "murcko_scaffold",
                "source_exact_overlap",
                "source_scaffold_overlap",
            ]
            + list(TARGETS)
        ),
    )

    atomic_csv(
        out_df,
        output_path,
    )

    atomic_json(
        {
            "raw_sha256": CHEMBL_SHA,
            "n_input": len(df),
            "output_rows": len(out_df),
            "output_sha256": sha256(output_path),
            "counts": dict(counts),
        },
        meta_path,
    )

    file_parts.append(output_path)
    metrics.update(counts)

    print(
        f"COMPLETED {block:03d}: "
        f"{len(df):,} input; "
        f"{len(out_df):,} eligible; "
        f"{time.time() - start_time:.1f}s elapsed",
        flush=True,
    )


# ============================================================================
# 8. CANONICAL MOLECULAR DEDUPLICATION
# ============================================================================

assert metrics["raw_rows"] > 2_000_000, (
    "Unexpectedly incomplete ChEMBL data."
)

records = pd.concat(
    [
        pd.read_csv(
            path,
            compression="gzip",
            dtype={"chembl_id": str},
        )

        for path in file_parts
    ],
    ignore_index=True,
)

assert len(records) == (
    metrics["eligible_chembl_records"]
)

# One standardized stereochemistry-independent
# molecular identity per external record.

records = (
    records.drop_duplicates(
        subset=["canonical_smiles"],
        keep="first",
    )
    .copy()
)

records["source_exact_overlap"] = (
    records["source_exact_overlap"].astype(int)
)

records["source_scaffold_overlap"] = (
    records["source_scaffold_overlap"].astype(int)
)

# External candidates absent from the entire
# original ZINC molecular source.

novel = records.loc[
    records.source_exact_overlap.eq(0)
].copy()

# Stricter cohort additionally excludes Murcko scaffolds
# present anywhere in the original ZINC source.

scaffold_disjoint = novel.loc[
    novel.source_scaffold_overlap.eq(0)
].copy()


# ============================================================================
# 9. PER-TARGET EXTERNAL COVERAGE
# ============================================================================

def rank_key(chembl_id, smiles):

    value = f"{SEED}|{chembl_id}|{smiles}"

    return hashlib.blake2b(
        value.encode(),
        digest_size=12,
    ).hexdigest()


stats_rows = []
sample_rows = []

for target in TARGETS:

    all_target = records.loc[
        records[target].eq(1)
    ]

    target_exact_novel = novel.loc[
        novel[target].eq(1)
    ]

    target_scaf_novel = scaffold_disjoint.loc[
        scaffold_disjoint[target].eq(1)
    ]

    stats_rows.append(
        {
            "target": target,

            "chembl_unique_structures": len(
                all_target
            ),

            "exact_overlap_with_entire_zinc_source": int(
                all_target.source_exact_overlap.sum()
            ),

            "exact_novel_vs_entire_zinc_source": len(
                target_exact_novel
            ),

            "source_scaffold_overlap_among_exact_novel": int(
                target_exact_novel.source_scaffold_overlap.sum()
            ),

            "fully_source_scaffold_disjoint": len(
                target_scaf_novel
            ),

            "enough_exact_novel_for_1000": (
                len(target_exact_novel)
                >= TARGET_SAMPLE
            ),

            "enough_scaffold_disjoint_for_1000": (
                len(target_scaf_novel)
                >= TARGET_SAMPLE
            ),

            "minimum_external_gate_200": (
                len(target_exact_novel)
                >= MIN_EXTERNAL_SAMPLE
            ),
        }
    )

    # Exact-molecule-disjoint external cohort.

    if len(target_exact_novel) > 0:

        subset = target_exact_novel[
            [
                "chembl_id",
                "canonical_smiles",
                "murcko_scaffold",
                "source_scaffold_overlap",
            ]
        ].copy()

        subset["rank"] = [
            rank_key(chembl_id, smiles)

            for chembl_id, smiles in subset[
                ["chembl_id", "canonical_smiles"]
            ].itertuples(index=False, name=None)
        ]

        subset = (
            subset.sort_values(
                ["rank", "chembl_id"]
            )
            .head(TARGET_SAMPLE)
        )

        subset["requested_target"] = target
        subset["cohort"] = "source_exact_disjoint"

        sample_rows.append(subset)

    # Independent scaffold-disjoint external cohort.

    if len(target_scaf_novel) > 0:

        subset = target_scaf_novel[
            [
                "chembl_id",
                "canonical_smiles",
                "murcko_scaffold",
                "source_scaffold_overlap",
            ]
        ].copy()

        subset["rank"] = [
            rank_key(chembl_id, smiles)

            for chembl_id, smiles in subset[
                ["chembl_id", "canonical_smiles"]
            ].itertuples(index=False, name=None)
        ]

        subset = (
            subset.sort_values(
                ["rank", "chembl_id"]
            )
            .head(TARGET_SAMPLE)
        )

        subset["requested_target"] = target
        subset["cohort"] = "source_scaffold_disjoint"

        sample_rows.append(subset)


coverage = pd.DataFrame(stats_rows)

samples = (
    pd.concat(
        sample_rows,
        ignore_index=True,
    )

    if sample_rows

    else pd.DataFrame()
)


# ============================================================================
# 10. SAVE COMPLETE EXTERNAL DATA REGISTRIES
# ============================================================================

atomic_csv(
    records,
    OUT / "STEP4A_ALL_UNIQUE_OXO_THIO_CHEMBL37.csv.gz",
)

atomic_csv(
    novel,
    OUT / "STEP4A_SOURCE_EXACT_DISJOINT_CHEMBL37.csv.gz",
)

atomic_csv(
    scaffold_disjoint,
    OUT / "STEP4A_SOURCE_SCAFFOLD_DISJOINT_CHEMBL37.csv.gz",
)

atomic_csv(
    samples,
    OUT / "STEP4A_PRESELECTED_EXTERNAL_ANCHORS.csv.gz",
)

coverage.to_csv(
    OUT / "STEP4A_TARGET_COVERAGE.csv",
    index=False,
)


# ============================================================================
# 11. PUBLICATION-RESOLUTION COVERAGE FIGURES
# ============================================================================

fig, ax = plt.subplots(
    figsize=(12, 6)
)

y = np.arange(len(TARGETS))

ax.barh(
    y - 0.19,
    coverage["exact_novel_vs_entire_zinc_source"],
    height=0.36,
    label="Exact-molecule disjoint",
)

ax.barh(
    y + 0.19,
    coverage["fully_source_scaffold_disjoint"],
    height=0.36,
    label="Murcko-scaffold disjoint",
)

ax.set_yticks(y, TARGETS)
ax.invert_yaxis()

ax.set_xlabel(
    "Unique ChEMBL 37 molecules"
)

ax.set_title(
    "External O/S heterocycle coverage "
    "after full ZINC-source exclusion"
)

ax.legend()

fig.tight_layout()

for extension in ("png", "pdf"):

    fig.savefig(
        OUT / (
            f"STEP4A_EXTERNAL_TARGET_COVERAGE."
            f"{extension}"
        ),
        dpi=350,
        bbox_inches="tight",
    )

plt.show()
plt.close(fig)


# ============================================================================
# 12. FINAL SCIENTIFIC REPORT
# ============================================================================

report = {
    **provenance,

    "raw_chembl_counts": dict(metrics),

    "unique_standardized_chembl_oxothio": len(
        records
    ),

    "unique_exact_disjoint_chembl_oxothio": len(
        novel
    ),

    "unique_scaffold_disjoint_chembl_oxothio": len(
        scaffold_disjoint
    ),

    "per_target": stats_rows,

    "minimum_200_all_ten_gate": bool(
        coverage.minimum_external_gate_200.all()
    ),

    "full_1000_all_ten_exact_novel_gate": bool(
        coverage.enough_exact_novel_for_1000.all()
    ),

    "full_1000_all_ten_scaffold_disjoint_gate": bool(
        coverage.enough_scaffold_disjoint_for_1000.all()
    ),

    "analysis_boundary": (
        "ChEMBL 37 external molecular structure audit. "
        "This stage evaluates structure availability, "
        "exact molecular overlap, and scaffold overlap. "
        "No external molecular generation, model adaptation, "
        "model tuning, or performance evaluation is performed. "
        "The original pretrained CVAE may already contain "
        "related O/S heterocyclic chemistry. "
        "This establishes an external molecular source, "
        "not previously unseen elemental chemistry."
    ),
}

atomic_json(
    report,
    OUT / "STEP4A_COMPLETE_REPORT.json",
)

markdown = (
    "# Step 4A — ChEMBL 37 External Oxo/Thio Audit\n\n"

    + f"Frozen ZINC SHA256: "
    f"`{provenance['source_graph_sha256']}`\n\n"

    + f"ChEMBL compressed SHA256: "
    f"`{CHEMBL_SHA}`\n\n"

    + coverage.to_markdown(index=False)

    + "\n\n"

    + report["analysis_boundary"]

    + "\n\nChEMBL source license: CC BY-SA 3.0.\n"
)

(
    OUT / "STEP4A_COMPLETE_RESULTS.md"
).write_text(markdown)


# ============================================================================
# 13. DISPLAY FINAL RESULTS
# ============================================================================

print("\n" + "=" * 78)

print(
    "STEP 4A — INDEPENDENT EXTERNAL DATASET AUDIT COMPLETE"
)

print("=" * 78)

display(coverage)

print(
    "\nUnique eligible ChEMBL O/S molecules:",
    len(records),
)

print(
    "Exact-disjoint molecules:",
    len(novel),
)

print(
    "Scaffold-disjoint molecules:",
    len(scaffold_disjoint),
)

print(
    "\nAll 10 targets have at least "
    "200 exact-novel external molecules:",
    report["minimum_200_all_ten_gate"],
)

print(
    "All 10 targets can supply "
    "1,000 exact-novel external anchors:",
    report["full_1000_all_ten_exact_novel_gate"],
)

print(
    "All 10 targets can supply "
    "1,000 scaffold-disjoint external anchors:",
    report["full_1000_all_ten_scaffold_disjoint_gate"],
)

print(
    "\nExternal candidate registry:",
    OUT / "STEP4A_PRESELECTED_EXTERNAL_ANCHORS.csv.gz",
)

print("\nFinal report:")
print(OUT / "STEP4A_COMPLETE_RESULTS.md")

print("\nOutputs saved to:")
print(OUT)

print(
    "\nOriginal pretrained CVAE, optimizer teacher, "
    "and locked internal experiments remain unchanged."
)

print("=" * 78)
