#!/usr/bin/env python3
"""Verify archived identities and render 2D structures and 3D visualization conformers."""

from __future__ import annotations

import argparse
import ast
import csv
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import shlex
import sys
from tempfile import TemporaryDirectory

ROOT = Path(os.environ.get("AMG_FIGURE1_INPUTS", "figure1-inputs")).resolve()
ASSETS = ROOT / "assets"
ARCHIVE = ASSETS / "archive"
PROVENANCE = ROOT / "provenance"
SEED = 713029
PUBLICATION_SIZE = (1800, 1440)
PUBLICATION_RENDERS = ASSETS / "molecules_3d_publication"
ATOM_COLORS = {
    "C": "#484F53",
    "H": "#F0EEE7",
    "N": "#275891",
    "O": "#B94140",
    "S": "#B39038",
    "F": "#74A661",
    "Cl": "#558649",
    "Br": "#964837",
    "I": "#704D93",
    "P": "#CD824B",
    "B": "#C58E79",
    "Si": "#B79476",
}
MOTIFS = {
    "aromatic_n": "Aromatic N",
    "pyridine": "Pyridine",
    "pyrimidine": "Pyrimidine",
    "diazine": "Diazine",
    "triazine": "Triazine",
    "azole": "Azole",
    "n_rich": "Broad N-rich",
    "strict_n_rich": "Strict N-rich",
    "n_rich_diazine": "N-rich diazine",
    "fused_aza": "Fused aza",
}
MLP_ROWS = (27, 25013)
M30_MEMBERS = {
    "SOURCE_CANONICALIZATION.csv.gz": "30A_CANONICALIZATION/",
    "MODULE21_NOVELTY_AUDIT.csv.gz": "30A_CANONICALIZATION/",
    "FIGURE5_SOURCE_ORIGINAL_RECORD.csv": "30A_CANONICALIZATION/",
    "FIGURE5_CHEMISTRY_AUDIT.csv": "30B_CHEMICAL_QUALITY/",
    "FIXED_INITIALIZATION_STARTS.npz": "30F_INITIALIZATION_CONTROL/",
    "LOCKED_CONFIG.json": "",
}


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_rows(name):
    path = ARCHIVE / name
    opener = gzip.open if name.endswith(".gz") else open
    with opener(path, "rt", newline="") as stream:
        return list(csv.DictReader(stream))


def write_rows(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        writer.writerows(rows)


def load_preprocessing():
    """Load the archived functions and constants used for the identity audit.

    The archive also contains Colab installation and data-writing entry points.
    Extract only the original graph and motif code here.
    """
    import numpy as np
    from rdkit import Chem
    from types import SimpleNamespace

    funcs = {
        "is_aromatic_n",
        "order_ring_cycle",
        "shortest_cyclic_distance",
        "aromatic_ring_records",
        "motif_summary_from_mol",
        "motif_labels_from_summary",
        "graph_eligibility",
        "mol_to_graph",
    }
    constants = {
        "MOTIF_NAMES",
        "N_RICH_MIN_TOTAL_N",
        "STRICT_N_RICH_MIN_TOTAL_N",
        "STRICT_N_RICH_MIN_AROMATIC_N",
        "ATOM_TYPES",
        "ATOM_TO_IDX",
        "PAD_IDX",
        "UNK_IDX",
        "BOND_CHANNELS",
        "BOND_TYPE_TO_CHANNEL",
    }
    path = ARCHIVE / "preprocessing_step.py"
    parsed = ast.parse(path.read_text())
    selected = []
    for node in parsed.body:
        if isinstance(node, ast.FunctionDef) and node.name in funcs:
            selected.append(node)
        elif isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            if node.targets[0].id in constants:
                selected.append(node)
        elif isinstance(node, ast.AnnAssign) and node.target.id in constants:
            selected.append(node)
    config = SimpleNamespace(
        **json.loads((ARCHIVE / "PREPROCESSING_config.json").read_text())
    )
    ns = {"Chem": Chem, "np": np, "CONFIG": config}
    code = ast.Module(
        body=[ast.parse("from __future__ import annotations").body[0], *selected],
        type_ignores=[],
    )
    exec(compile(code, str(path), "exec"), ns)
    return ns, config


def select_identities():
    import numpy as np
    from rdkit import Chem
    from rdkit.Chem import Crippen, Descriptors, Lipinski, QED

    pre, cfg = load_preprocessing()
    source = {
        int(r["graph_index"]): r["original_graph_key"]
        for r in read_rows("SOURCE_CANONICALIZATION.csv.gz")
    }
    size = json.loads((ARCHIVE / "PREPROCESSING_manifest.json").read_text())
    assert len(source) == size["stage_counts"]["graph_dataset_rows"] == 93_814
    assert set(source) == set(range(len(source)))
    source_keys = set(source.values())
    figprov = json.loads((ARCHIVE / "Figure_provenance.json").read_text())
    for name in ("Figure5_selected_molecules.csv", "Figure5_molecular_identities.json"):
        assert sha256(ARCHIVE / name) == figprov["outputs"][name]
    assert (
        sha256(ARCHIVE / "FIGURE5_CHEMISTRY_AUDIT.csv")
        == figprov["inputs"]["chem5"]["sha256"]
    )
    assert (
        sha256(ARCHIVE / "Figure5_actual_molecular_structures.csv")
        == figprov["inputs"]["old5"]["sha256"]
    )

    (origin,) = read_rows("FIGURE5_SOURCE_ORIGINAL_RECORD.csv")
    attempted = {
        int(r["row_index"]): r
        for r in read_rows("MODULE21_NOVELTY_AUDIT.csv.gz")
        if int(r["row_index"]) in MLP_ROWS
    }
    source_graph = int(origin["graph_index"])
    assert source[source_graph] == origin["graph_key_smiles"]
    raw_orig = {
        "file": "FIGURE5_SOURCE_ORIGINAL_RECORD.csv",
        "key": f"source_index={origin['source_index']}",
        "smiles": origin["canonical_standardized_isomeric"],
        "raw": origin["smiles_raw"],
    }
    choices = [
        {
            "name": "common_origin",
            "role": "ZINC source and Module 27 common origin",
            "archive": raw_orig["file"],
            "record": raw_orig["key"],
            "graph_index": source_graph,
            "archive_smiles": raw_orig["smiles"],
            "raw_source_smiles": raw_orig["raw"],
            "render_3d": True,
        }
    ]
    identifiers = {
        row["canonical_identity"]
        for row in json.loads(
            (ARCHIVE / "Figure5_molecular_identities.json").read_text()
        )
    }
    audit = {r["motif"]: r for r in read_rows("FIGURE5_CHEMISTRY_AUDIT.csv")}
    old = {r["motif"]: r for r in read_rows("Figure5_actual_molecular_structures.csv")}
    fig_products = read_rows("Figure5_selected_molecules.csv")
    assert len(fig_products) == 10
    assert [r["motif"] for r in fig_products] == list(MOTIFS)
    assert len({r["smiles"] for r in fig_products}) == 10
    assert identifiers <= {
        origin["graph_key_smiles"],
        *(r["smiles"] for r in fig_products),
    }
    for seq, idx in enumerate(MLP_ROWS, 1):
        row = attempted[idx]
        assert row["method"] == "direct_residual_mlp" and row["split"] == "test"
        assert all(
            row[field] == "True"
            for field in (
                "valid",
                "tier1",
                "novel",
                "quality",
                "tier3",
                "novelty_only_requalified",
            )
        )
        graph = int(row["anchor_graph_index"])
        assert source[graph] == row["anchor_smiles"]
        choices.extend(
            [
                {
                    "name": f"source_{seq}",
                    "role": "ZINC source graph",
                    "archive": "MODULE21_NOVELTY_AUDIT.csv.gz",
                    "record": f"row_index={idx}; anchor_smiles",
                    "graph_index": graph,
                    "archive_smiles": row["anchor_smiles"],
                    "render_3d": True,
                },
                {
                    "name": f"student_{seq}",
                    "role": "Frozen CVAE–MLP product",
                    "archive": "MODULE21_NOVELTY_AUDIT.csv.gz",
                    "record": f"row_index={idx}; smiles",
                    "graph_index": graph,
                    "motif": row["target"],
                    "archive_smiles": row["smiles"],
                    "render_3d": True,
                },
            ]
        )
    for row in fig_products:
        motif, smiles = row["motif"], row["smiles"]
        assert row["anchor_id"] == "30082" and int(row["source_graph"]) == source_graph
        assert row["source_smiles"] == source[source_graph]
        assert row["method"] == "D_prototype_residual_FiLM"
        assert all(
            row[key] == "True"
            for key in ("valid", "hit", "quality", "qualified", "source_novel")
        )
        assert row[f"observed_{motif}"] == "True"
        assert (
            smiles
            == audit[motif]["archived_smiles"]
            == old[motif]["verified_canonical_smiles"]
        )
        assert audit[motif]["drug_like_original_gate"] == "True"
        choices.append(
            {
                "name": f"motif_{motif}",
                "role": "Module 27 prototype-assisted product",
                "archive": "Figure5_selected_molecules.csv",
                "record": f"anchor_id=30082; motif_idx={row['motif_idx']}; smiles",
                "graph_index": source_graph,
                "motif": motif,
                "archive_smiles": smiles,
                "donor_bank_novel": row["donor_bank_novel"],
                "selected_donor_match": row["selected_donor_match"],
                "render_3d": False,
            }
        )
    for spec in choices:
        mol = Chem.MolFromSmiles(spec["archive_smiles"])
        assert mol is not None and len(Chem.GetMolFrags(mol)) == 1, spec
        spec["canonical_isomeric_smiles"] = Chem.MolToSmiles(mol, isomericSmiles=True)
        spec["graph_key_smiles"] = Chem.MolToSmiles(mol, isomericSmiles=False)
        spec["atom_count"] = mol.GetNumAtoms()
        spec["archive_sha256"] = sha256(ARCHIVE / spec["archive"])
        labels = pre["motif_labels_from_summary"](pre["motif_summary_from_mol"](mol))
        spec["observed_motifs"] = " | ".join(
            MOTIFS[k] for k, hit in labels.items() if hit
        )
        if spec.get("motif"):
            motif = spec["motif"]
            assert labels[motif], (spec, labels)
            spec["requested_condition"] = MOTIFS[motif]
            assert spec["graph_key_smiles"] not in source_keys, spec
            props = {
                "qed": QED.qed(mol),
                "mw": Descriptors.MolWt(mol),
                "logp": Crippen.MolLogP(mol),
                "hbd": Lipinski.NumHDonors(mol),
                "hba": Lipinski.NumHAcceptors(mol),
            }
            assert props["qed"] >= 0.25 and props["mw"] <= 500 and props["logp"] <= 5
            assert props["hbd"] <= 5 and props["hba"] <= 10, spec
            spec.update(props)
        else:
            assert spec["graph_key_smiles"] == source[spec["graph_index"]], spec
    source_mol = Chem.MolFromSmiles(choices[0]["archive_smiles"])
    bonds, atoms = pre["mol_to_graph"](source_mol, cfg)
    assert bonds.shape == (37, 37, 5) and atoms.shape == (37, 13)
    np.savez_compressed(
        ASSETS / "source_graph_8031.npz",
        bond_channels=bonds,
        atom_channels=atoms,
        displayed_atom_count=source_mol.GetNumAtoms(),
    )
    write_rows(PROVENANCE / "molecular_identities.csv", choices)
    return choices, pre


def write_depiction(mol, stem):
    from rdkit import Chem
    from rdkit.Chem import rdDepictor
    from rdkit.Chem.Draw import rdMolDraw2D

    rdDepictor.SetPreferCoordGen(stem != "motif_n_rich_diazine")
    copy = Chem.Mol(mol)
    rdDepictor.Compute2DCoords(copy)
    drawer = rdMolDraw2D.MolDraw2DSVG(480, 300)
    opts = drawer.drawOptions()
    opts.clearBackground = False
    opts.padding = 0.075
    opts.bondLineWidth = 3.9
    opts.minFontSize = 38
    opts.maxFontSize = 64
    opts.baseFontSize = 0.72
    colors = {
        Chem.GetPeriodicTable().GetAtomicNumber(element): tuple(
            int(color[i : i + 2], 16) / 255 for i in (1, 3, 5)
        )
        for element, color in ATOM_COLORS.items()
    }
    colors[6] = (0.188, 0.220, 0.235)
    opts.updateAtomPalette(colors)
    rdMolDraw2D.PrepareAndDrawMolecule(drawer, copy, kekulize=True)
    drawer.FinishDrawing()
    (ASSETS / "molecules_2d" / f"{stem}.svg").write_text(drawer.GetDrawingText())


def orient(coords, n_heavy):
    """Use a shared principal-axis view with a small tilt for depth."""
    import numpy as np

    heavy = coords[:n_heavy]
    coords = coords - heavy.mean(axis=0)
    h = coords[:n_heavy]
    _, _, basis = np.linalg.svd(h, full_matrices=False)
    for k in (0, 1):
        component = h @ basis[k]
        if component[np.argmax(np.abs(component))] < 0:
            basis[k] *= -1
    basis[2] = np.cross(basis[0], basis[1])
    angle = np.deg2rad(22)
    cx, sx = np.cos(angle), np.sin(angle)
    tilt = np.asarray([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    return coords @ basis.T @ tilt.T


def make_conformer(mol, spec):
    import numpy as np
    from rdkit import Chem
    from rdkit.Chem import AllChem

    mol_h = Chem.AddHs(mol)
    params = AllChem.ETKDGv3()
    params.randomSeed = SEED
    params.numThreads = 1
    ids = list(AllChem.EmbedMultipleConfs(mol_h, numConfs=30, params=params))
    stats = {
        "name": spec["name"],
        "seed": SEED,
        "embedding": "ETKDGv3",
        "requested": 30,
        "embedded": len(ids),
        "force_field": "",
        "converged": 0,
        "energy_kcal_mol": "",
        "conformer_id": "",
        "status": "failed",
        "renderer": "PyMOL orthographic ray tracing; transparent background; Kekulé bond orders",
    }
    if not ids:
        return stats
    if AllChem.MMFFHasAllMoleculeParams(mol_h):
        stats["force_field"] = "MMFF94s"
        energies = AllChem.MMFFOptimizeMoleculeConfs(
            mol_h, numThreads=1, maxIters=2000, mmffVariant="MMFF94s"
        )
    elif AllChem.UFFHasAllMoleculeParams(mol_h):
        stats["force_field"] = "UFF (MMFF94s incomplete)"
        energies = AllChem.UFFOptimizeMoleculeConfs(mol_h, numThreads=1, maxIters=2000)
    else:
        return stats
    good = [
        (energy, idx)
        for idx, (status, energy) in zip(ids, energies)
        if status == 0 and np.isfinite(energy)
    ]
    stats["converged"] = len(good)
    if not good:
        return stats
    energy, idx = min(good)
    conf = mol_h.GetConformer(idx)
    for atom, point in enumerate(orient(conf.GetPositions(), mol.GetNumAtoms())):
        conf.SetAtomPosition(atom, point)
    mol_h.SetProp("_Name", spec["name"])
    mol_h.SetProp("Archived canonical identity", spec["canonical_isomeric_smiles"])
    mol_h.SetProp("Usage", "Visualization-only conformer")
    mol_h.SetProp("Force field energy (kcal/mol)", f"{energy:.8f}")
    sdf = ASSETS / "conformers" / f"{spec['name']}.sdf"
    with Chem.SDWriter(str(sdf)) as writer:
        writer.SetForceV3000(True)
        writer.write(mol_h, confId=idx)
    checked = next(iter(Chem.SDMolSupplier(str(sdf), removeHs=True)))
    assert checked is not None and checked.HasSubstructMatch(mol, useChirality=True), (
        spec
    )
    assert (
        Chem.MolToSmiles(checked, isomericSmiles=False) == spec["graph_key_smiles"]
    ), spec
    stats.update(
        energy_kcal_mol=f"{energy:.8f}",
        conformer_id=idx,
        status="converged; archived graph and specified stereo verified",
    )
    return stats


def raytrace(names, output_dir=None):
    from pymol import cmd

    publication = output_dir is not None
    output_dir = output_dir or ASSETS / "molecules_3d"
    width, height = PUBLICATION_SIZE if publication else (1000, 800)
    cmd.reinitialize()
    settings = {
        "orthoscopic": 1,
        "field_of_view": 20,
        "ray_opaque_background": 0,
        "ray_shadow": 0,
        "ambient": 0.49,
        "direct": 0.43,
        "reflect": 0.08,
        "specular": 0.18,
        "shininess": 35,
        "antialias": 2,
        "depth_cue": 0,
        "ambient_occlusion_mode": 1,
        "ambient_occlusion_scale": 8.0,
        "ambient_occlusion_smooth": 8,
        "sphere_quality": 3,
        "stick_quality": 20,
        "stick_radius": 0.132,
        "stick_valence_scale": 0.75,
        "valence": 1,
        "ray_trace_fog": 0,
        "ray_trace_mode": 0,
    }
    colors = ATOM_COLORS
    if publication:
        settings.update(
            ambient=0.52,
            direct=0.40,
            reflect=0.08,
            specular=0.10,
            shininess=26,
            sphere_quality=4,
            stick_quality=28,
            antialias=3,
        )
        colors = {
            **ATOM_COLORS,
            "C": "#41494D",
            "H": "#F7F7F4",
            "N": "#24578B",
            "O": "#BC403E",
            "S": "#B59443",
        }
    for key, value in settings.items():
        cmd.set(key, value)
    cmd.bg_color("white")
    cmd.viewport(width, height)
    for elem, hex_color in colors.items():
        color = [int(hex_color[i : i + 2], 16) / 255 for i in (1, 3, 5)]
        cmd.set_color(f"figure_{elem}", color)
    for name in names:
        cmd.load(str(ASSETS / "conformers" / f"{name}.sdf"), "structure", quiet=1)
        cmd.hide("everything", "structure")
        cmd.show("sticks", "structure")
        cmd.show("spheres", "structure")
        cmd.set("sphere_scale", 0.215, "structure")
        cmd.set("sphere_scale", 0.16, "structure and elem H")
        for elem in colors:
            cmd.color(f"figure_{elem}", f"structure and elem {elem}", quiet=1)
        cmd.set_view((1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, -37, 0, 0, 0, 15, 65, -20))
        cmd.png(
            str(output_dir / f"{name}.png"), width=width, height=height, ray=1, quiet=1
        )
        cmd.delete("structure")
    print("PyMOL", cmd.get_version()[0])


def publication_renders():
    """Ray-trace the existing SDF coordinates without embedding or optimizing."""
    from PIL import Image

    with (PROVENANCE / "conformer_generation.csv").open(newline="") as stream:
        recorded = list(csv.DictReader(stream))
    names = [row["name"] for row in recorded]
    assert len(names) == len(set(names)) == 5
    for row in recorded:
        file = ASSETS / "conformers" / f"{row['name']}.sdf"
        assert sha256(file) == row["sdf_sha256"], file
    pymol = shlex.split(os.environ.get("PYMOL_PYTHON", sys.executable))
    PUBLICATION_RENDERS.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="aza-figure1-ray-") as temp:
        folder = Path(temp)
        subprocess.run(
            [
                *pymol,
                str(Path(__file__).resolve()),
                "--pymol",
                *names,
                "--output-dir",
                str(folder),
            ],
            check=True,
        )
        for name in names:
            with Image.open(folder / f"{name}.png") as full:
                assert full.mode == "RGBA" and full.size == PUBLICATION_SIZE
                bounds = full.getchannel("A").getbbox()
                assert bounds and 0 < bounds[0] < bounds[2] < full.width
                assert 0 < bounds[1] < bounds[3] < full.height
                full.crop(bounds).save(PUBLICATION_RENDERS / f"{name}.png")


def write_manifest():
    """Record hashes of the supplied inputs without filesystem or account identifiers."""
    inputs = {}
    for folder in ("archive", "latent_data"):
        for path in sorted((ASSETS / folder).glob("*")):
            item = {"sha256": sha256(path)}
            if path.name in M30_MEMBERS:
                item["archive_member"] = M30_MEMBERS[path.name] + path.name
            inputs[str(path.relative_to(ROOT))] = item
    (PROVENANCE / "source_manifest.json").write_text(
        json.dumps({"inputs": inputs}, indent=2) + "\n"
    )


def main():
    from PIL import Image
    from rdkit import Chem, rdBase

    for folder in ("molecules_2d", "molecules_3d", "conformers", "latent_data"):
        (ASSETS / folder).mkdir(parents=True, exist_ok=True)
    PROVENANCE.mkdir(parents=True, exist_ok=True)
    identities, _ = select_identities()
    log = []
    for spec in identities:
        mol = Chem.MolFromSmiles(spec["archive_smiles"])
        write_depiction(mol, spec["name"])
        if spec["render_3d"]:
            log.append(make_conformer(mol, spec))
    for row in log:
        row["rdkit_version"] = rdBase.rdkitVersion
    write_rows(PROVENANCE / "conformer_generation.csv", log)
    failed = [row["name"] for row in log if not row["status"].startswith("converged")]
    if failed:
        raise RuntimeError(
            f"Conformer generation failed for the archived identities: {', '.join(failed)}"
        )
    names = [row["name"] for row in log]
    pymol_python = shlex.split(os.environ.get("PYMOL_PYTHON", sys.executable))
    result = subprocess.run(
        [*pymol_python, str(Path(__file__).resolve()), "--pymol", *names],
        check=True,
        capture_output=True,
        text=True,
    )
    print(result.stdout.strip())
    version = result.stdout.strip().splitlines()[-1]
    for row in log:
        path = ASSETS / "molecules_3d" / f"{row['name']}.png"
        with Image.open(path) as full:
            assert full.mode == "RGBA"
            bounds = full.getchannel("A").getbbox()
            assert bounds and all(
                (
                    bounds[0] > 0,
                    bounds[1] > 0,
                    bounds[2] < full.width,
                    bounds[3] < full.height,
                )
            )
            cropped = full.crop(bounds)
            output = io.BytesIO()
            cropped.save(output, format="PNG", dpi=(900, 900))
        path.write_bytes(output.getvalue())
        row["renderer_version"] = version
        row["sdf_sha256"] = sha256(ASSETS / "conformers" / f"{row['name']}.sdf")
        row["render_sha256"] = sha256(path)
    write_rows(PROVENANCE / "conformer_generation.csv", log)
    write_manifest()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pymol", nargs="+", help=argparse.SUPPRESS)
    parser.add_argument("--output-dir", type=Path, help=argparse.SUPPRESS)
    parser.add_argument(
        "--publication",
        action="store_true",
        help="Ray-trace the verified SDF conformers",
    )
    args = parser.parse_args()
    if args.pymol:
        raytrace(args.pymol, args.output_dir)
    elif args.publication:
        publication_renders()
    else:
        main()
