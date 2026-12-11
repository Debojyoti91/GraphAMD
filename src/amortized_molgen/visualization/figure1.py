#!/usr/bin/env python3
"""Compose the five-stage workflow using archived structures and graph tensors."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import re
import xml.etree.ElementTree as ET

import contourpy
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.patheffects import withStroke
from matplotlib.patches import Circle, FancyBboxPatch, PathPatch, Polygon, Rectangle
from matplotlib.path import Path as PlotPath
from matplotlib.transforms import Affine2D
from fontTools.pens.recordingPen import RecordingPen
from fontTools.svgLib.path import parse_path
import numpy as np
from PIL import Image
from rdkit import Chem

from amortized_molgen.visualization.render_molecules import (
    ASSETS,
    MOTIFS,
    PROVENANCE,
    PUBLICATION_RENDERS,
    PUBLICATION_SIZE,
    ROOT,
    sha256,
)

OUT = Path(os.environ.get("AMG_FIGURE1_OUTPUT", "outputs/figure1")).resolve()
PREVIOUS = ROOT / "outputs" / "previous_version"
WIDTH, HEIGHT, DPI = 180, 132, 720
TEAL, DARK_TEAL, GREEN = "#164E52", "#245B60", "#4D9189"
LIGHT_TEAL, PALE_SAGE = "#E0EFEC", "#EDF5F2"
SAND, CREAM, BRONZE = "#D5BE96", "#F6F0E6", "#AB9173"
GRAPHITE, WHITE = "#263238", "#FFFFFF"
SOFT_TEAL, SOFT_BRONZE = "#74A59D", "#81694E"
BLUE, LIGHT_BLUE, NEUTRAL, LIGHT_RED, RED = (
    "#2166AC",
    "#92C5DE",
    "#F7F7F7",
    "#F4A582",
    "#B2182B",
)
RDBU = LinearSegmentedColormap.from_list(
    "reference RdBu reversed", [BLUE, LIGHT_BLUE, NEUTRAL, LIGHT_RED, RED]
)
SVG_NS = {"s": "http://www.w3.org/2000/svg"}
WORD = re.compile(r"[A-Za-z]+(?:[-–][A-Za-z]+)*")
MATH = re.compile(r"\$[^$]+\$")
STAGES = (
    "Source\nchemical space",
    "Motif-conditioned\nrepresentation",
    "Teacher optimization\nand amortization",
    "Decoding and\nqualification",
    "Controlled\noutputs",
)

CAPTION = """Fig. 1 | Motif-directed generation and qualification of aza-heterocycles.
Archived source examples feed a shared conditional variational autoencoder (CVAE). The atomic-feature map shows active element channels, and the bond map shows the categorical adjacency, for the displayed common-origin source graph. The maps use the unpadded atom subset. Cell colors distinguish atom and bond categories. White indicates an inactive atomic feature or absence of a bond. The highlighted pyridine ring illustrates the requested condition c, encoded as a one-hot vector. The encoder combines this condition with the atomic and bond tensors.

The offline teacher uses a property surrogate to search from a condition-associated latent start. The analytical surface and z₀ → z₁ → ⋯ → z* illustrate the search and carry no measured objective values or trajectories. Paired initial and final coordinates supervise the offline residual MLP fit. During deployment, the fitted MLP gives one feedforward correction to each new starting coordinate. The tilde denotes condition-specific standardization and S denotes rescaling to latent units. The equation shows the selected inference setting.

The conditional decoder produces atom and bond probabilities for ring-first reconstruction. The highlighted ring belongs to an archived CVAE–MLP product and illustrates ring prioritization. Qualification checks chemical validity, requested-motif match, drug-likeness, and exact canonical identity novelty relative to the graph-eligible ZINC source. The drug-likeness gates are QED ≥ 0.25, molecular weight ≤ 500 Da, logP ≤ 5, hydrogen-bond donors ≤ 5, and hydrogen-bond acceptors ≤ 10. Qualified identities are deduplicated within each request. The two 3D molecules below qualification are archived frozen CVAE–MLP products.

The thin bronze connector traces the separate prototype-assisted, decoder-aware transport experiment from the lower source molecule to the ten archived common-origin products. These examples illustrate overlapping motif requests. Broad N-rich can be acyclic. Novelty relative to the original ZINC reference and novelty relative to the prototype donor bank are distinct. All ball-and-stick views use existing visualization conformers of the verified archived molecular identities. Stereochemistry is retained where specified in the archive.
"""


class Artwork:
    """Draw in millimeters with y increasing down the page."""

    def __init__(self):
        for filename in font_manager.findSystemFonts():
            if Path(filename).name in {
                "Arial.ttf",
                "Arial Bold.ttf",
                "Arial Italic.ttf",
            }:
                font_manager.fontManager.addfont(filename)
        mpl.rcParams.update(
            {
                "font.family": ["Arial", "DejaVu Sans"],
                "mathtext.fontset": "dejavusans",
                "pdf.fonttype": 42,
                "svg.fonttype": "none",
                "svg.hashsalt": "ncs-aza-chevron",
                "figure.facecolor": WHITE,
                "image.composite_image": False,
            }
        )
        self.fig = plt.figure(figsize=(WIDTH / 25.4, HEIGHT / 25.4), dpi=DPI)
        self.ax = self.fig.add_axes(
            (0, 0, 1, 1), xlim=(0, WIDTH), ylim=(HEIGHT, 0), aspect="equal"
        )
        self.ax.set_axis_off()
        with (PROVENANCE / "molecular_identities.csv").open(newline="") as stream:
            self.identities = {row["name"]: row for row in csv.DictReader(stream)}

    def text(
        self,
        x,
        y,
        value,
        size=6.6,
        color=GRAPHITE,
        weight="normal",
        align="center",
        **kwargs,
    ):
        self.ax.text(
            x,
            y,
            value,
            fontsize=size,
            color=color,
            weight=weight,
            ha=align,
            va="center",
            zorder=10,
            linespacing=1.12,
            **kwargs,
        )

    def line(self, points, color=TEAL, width=0.7, dashed=False, z=3):
        x, y = zip(*points)
        self.ax.plot(
            x,
            y,
            color=color,
            linewidth=width,
            solid_capstyle="round",
            solid_joinstyle="round",
            linestyle=(0, (2, 2)) if dashed else "-",
            zorder=z,
        )

    def arrow(self, points, color=TEAL, width=0.8, dashed=False, head=1.15, z=3):
        begin, end = np.asarray(points[-2]), np.asarray(points[-1])
        direction = (end - begin) / np.linalg.norm(end - begin)
        normal = np.array((-direction[1], direction[0]))
        base = end - head * direction
        self.line([*points[:-1], base + 0.12 * direction], color, width, dashed, z=z)
        self.poly(
            [end, base + 0.43 * head * normal, base - 0.43 * head * normal],
            color,
            z=z + 0.1,
        )

    def poly(self, points, color, edge="none", width=0.5, z=1):
        self.ax.add_patch(
            Polygon(points, facecolor=color, edgecolor=edge, linewidth=width, zorder=z)
        )

    def rect(self, x, y, w, h, color, edge="none", width=0.5, z=1, radius=0):
        if radius:
            patch = FancyBboxPatch(
                (x, y), w, h, boxstyle=f"round,pad=0,rounding_size={radius}"
            )
        else:
            patch = Rectangle((x, y), w, h)
        patch.set(facecolor=color, edgecolor=edge, linewidth=width, zorder=z)
        self.ax.add_patch(patch)

    def dot(self, x, y, color=TEAL, radius=0.55, edge="none", width=0.5, z=4):
        self.ax.add_patch(
            Circle(
                (x, y),
                radius,
                facecolor=color,
                edgecolor=edge,
                linewidth=width,
                zorder=z,
            )
        )

    def render_3d(self, stem, cx, cy):
        with Image.open(PUBLICATION_RENDERS / f"{stem}.png") as im:
            assert im.mode == "RGBA"
            rgba = np.asarray(im)
        # One physical magnification for every conformer, independent of cropping.
        h, w = np.array(rgba.shape[:2]) * (0.035 * 1000 / PUBLICATION_SIZE[0])
        assert cx - w / 2 > 1 and cx + w / 2 < WIDTH - 1
        assert cy - h / 2 > 1 and cy + h / 2 < HEIGHT - 1
        self.ax.imshow(
            rgba,
            extent=(cx - w / 2, cx + w / 2, cy + h / 2, cy - h / 2),
            interpolation="none",
            zorder=5,
            aspect="equal",
        )

    def rdkit_svg(self, stem, cx, cy, w, h, ring_size=None):
        svg = ET.parse(ASSETS / "molecules_2d" / f"{stem}.svg").getroot()
        sx, sy = (float(v) for v in svg.attrib["viewBox"].split()[2:])
        scale = min(w / sx, h / sy)
        transform = (
            Affine2D().scale(scale).translate(cx - sx * scale / 2, cy - sy * scale / 2)
        )
        ring_bonds = set()
        if ring_size:
            mol = Chem.MolFromSmiles(self.identities[stem]["archive_smiles"])
            ring = next(
                r
                for r in mol.GetRingInfo().AtomRings()
                if len(r) == ring_size
                and all(mol.GetAtomWithIdx(i).GetIsAromatic() for i in r)
                and any(mol.GetAtomWithIdx(i).GetSymbol() == "N" for i in r)
            )
            ring_bonds = {
                mol.GetBondBetweenAtoms(i, j).GetIdx()
                for i, j in zip(ring, ring[1:] + ring[:1])
            }
        highlighted = set()
        for element in svg:
            assert element.tag.endswith("}path"), element.tag
            pen = RecordingPen()
            parse_path(element.attrib["d"], pen)
            vertices, codes = [], []
            for instruction, points in pen.value:
                if instruction in {"moveTo", "lineTo", "qCurveTo", "curveTo"}:
                    code = {
                        "moveTo": PlotPath.MOVETO,
                        "lineTo": PlotPath.LINETO,
                        "qCurveTo": PlotPath.CURVE3,
                        "curveTo": PlotPath.CURVE4,
                    }[instruction]
                    vertices.extend(points)
                    codes.extend([code] * len(points))
                elif instruction == "closePath":
                    vertices.append(vertices[-1])
                    codes.append(PlotPath.CLOSEPOLY)
                else:
                    assert instruction == "endPath", instruction
            style = dict(element.attrib)
            style.update(
                part.split(":", 1) for part in style.get("style", "").split(";") if part
            )
            stroke_px = float(style.get("stroke-width", "0").removesuffix("px"))
            path = PlotPath(vertices, codes)
            tr = transform + self.ax.transData
            match = re.match(r"bond-(\d+) ", element.attrib.get("class", ""))
            if match and int(match[1]) in ring_bonds and stroke_px:
                highlighted.add(int(match[1]))
                self.ax.add_patch(
                    PathPatch(
                        path,
                        transform=tr,
                        facecolor="none",
                        edgecolor="#B2D8CF",
                        linewidth=2.9,
                        capstyle="round",
                        joinstyle="round",
                        zorder=4.1,
                    )
                )
            self.ax.add_patch(
                PathPatch(
                    path,
                    transform=tr,
                    facecolor=style.get("fill", "none"),
                    edgecolor=style.get("stroke", "none"),
                    linewidth=stroke_px * scale * 72 / 25.4,
                    zorder=4.5,
                )
            )
        assert highlighted == ring_bonds, (stem, highlighted, ring_bonds)

    def network(self, cx, cy, layers, step=4.7, span=3, node_radius=0.62, dense=True):
        xs = cx + (np.arange(len(layers)) - (len(layers) - 1) / 2) * step
        nodes = [
            list(zip([x] * n, cy + (np.arange(n) - (n - 1) / 2) * span))
            for x, n in zip(xs, layers)
        ]
        edges = []
        for a, b in zip(nodes[:-1], nodes[1:]):
            if dense:
                edges.extend((i, j) for i in a for j in b)
            else:
                edges.extend((i, j) for i, j in zip(a, b))
        self.ax.add_collection(
            LineCollection(
                edges, color=to_rgb(GREEN), alpha=0.32, linewidths=0.47, zorder=4.1
            )
        )
        for index, group in enumerate(nodes):
            for x, y in group:
                tint = (LIGHT_TEAL, "#B9D8D1", "#80ABA2", "#4D9189")[min(index, 3)]
                self.dot(x, y, tint, node_radius, edge=TEAL, width=0.4, z=4.4)
        return xs[0], xs[-1]


def chevrons(a):
    bounds = (1.7, 25.1, 54.8, 105.1, 140.0, 178.3)
    top, bottom, tip = 3.1, 15.9, 2.55
    mid = (top + bottom) / 2
    for i, title in enumerate(STAGES):
        left, right = bounds[i : i + 2]
        left_tip = left if i == 0 else left + tip
        right_base = right if i < 4 else right - tip
        points = [
            (left, top),
            (right_base, top),
            (right_base + tip, mid),
            (right_base, bottom),
            (left, bottom),
            (left_tip, mid),
        ]
        a.poly(points, TEAL if i % 2 == 0 else DARK_TEAL, z=7)
        if i:
            a.line([(left, top), (left + tip, mid), (left, bottom)], WHITE, 0.86, z=8)
        center = (left + right) / 2 + (0.55 if i == 0 else 1.0)
        a.text(center, mid, title, 8.0, WHITE, "bold")


def source_space(a):
    centers = (36.4, 66.3, 97.2)
    for y, stem in zip(centers, ("source_1", "source_2", "common_origin")):
        a.render_3d(stem, 13.45, y)
    # A shared collection bracket avoids assigning a graph tensor to every depiction.
    top, middle, bottom = 31.5, 65.7, 102.5
    bracket = PlotPath(
        [
            (25.7, top),
            (27.6, top),
            (27.6, top + 3),
            (27.6, bottom - 3),
            (27.6, bottom),
            (25.7, bottom),
        ],
        [
            PlotPath.MOVETO,
            PlotPath.CURVE3,
            PlotPath.CURVE3,
            PlotPath.LINETO,
            PlotPath.CURVE3,
            PlotPath.CURVE3,
        ],
    )
    a.ax.add_patch(
        PathPatch(
            bracket, facecolor="none", edgecolor=SOFT_TEAL, linewidth=0.65, zorder=3
        )
    )
    a.arrow(
        [(27.6, middle), (28.9, middle), (28.9, 31), (31.1, 31)],
        SOFT_TEAL,
        0.66,
        head=0.9,
    )


def graph_maps(a):
    with np.load(ASSETS / "source_graph_8031.npz", allow_pickle=False) as data:
        n = int(data["displayed_atom_count"])
        atom_tensor = data["atom_channels"][:n]
        bond_tensor = data["bond_channels"][:n, :n]
    assert np.all(atom_tensor.sum(axis=-1) == 1) and np.all(
        bond_tensor.sum(axis=-1) == 1
    )
    assert np.all(np.diagonal(bond_tensor[..., 0]) == 1)
    assert np.array_equal(bond_tensor, bond_tensor.swapaxes(0, 1))
    channels = [int(i) for i in np.nonzero(atom_tensor.any(axis=0))[0]]
    assert channels == [1, 2, 4]  # C, N and S in the archived vocabulary.
    bonds = bond_tensor.argmax(axis=-1)
    bond_colors = (NEUTRAL, LIGHT_BLUE, LIGHT_RED, RED, BLUE)
    atom_colors = {1: LIGHT_BLUE, 2: BLUE, 4: RED}
    a.text(43.3, 25.0, "Molecular graph", 7.6, TEAL, "bold")
    y0, atom_x, bond_x = 30.2, 32.1, 40.1
    atom_dx, dy = 2.18, 1.13
    a.rect(
        atom_x - 0.23, y0 - 0.23, 3 * atom_dx + 0.32, n * dy + 0.33, WHITE, "#B9C8C6"
    )
    a.rect(bond_x - 0.23, y0 - 0.23, n * dy + 0.33, n * dy + 0.33, WHITE, "#B9C8C6")
    for i, row in enumerate(atom_tensor):
        for j, channel in enumerate(channels):
            a.rect(
                atom_x + j * atom_dx,
                y0 + i * dy,
                atom_dx - 0.09,
                dy - 0.06,
                atom_colors[channel] if row[channel] else NEUTRAL,
                z=3,
            )
    for i, row in enumerate(bonds):
        for j, state in enumerate(row):
            a.rect(
                bond_x + j * dy,
                y0 + i * dy,
                dy - 0.06,
                dy - 0.06,
                bond_colors[state],
                z=3,
            )
    a.text(35.3, 49.0, "Atomic\nfeatures", 6.15)
    a.text(47.5, 49.0, "Bond\nrepresentation", 6.15)
    a.line([(35.3, 52.1), (35.3, 54.8), (41.4, 54.8)], SOFT_TEAL, 0.61)
    a.line([(47.5, 52.1), (47.5, 54.8), (41.4, 54.8)], SOFT_TEAL, 0.61)
    a.arrow([(41.4, 54.8), (41.4, 58.5)], GREEN, 0.76, head=0.95)
    return {
        "atom_channels_shown": ["carbon", "nitrogen", "sulfur"],
        "bond_palette": dict(
            zip(("none", "single", "double", "triple", "aromatic"), bond_colors)
        ),
        "diagonal": "Archived no-bond channel",
        "atom_and_bond_cells": int(n * (n + len(channels))),
        "source": "assets/source_graph_8031.npz",
    }


def encoder_and_request(a):
    a.rect(30.4, 59.5, 24.3, 23.3, PALE_SAGE, radius=1.55)
    a.text(42.55, 63.6, "CVAE encoder", 7.2, TEAL, "bold")
    a.network(42.5, 72.5, (6, 5, 4, 3), step=4.8, span=2.23, node_radius=0.58)
    a.arrow([(50.4, 72.5), (57.25, 72.5)], TEAL, 0.85)
    a.dot(57.25, 72.5, radius=0.56)
    a.text(42.55, 90.5, "Requested motif", 7.1, TEAL, "bold")
    a.rdkit_svg("motif_pyridine", 42.6, 100.1, 20.8, 14.0, ring_size=6)
    for i in range(len(MOTIFS)):
        a.rect(
            32.05 + 2.12 * i,
            110.6,
            1.65,
            2.2,
            GREEN if i == list(MOTIFS).index("pyridine") else LIGHT_TEAL,
            edge="#A9C9C2",
            width=0.35,
            z=4,
        )
    a.text(54.4, 111.65, r"$c$", 7.0, TEAL)
    a.arrow(
        [(31.25, 111.7), (30.0, 111.7), (30.0, 85.5), (42.55, 85.5), (42.55, 83.05)],
        GREEN,
        0.65,
        head=0.95,
    )


def objective(u, v):
    """Analytic surface used only as a scale-free visual illustration."""
    ridge = 0.94 * np.exp(-((u + 0.58) ** 2 / 0.29 + (v - 0.29) ** 2 / 0.53))
    basin = 1.02 * np.exp(-((u - 0.49) ** 2 / 0.29 + (v + 0.28) ** 2 / 0.51))
    shoulder = 0.26 * np.exp(-((u - 0.90) ** 2 / 0.32 + (v + 0.85) ** 2 / 0.35))
    ripple = 0.10 * np.sin(4.2 * u - 0.6 * v) * np.cos(2.2 * v)
    return ridge - basin + shoulder + ripple


def landscape(a):
    def project(u, v, lift=0):
        value = objective(u, v)
        return np.stack(
            (81.3 + 16.3 * u + 3.9 * v, 45.8 + 1.1 * u - 7.3 * v - 5.9 * value - lift),
            axis=-1,
        )

    grid_u, grid_v = np.linspace(-1, 1, 55), np.linspace(-1, 1, 46)
    uu, vv = np.meshgrid(grid_u, grid_v)
    xy = project(uu, vv)
    quads, colors = [], []
    # Painter ordering along the receding v direction.
    for j in range(len(grid_v) - 2, -1, -1):
        for i in range(len(grid_u) - 1):
            quads.append([xy[j, i], xy[j, i + 1], xy[j + 1, i + 1], xy[j + 1, i]])
            value = objective(
                (grid_u[i] + grid_u[i + 1]) / 2, (grid_v[j] + grid_v[j + 1]) / 2
            )
            colors.append(RDBU(np.clip(0.5 + 0.56 * value, 0, 1)))
    a.ax.add_collection(
        PolyCollection(
            quads, facecolors=colors, edgecolors="face", linewidths=0.16, zorder=4
        )
    )
    mesh = [xy[j, :, :] for j in range(0, len(grid_v), 5)]
    mesh += [xy[:, i, :] for i in range(0, len(grid_u), 6)]
    a.ax.add_collection(
        LineCollection(
            mesh, colors=(0.17, 0.22, 0.26, 0.21), linewidths=0.28, zorder=4.15
        )
    )
    generator = contourpy.contour_generator(x=grid_u, y=grid_v, z=objective(uu, vv))
    curves = [
        project(curve[:, 0], curve[:, 1], 0.035)
        for level in (-0.68, -0.45, -0.2, 0.04, 0.26, 0.51, 0.73)
        for curve in generator.lines(level)
    ]
    a.ax.add_collection(
        LineCollection(curves, colors=(1.0, 1.0, 1.0, 0.45), linewidths=0.4, zorder=4.2)
    )
    uv = np.array(
        [[-0.72, -0.16], [-0.47, -0.16], [-0.13, -0.20], [0.17, -0.25], [0.48, -0.28]]
    )
    points = project(uv[:, 0], uv[:, 1], 0.14)
    sequence = []
    for start, end in zip(uv[:-1], uv[1:]):
        linear_uv = np.linspace(start, end, 16)
        sequence.extend(project(linear_uv[:, 0], linear_uv[:, 1], 0.14))
    a.line(sequence, WHITE, 1.75, z=5.1)
    a.arrow(sequence, GRAPHITE, 0.83, head=0.95, z=5.2)
    for i, (x, y) in enumerate(points):
        endpoint = i in (0, len(points) - 1)
        a.dot(
            x,
            y,
            GRAPHITE if i == len(points) - 1 else WHITE,
            0.79 if endpoint else 0.56,
            edge=WHITE if i == len(points) - 1 else GRAPHITE,
            width=0.6,
            z=5.5,
        )
    outline = [withStroke(linewidth=1.2, foreground=WHITE)]
    a.text(
        points[0, 0] - 0.2,
        points[0, 1] - 2.2,
        r"$z_0$",
        7.7,
        GRAPHITE,
        path_effects=outline,
    )
    a.text(
        points[-1, 0] + 2.15,
        points[-1, 1] + 0.5,
        r"$z^\star$",
        7.7,
        GRAPHITE,
        path_effects=outline,
    )


def teacher_and_student(a):
    a.rect(59.5, 21.5, 44.7, 43.0, CREAM, radius=2.0)
    a.rect(59.5, 77.8, 44.7, 35.75, PALE_SAGE, radius=2.0)
    a.text(81.85, 25.7, "Offline teacher", 7.8, TEAL, "bold")
    a.text(81.85, 29.85, "Teacher search", 6.8, GRAPHITE)
    landscape(a)
    a.text(68.6, 60.45, "Schematic", 6.35, SOFT_BRONZE, style="italic")
    a.text(
        88.0,
        60.45,
        r"$z_0\,\rightarrow\,z_1\,\rightarrow\,\cdots\,\rightarrow\,z^\star$",
        8.5,
    )
    a.arrow([(57.25, 72.5), (57.25, 46.0), (60.95, 46.0)], TEAL, 0.78)
    a.arrow([(57.25, 72.5), (57.25, 94.0), (62.8, 94.0)], TEAL, 0.85)
    a.text(61.7, 49.0, r"$c$", 6.5, GREEN)

    a.arrow([(93.3, 64.5), (93.3, 70.3)], BRONZE, 0.7, dashed=True, head=0.92)
    a.text(85.7, 67.5, "Supervision", 6.1, SOFT_BRONZE)
    a.rect(87.75, 70.7, 11.1, 4.45, CREAM, radius=0.85)
    a.text(93.3, 72.9, "Offline fit", 6.1, SOFT_BRONZE)
    a.arrow([(93.3, 75.5), (93.3, 79.1)], BRONZE, 0.65, head=0.84)

    a.text(81.8, 82.4, "Amortized student", 7.8, TEAL, "bold")
    left, right = a.network(
        80.2, 94, (3, 4, 4, 3), step=3.65, span=1.6, node_radius=0.52
    )
    a.dot(64.1, 94, radius=0.48)
    a.text(64.1, 90.95, r"$z_0$", 6.8, TEAL)
    a.arrow([(64.1, 94), (left - 0.85, 94)], TEAL, 0.7, head=0.85)
    a.arrow(
        [(67.2, 94), (67.2, 87.0), (96.0, 87.0), (96.0, 92.4)], GREEN, 0.8, head=0.94
    )
    a.arrow([(right + 0.8, 94), (94.15, 94)], TEAL, 0.81, head=1.03)
    a.dot(96.0, 94.0, WHITE, 1.35, edge=GREEN, width=0.7, z=5.0)
    a.text(96.0, 94.0, "+", 7.65, TEAL)
    a.arrow([(97.4, 94.0), (103.45, 94.0)], TEAL, 0.84, head=1.02)
    a.text(100.55, 91.1, r"$\hat z$", 7.2, TEAL)
    a.text(80.2, 100.55, "Residual MLP", 6.9, GRAPHITE)
    a.text(81.85, 108.2, r"$\hat{z} = z_0 + S_c\,f_\theta(\tilde{z}_0, c)$", 10.0, TEAL)

    # The condition enters the student directly and continues separately to the decoder.
    a.line([(54.25, 114.1), (54.25, 117.0), (106.0, 117.0), (106.0, 95.5)], GREEN, 0.61)
    a.arrow(
        [(64.8, 117.0), (64.8, 98.5), (68.9, 98.5), (68.9, 94.9)], GREEN, 0.62, head=0.9
    )
    a.dot(64.8, 117.0, GREEN, 0.37)
    a.text(66.4, 100.85, r"$c$", 6.55, GREEN)
    a.arrow(
        [(106.0, 92.65), (106.0, 32.6), (111.6, 32.6), (111.6, 36.2)],
        GREEN,
        0.61,
        head=0.9,
    )
    a.arrow(
        [(103.25, 94.0), (108.05, 94.0), (108.05, 40.95), (112.2, 40.95)], TEAL, 0.84
    )


def decoding(a):
    a.rect(109.7, 21.5, 28.35, 28.0, PALE_SAGE, radius=1.65)
    a.text(123.9, 25.75, "Conditional decoder", 7.2, TEAL, "bold")
    a.text(111.7, 29.95, r"$c$", 6.45, GREEN)
    a.network(124.1, 40.95, (3, 4, 5, 6), step=5.7, span=1.92, node_radius=0.55)
    a.arrow([(123.9, 49.8), (123.9, 53.1)], GREEN, 0.75, head=1.02)
    a.text(123.9, 56.2, "Ring-first reconstruction", 7.0, TEAL, "bold")
    a.rdkit_svg("student_2", 123.9, 65.65, 26, 15.4, ring_size=5)
    a.arrow([(123.9, 73.2), (123.9, 76.4)], GREEN, 0.7, head=0.97)
    a.text(123.9, 79.25, "Qualification", 7.25, TEAL, "bold")
    a.poly(
        [
            (110.5, 82.7),
            (137.3, 82.7),
            (137.3, 90.5),
            (128.3, 93.0),
            (119.5, 93.0),
            (110.5, 90.5),
        ],
        LIGHT_TEAL,
        z=2,
    )
    a.line([(112.0, 86.8), (135.8, 86.8)], "#BCD7D0", 0.48, z=3)
    a.line([(123.9, 83.35), (123.9, 90.7)], "#BCD7D0", 0.48, z=3)
    a.text(117.15, 84.9, "Validity", 6.05)
    a.text(130.6, 84.9, "Motif match", 6.05)
    a.text(117.15, 88.95, "Drug-likeness", 6.05)
    a.text(130.6, 88.95, "Novelty", 6.05)
    a.arrow([(123.9, 93.05), (123.9, 95.3)], GREEN, 0.74, head=0.88)
    a.render_3d("student_1", 123.35, 101.6)
    a.render_3d("student_2", 128.3, 114.65)
    a.text(123.85, 123.55, "CVAE–MLP products", 6.6, TEAL, "bold")


def controlled_outputs(a):
    # The common-origin route starts from the bottom source structure.
    a.dot(13.45, 106.1, BRONZE, 0.42)
    a.line([(13.45, 106.1), (13.45, 128.4), (56.0, 128.4)], BRONZE, 0.68)
    a.text(72.5, 128.4, "Prototype-assisted transport", 6.45, SOFT_BRONZE)
    a.arrow([(89.0, 128.4), (159.15, 128.4), (159.15, 119.0)], BRONZE, 0.68, head=1.15)
    stems = (141.35, 159.7)
    a.line([(141.35, 118.5), (159.7, 118.5)], SAND, 0.65)
    for root in stems:
        a.line([(root, 25.6), (root, 118.5)], SAND, 0.56)
    for i, (key, label) in enumerate(MOTIFS.items()):
        col, row = i % 2, i // 2
        root = stems[col]
        center = root + 9.25
        y = 25.8 + row * 19.0
        a.line([(root, y), (root + 1.45, y)], SAND, 0.66)
        a.text(center, y, label, 6.6, TEAL, "bold")
        a.rdkit_svg(f"motif_{key}", center, y + 8.15, 15.9, 13.0)


def validate_layout(a):
    a.fig.canvas.draw()
    renderer = a.fig.canvas.get_renderer()
    canvas = a.fig.bbox
    inventory = []
    for artist in a.ax.texts:
        label = artist.get_text()
        plain = MATH.sub("", label)
        assert "_" not in plain and not re.search(
            r"\bmodule\s+\d|93,814|128.dim|512|0\.25", plain, re.I
        )
        box = artist.get_window_extent(renderer=renderer)
        assert all(
            (
                canvas.x0 <= box.x0,
                box.x1 <= canvas.x1,
                canvas.y0 <= box.y0,
                box.y1 <= canvas.y1,
            )
        ), label
        inventory.append((label, artist.get_fontsize(), box))
    threshold = DPI / 25.4 * 0.15
    for i, (a_label, _, a_box) in enumerate(inventory):
        for b_label, _, b_box in inventory[i + 1 :]:
            width = min(a_box.x1, b_box.x1) - max(a_box.x0, b_box.x0)
            height = min(a_box.y1, b_box.y1) - max(a_box.y0, b_box.y0)
            if min(width, height) > threshold:
                raise ValueError(f"Overlapping labels: {a_label!r}, {b_label!r}")
    assert all(
        label in [row[0] for row in inventory]
        for label in STAGES + tuple(MOTIFS.values())
    )
    return inventory


def verify_retained_assets(a):
    old = json.loads((PREVIOUS / "figure_integrity.json").read_text())["files_sha256"]
    retained = {}
    for name, expected in old.items():
        if name.startswith("assets/") or name.startswith("provenance/"):
            path = ROOT / name
            actual = sha256(path)
            assert actual == expected, f"Previously verified input changed: {name}"
            retained[name] = actual
    assert len(a.identities) == 15
    for name, record in a.identities.items():
        mol = Chem.MolFromSmiles(record["archive_smiles"])
        assert (
            mol is not None
            and Chem.MolToSmiles(mol, isomericSmiles=True)
            == record["canonical_isomeric_smiles"]
        )
        if record["render_3d"] == "True":
            existing = next(
                iter(Chem.SDMolSupplier(str(ASSETS / "conformers" / f"{name}.sdf")))
            )
            assert existing and existing.HasSubstructMatch(mol, useChirality=True)
            assert (
                Chem.MolToSmiles(existing, isomericSmiles=False)
                == record["graph_key_smiles"]
            )
    return len(retained)


def word_count(svg_path):
    # SVG math is represented as child tspans. Count prose only.
    xml = ET.parse(svg_path)
    return sum(
        len(WORD.findall(e.text or ""))
        for e in xml.findall(".//s:text", SVG_NS)
        if not list(e)
    )


def export(preview=None):
    OUT.mkdir(parents=True, exist_ok=True)
    a = Artwork()
    retained = verify_retained_assets(a)
    chevrons(a)
    source_space(a)
    graph_audit = graph_maps(a)
    encoder_and_request(a)
    teacher_and_student(a)
    decoding(a)
    controlled_outputs(a)
    inventory = validate_layout(a)
    if preview:
        a.fig.savefig(preview, dpi=175)
        plt.close(a.fig)
        return
    stem = OUT / "Figure1_Final"
    fixed = datetime(2026, 12, 10, tzinfo=timezone.utc)
    title = "Motif-directed generation and qualification of aza-heterocycles"
    svg, pdf, png, tiff = (
        stem.with_suffix(f".{ext}") for ext in ("svg", "pdf", "png", "tiff")
    )
    a.fig.savefig(svg, metadata={"Title": title, "Date": fixed.isoformat()})
    a.fig.savefig(
        pdf, metadata={"Title": title, "CreationDate": fixed, "ModDate": fixed}
    )
    a.fig.savefig(png, dpi=DPI)
    plt.close(a.fig)
    with Image.open(png) as image:
        raster = image.convert("RGB")
    raster.save(png, dpi=(DPI, DPI), optimize=True)
    raster.save(tiff, compression="tiff_lzw", dpi=(DPI, DPI))
    (OUT / "Figure1_Caption.txt").write_text(CAPTION)
    root = ET.parse(svg)
    svg_texts = len(root.findall(".//s:text", SVG_NS))
    images = root.findall(".//s:image", SVG_NS)
    assert svg_texts > 30 and len(images) == 5
    old_words = word_count(PREVIOUS / svg.name)
    new_words = sum(len(WORD.findall(MATH.sub("", label))) for label, _, _ in inventory)
    assert new_words * 2 <= old_words, (old_words, new_words)
    with Image.open(png) as p, Image.open(tiff) as t:
        assert (
            p.mode == t.mode == "RGB"
            and p.size == t.size
            and p.tobytes() == t.tobytes()
        )
        assert all(abs(d - DPI) < 0.02 for d in p.info["dpi"] + t.info["dpi"])
        assert all(
            abs(px - mm / 25.4 * DPI) < 1 for px, mm in zip(p.size, (WIDTH, HEIGHT))
        )
        pixels = p.size
    raw_pdf = pdf.read_bytes()
    box = re.search(rb"/MediaBox\s*\[\s*0\s+0\s+([\d.]+)\s+([\d.]+)\s*\]", raw_pdf)
    assert box and all(
        math.isclose(float(num), mm * 72 / 25.4, abs_tol=0.01)
        for num, mm in zip(box.groups(), (WIDTH, HEIGHT))
    )
    assert (
        raw_pdf.startswith(b"%PDF-")
        and raw_pdf.rstrip().endswith(b"%%EOF")
        and b"/FontFile2" in raw_pdf
    )
    report = {
        "figure": "Figure 1, continuous chevron workflow",
        "print_size_mm": [WIDTH, HEIGHT],
        "raster_dpi": DPI,
        "raster_pixels": pixels,
        "embedded_text": {
            "editable_svg_elements": svg_texts,
            "pdf_truetype_embedded": True,
        },
        "svg_images": "Five high-resolution transparent PyMOL views. All other elements are vector.",
        "word_counts": {
            "previous": old_words,
            "current": new_words,
            "reduction_percent": round(100 * (1 - new_words / old_words), 1),
        },
        "minimum_prose_font_pt": min(
            pt for label, pt, _ in inventory if MATH.sub("", label).strip()
        ),
        "retained_archive_assets_sha256_verified": retained,
        "molecular_identities": 15,
        "conformers": "Five original SDFs re-rendered. Graph and specified stereo verified.",
        "graph_heatmaps": graph_audit,
        "latent_landscape": "Axis-free analytic RdBu schematic with illustrative iterates.",
        "teacher_supervision": "Dashed arrow to offline student fit. Inference is a separate path.",
        "controlled_outputs": "Ten overlapping motif examples fed by the separate prototype-assisted path.",
        "files_sha256": {
            path.name: sha256(path)
            for path in (svg, pdf, png, tiff, OUT / "Figure1_Caption.txt")
        },
    }
    (OUT / "figure_integrity.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--preview", type=Path, help="Write a raster proof to the given path"
    )
    export(parser.parse_args().preview)
