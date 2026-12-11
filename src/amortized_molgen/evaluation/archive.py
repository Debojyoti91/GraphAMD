"""Stream original experimental records and recompute reported outcomes."""

from __future__ import annotations

import csv
import gzip
import hashlib
import math
from collections import Counter, defaultdict
from collections.abc import Iterator
from pathlib import Path
from statistics import median

from amortized_molgen.optimization.vocabulary import MOTIF_NAMES

PREPROCESSING = Path("MULTIMOTIF_PACKAGE_PREPROCESSING_V1")
MODULE21 = Path("MULTIMOTIF_MODULE21_DIRECT_RESIDUAL_MLP_BASELINE_V1/seed_42")
MODULE27 = Path("MULTIMOTIF_MODULE27_DECODER_AWARE_TRANSPORT_V1/run_20261208_092442")
MODULE29G = Path("MULTIMOTIF_MODULE29G_A100_SCALING_V1/seed_20261215")
MODULE30 = Path("MULTIMOTIF_MODULE30_FINAL_VALIDATION_V1")
FIGURES = Path("MANUSCRIPT_FIGURES_4_5_FINAL_SIX_PANEL")

SOURCE = PREPROCESSING / "PREPROCESSING_graph_dataset.csv"
MATCHED = MODULE21 / "MODULE21_TEST_ALL_METHODS_MATCHED_ATTEMPTS.csv.gz"
AUDITED_SOURCE = MODULE30 / "30A_CANONICALIZATION/SOURCE_CANONICALIZATION.csv.gz"
AUDITED_STUDENT = MODULE30 / "30A_CANONICALIZATION/MODULE21_NOVELTY_AUDIT.csv.gz"
GRAPHDIT = MODULE30 / "ORIGINAL_BENCHMARK_ATTEMPTS.csv.gz"
TIMINGS = MODULE29G / "PER_MOTIF_SCALING.csv"
CHEMISTRY = MODULE30 / "30B_CHEMICAL_QUALITY/QUALIFIED_MOLECULE_CHEMISTRY.csv.gz"
RECONSTRUCTION = MODULE30 / "30E_DECODER_ABLATION/ALL_DECODER_ATTEMPTS.csv.gz"
COMMON_ORIGIN = MODULE27 / "ALL_ATTEMPTS.csv.gz"
SELECTED_PRODUCTS = FIGURES / "Figure5_selected_molecules.csv"
DONOR_METADATA = MODULE27 / "DONOR_METADATA.csv"

RECORDS = {
    "dataset": (SOURCE,),
    "matched_generation": (SOURCE, MATCHED),
    "canonicalization": (AUDITED_SOURCE, AUDITED_STUDENT),
    "graphdit": (SOURCE, GRAPHDIT, TIMINGS),
    "failure_modes": (GRAPHDIT,),
    "chemical_characterization": (CHEMISTRY,),
    "reconstruction": (RECONSTRUCTION,),
    "common_origin": (COMMON_ORIGIN, SELECTED_PRODUCTS, DONOR_METADATA),
}


def csv_rows(path: Path) -> Iterator[dict[str, str]]:
    """Read a CSV or gzip-compressed CSV with the original row order."""
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8-sig", newline="") as stream:
        yield from csv.DictReader(stream)


def flag(value: str) -> bool:
    if value in {"True", "true", "1", "1.0"}:
        return True
    if value in {"False", "false", "0", "0.0", ""}:
        return False
    raise ValueError(f"Unknown recorded Boolean {value!r}")


def dataset(root: Path) -> dict:
    """Count the actual graph identity rows and overlapping motif support."""
    identities = set()
    motif_counts = Counter()
    for row in csv_rows(root / SOURCE):
        identities.add(row["graph_key_smiles"])
        motif_counts[sum(flag(row[f"motif_{motif}"]) for motif in MOTIF_NAMES)] += 1
    return {
        "identities": len(identities - {""}),
        "rows": motif_counts.total(),
        "motif_positive": sum(n for k, n in motif_counts.items() if k > 0),
        "multi_motif": sum(n for k, n in motif_counts.items() if k > 1),
    }


def _quality(row: dict[str, str]) -> bool:
    return (
        float(row["MW"]) <= 500
        and float(row["LogP"]) <= 5
        and float(row["HBD"]) <= 5
        and float(row["HBA"]) <= 10
        and float(row["qed"]) >= 0.25
    )


def matched_generation(root: Path, *, by_target: bool = False) -> dict:
    """Apply the original gate and first valid identity per method and request."""
    source = {row["graph_key_smiles"] for row in csv_rows(root / SOURCE)}
    attempts = Counter()
    hits = Counter()
    valid = Counter()
    qualified = Counter()
    scaffolds = defaultdict(set)
    seen = set()
    for row in csv_rows(root / MATCHED):
        method, request, smiles = row["method"], row["target"], row["smiles"]
        group = (method, request) if by_target else method
        attempts[group] += 1
        if not flag(row["valid"]):
            continue
        valid[group] += 1
        hit = flag(row["tier1"])
        hits[group] += hit
        key = method, request, smiles
        if key in seen:
            continue
        seen.add(key)
        if hit and smiles not in source and _quality(row):
            qualified[group] += 1
            if row["scaffold"]:
                scaffolds[group].add((request, row["scaffold"]))
    result = {
        group: {
            "attempts": attempts[group],
            "valid": valid[group],
            "motif_hits": hits[group],
            "qualified": qualified[group],
            "qualified_scaffolds": len(scaffolds[group]),
        }
        for group in sorted(attempts)
    }
    return result


def canonicalization(root: Path, *, recompute_identities: bool = False) -> dict:
    """Recompute novelty and collision counts after the Module 30A identity audit."""
    if recompute_identities:
        from amortized_molgen.chemistry.identity import audited_identity

        def identity(row: dict[str, str], original: str, audited: str) -> str:
            return audited_identity(row[original]) or ""
    else:

        def identity(row: dict[str, str], original: str, audited: str) -> str:
            return row[audited]

    source, changes = set(), 0
    for row in csv_rows(root / AUDITED_SOURCE):
        key = identity(row, "original_graph_key", "audited_graph_key")
        if key:
            source.add(key)
        changes += key != row["original_graph_key"]

    qualified, historical, source_collisions = set(), set(), 0
    for row in csv_rows(root / AUDITED_STUDENT):
        if not (flag(row["valid"]) and flag(row["tier1"]) and _quality(row)):
            continue
        key = identity(row, "smiles", "audited_smiles")
        if flag(row["novel"]):
            historical.add((row["target"], row["smiles"]))
            source_collisions += key in source
        if key and key not in source:
            qualified.add((row["target"], key))
    return {
        "audited_source_identities": len(source),
        "source_identity_changes": changes,
        "historical_qualified": len(historical),
        "audited_qualified": len(qualified),
        "historical_novel_attempts_now_source_members": source_collisions,
    }


def graphdit(root: Path) -> dict:
    """Count equal-budget products and recompute both measured timing boundaries."""
    source = {row["graph_key_smiles"] for row in csv_rows(root / SOURCE)}
    attempts = Counter()
    qualified = defaultdict(set)
    target_counts = Counter()
    for row in csv_rows(root / GRAPHDIT):
        method, request = row["method"], row["requested_motif"]
        attempts[method] += 1
        target_counts[method, request] += 1
        smiles = row["standardized_smiles"]
        if flag(row["valid"]) and flag(row["target_motif_hit"]) and _quality(row):
            if smiles and smiles not in source:
                qualified[method].add((request, smiles))
    if len(set(target_counts.values())) != 1 or len(target_counts) != len(
        attempts
    ) * len(MOTIF_NAMES):
        raise ValueError(
            "The two methods must have the same attempt count for every request"
        )

    generation, screening = defaultdict(list), defaultdict(list)
    for row in csv_rows(root / TIMINGS):
        method = row["method"]
        if int(row["budget"]) == target_counts[method, row["requested_motif"]]:
            generation[method].append(float(row["generation_seconds"]))
            screening[method].append(float(row["screening_seconds"]))
    result = {}
    for method in sorted(attempts):
        if len(generation[method]) != len(MOTIF_NAMES):
            raise ValueError(f"Incomplete timing inventory for {method}")
        gen = math.fsum(generation[method])
        screen = math.fsum(screening[method])
        count = len(qualified[method])
        result[method] = {
            "attempts": attempts[method],
            "qualified": count,
            "generation_seconds": gen,
            "screening_seconds": screen,
            "qualified_per_minute_generation": count * 60 / gen,
            "qualified_per_minute_end_to_end": count * 60 / (gen + screen),
        }
    return result


def failure_modes(root: Path) -> dict:
    """Reclassify returned strings and retain the separate historical screen status."""
    from amortized_molgen.evaluation.failure_modes import raw_output_diagnostic

    results = defaultdict(Counter)
    for row in csv_rows(root / GRAPHDIT):
        diagnostic = raw_output_diagnostic(row["raw_smiles"])
        results[row["method"]][(diagnostic, row["failure_reason"])] += 1
    return {
        method: [
            {
                "raw_output_diagnostic": diagnostic,
                "failure_reason": reason,
                "count": count,
            }
            for (diagnostic, reason), count in sorted(counts.items())
        ]
        for method, counts in results.items()
    }


def chemical_characterization(root: Path) -> dict:
    """Reaggregate SA and exact nearest-source Tanimoto from per-product values."""
    records = defaultdict(dict)
    for row in csv_rows(root / CHEMISTRY):
        if row["qualification_definition"] != "original":
            continue
        records[row["method"]][row["requested_motif"], row["chemistry_smiles"]] = (
            float(row["max_source_tanimoto"]),
            float(row["SA_score"]),
        )
    return {
        method: {
            "within_request_distinct_products": len(values),
            "globally_distinct_products": len({smiles for _, smiles in values}),
            "median_max_source_tanimoto": median(x[0] for x in values.values()),
            "median_sa": median(x[1] for x in values.values()),
        }
        for method, values in sorted(records.items())
    }


def reconstruction(root: Path) -> dict:
    """Check that reconstruction arms use identical tensors and count validity."""
    tensors = defaultdict(dict)
    totals, valid = Counter(), Counter()
    for row in csv_rows(root / RECONSTRUCTION):
        arm = row["decoder_arm"]
        key = row["requested_motif"], int(row["attempt_index"])
        if key in tensors[arm]:
            raise ValueError(f"Duplicate reconstruction attempt {arm} {key}")
        tensors[arm][key] = row["probability_tensor_hash"]
        totals[arm] += 1
        valid[arm] += flag(row["valid"])
    if len(tensors) != 2 or tensors["plain_argmax"] != tensors["ringfirst"]:
        raise ValueError("The reconstruction arms do not share the same input tensors")
    return {
        arm: {
            "attempts": totals[arm],
            "valid": valid[arm],
            "validity_pct": valid[arm] * 100 / totals[arm],
        }
        for arm in sorted(totals)
    }


def common_origin(root: Path, *, include_products: bool = False) -> dict:
    """Find full request coverage and verify the selected molecular identities."""
    selected = list(csv_rows(root / SELECTED_PRODUCTS))
    donor_identities = {row["smiles"] for row in csv_rows(root / DONOR_METADATA)}
    origins = {row["anchor_id"] for row in selected}
    methods = {row["method"] for row in selected}
    if len(origins) != 1 or len(methods) != 1:
        raise ValueError("Expected one common origin and one method for Figure 5")
    origin = next(iter(origins))
    method = next(iter(methods))
    attempts = defaultdict(set)
    hits = defaultdict(set)
    products = {}
    donor_novel, count = 0, 0
    for row in csv_rows(root / COMMON_ORIGIN):
        if row["method"] != method:
            continue
        anchor, request = row["anchor_id"], row["motif"]
        if request in attempts[anchor]:
            raise ValueError(f"Duplicate common-origin request {anchor} {request}")
        attempts[anchor].add(request)
        count += 1
        donor_novel_identity = (
            flag(row["valid"]) and row["smiles"] not in donor_identities
        )
        if donor_novel_identity != flag(row["donor_bank_novel"]):
            raise ValueError(
                "Recorded donor novelty disagrees with the pooled donor inventory"
            )
        if flag(row["hit"]):
            hits[anchor].add(request)
            donor_novel += donor_novel_identity
            if anchor == origin:
                products[request] = row["smiles"]
    inventory = set(MOTIF_NAMES)
    if any(requests != inventory for requests in attempts.values()):
        raise ValueError("Incomplete common-origin request inventory")
    expected_products = {row["motif"]: row["smiles"] for row in selected}
    if (
        products != expected_products
        or set(products) != inventory
        or len(set(products.values())) != len(inventory)
    ):
        raise ValueError(
            "Selected figure identities do not match the archived successful attempts"
        )
    result = {
        "attempts": count,
        "origins": len(attempts),
        "motif_compliance_pct": sum(map(len, hits.values())) * 100 / count,
        "donor_novel_hit_pct": donor_novel * 100 / count,
        "all_ten_origins": sum(requests == inventory for requests in hits.values()),
        "selected_origin": int(origin),
        "selected_exact_products": len(products),
    }
    if include_products:
        result["products"] = products
    return result


ANALYSES = {
    function.__name__: function
    for function in (
        dataset,
        matched_generation,
        canonicalization,
        graphdit,
        failure_modes,
        chemical_characterization,
        reconstruction,
        common_origin,
    )
}

STEP3 = Path("MULTIMOTIF_STEP3_SHUFFLED_DECODER_CHEMICAL_ABLATION_V1")
ZINC_OS = Path(
    "MULTIMOTIF_STEP4D_OXO_THIO_MODULE21_ALIGNED_V2/STEP4D_ZINC_HELDOUT_MATCHED_ATTEMPTS.csv.gz"
)
CHEMBL_OS = Path(
    "MULTIMOTIF_STEP4E_CHEMBL37_FROZEN_EXTERNAL_EVALUATION_V1/STEP4E_CHEMBL37_STRICT_EXTERNAL_MATCHED_ATTEMPTS.csv.gz"
)
CROSSED = Path(
    "MULTIMOTIF_MODULE26_FIXED_LATENT_TRANSPORT_V1/run_20261208_090415/ALL_150000_ATTEMPTS.csv.gz"
)
CROSSED_SHA256 = "77551978177e3b27dd88f3d7990bd3a49619cf573ad29cd80fa2922d1cba0787"
GUIDANCE = MODULE30 / "30D_GRAPHDIT_GUIDANCE/ALL_GUIDANCE_ATTEMPTS.csv.gz"
INITIALIZATION = (
    MODULE30 / "30F_INITIALIZATION_CONTROL/ALL_INITIALIZATION_ATTEMPTS.csv.gz"
)
REINVENT_SEEDS = Path("STEP1_3Seed_PerSeed_Results_Confirmed.csv")


def _grouped_attempts(
    rows: Iterator[dict[str, str]],
    *,
    group_key: str,
    request_key: str,
    smiles_key: str,
    motif_key: str,
    qualified_key: str,
) -> dict:
    counts = defaultdict(Counter)
    identities = defaultdict(set)
    scaffolds = defaultdict(set)
    for row in rows:
        group = row[group_key]
        counts[group]["attempts"] += 1
        counts[group]["valid"] += flag(row["valid"])
        counts[group]["motif_hits"] += flag(row[motif_key])
        if flag(row[qualified_key]):
            identities[group].add((row[request_key], row[smiles_key]))
            if row.get("scaffold"):
                scaffolds[group].add((row[request_key], row["scaffold"]))
    return {
        method: {
            **count,
            "qualified": len(identities[method]),
            "scaffolds": len(scaffolds[method]),
        }
        for method, count in sorted(counts.items())
    }


def six_methods(root: Path) -> dict:
    return _grouped_attempts(
        csv_rows(root / STEP3 / "SIX_METHODS_MATCHED_ATTEMPTS.csv.gz"),
        group_key="method",
        request_key="target",
        smiles_key="smiles",
        motif_key="tier1",
        qualified_key="tier3",
    )


def guidance(root: Path) -> dict:
    return _grouped_attempts(
        csv_rows(root / GUIDANCE),
        group_key="guidance",
        request_key="requested_motif",
        smiles_key="standardized_smiles",
        motif_key="target_motif_hit",
        qualified_key="tier3_final_passing_exact_novel",
    )


def initialization(root: Path) -> dict:
    return _grouped_attempts(
        csv_rows(root / INITIALIZATION),
        group_key="initialization_arm",
        request_key="requested_motif",
        smiles_key="standardized_smiles",
        motif_key="target_motif_hit",
        qualified_key="tier3_final_passing_exact_novel",
    )


def oxygen_sulfur(root: Path) -> dict:
    return {
        cohort: _grouped_attempts(
            csv_rows(root / path),
            group_key="method",
            request_key="target",
            smiles_key="smiles",
            motif_key="tier1",
            qualified_key="tier3",
        )
        for cohort, path in (
            ("heldout_zinc", ZINC_OS),
            ("scaffold_disjoint_chembl37", CHEMBL_OS),
        )
    }


def source_positivity(root: Path) -> dict:
    """Classify request positivity from the source graph labels in each inventory."""
    labels = {
        (int(row["graph_index"])): tuple(
            flag(row[f"motif_{name}"]) for name in MOTIF_NAMES
        )
        for row in csv_rows(root / SOURCE)
    }
    requests = {name: index for index, name in enumerate(MOTIF_NAMES)}
    heldout = Counter(source_positive=0, source_negative=0)
    crossed = defaultdict(Counter)
    for row in csv_rows(root / MATCHED):
        if row["method"] != "direct_residual_mlp":
            continue
        positive = labels[int(row["anchor_graph_index"])][requests[row["target"]]]
        heldout["source_positive" if positive else "source_negative"] += 1
    for row in csv_rows(root / CROSSED):
        positive = labels[int(row["graph_index"])][requests[row["request"]]]
        if positive != flag(row["anchor_has_requested_motif"]):
            raise ValueError(
                "Crossed inventory disagrees with the original source motif table"
            )
        crossed[row["method"]][
            "source_positive" if positive else "source_negative"
        ] += 1
    return {"module21_heldout": dict(heldout), "module26_crossed": dict(crossed)}


def matched_depth(root: Path) -> dict:
    """Verify and replay the locked Module 26 archive in its original row order."""
    from amortized_molgen.evaluation.matched_depth import (
        DEPTH,
        METHOD,
        REPETITIONS,
        SEED,
        module26_attempts,
        stratified_matched_depth,
    )

    path = root / CROSSED
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != CROSSED_SHA256:
        raise ValueError("Module 26 matched-depth archive SHA-256 mismatch")
    return {
        "archive_sha256": CROSSED_SHA256,
        "method": METHOD,
        "depth_per_request": DEPTH,
        "repetitions": REPETITIONS,
        "seed": SEED,
        "qualification": "archived flags",
        **stratified_matched_depth(module26_attempts(csv_rows(path))),
    }


def reinvent_three_seeds(root: Path) -> dict:
    """Recompute three-seed online efficiency from per-seed counts and timings."""
    output = defaultdict(dict)
    for row in csv_rows(root / REINVENT_SEEDS):
        method, seed = row["Method"], row["Seed"]
        qualified = int(row["Target-condition unique Tier-3"])
        attempts = int(row["Online evaluations"])
        seconds = float(row["Online wall seconds"])
        output[method][seed] = {
            "attempts": attempts,
            "qualified": qualified,
            "online_seconds": seconds,
            "qualified_per_online_minute": 60 * qualified / seconds,
        }
    return dict(output)


ANALYSES.update(
    {
        function.__name__: function
        for function in (
            six_methods,
            guidance,
            initialization,
            oxygen_sulfur,
            source_positivity,
            matched_depth,
            reinvent_three_seeds,
        )
    }
)
RECORDS.update(
    {
        "six_methods": (STEP3 / "SIX_METHODS_MATCHED_ATTEMPTS.csv.gz",),
        "guidance": (GUIDANCE,),
        "initialization": (INITIALIZATION,),
        "oxygen_sulfur": (ZINC_OS, CHEMBL_OS),
        "source_positivity": (SOURCE, MATCHED, CROSSED),
        "matched_depth": (CROSSED,),
        "reinvent_three_seeds": (REINVENT_SEEDS,),
    }
)

REINVENT_SCALING = Path("MULTIMOTIF_REINVENT4_RESIDUAL_MLP_SCALING_V2")
SCALING_BUDGETS = (1000, 2500, 5000, 10000)


def _reinvent_budget_path(budget: int) -> Path:
    heldout = budget // 5
    return (
        REINVENT_SCALING
        / f"all-motifs_seeds-42_total-{budget}_adapt-{budget - heldout}_holdout-{heldout}"
        / "STRICT_TOTAL_BUDGET_PER_TARGET_COMPARISON.csv"
    )


def reinvent_scaling(root: Path) -> dict:
    """Reaggregate four budgets without conflating held-out and adaptation calls."""
    output = {}
    for budget in SCALING_BUDGETS:
        counts = defaultdict(Counter)
        timings = defaultdict(list)
        target_names = defaultdict(set)
        for row in csv_rows(root / _reinvent_budget_path(budget)):
            method = row["method"]
            target_names[method].add(row["target"])
            total = int(row["total_online_oracle_budget"])
            adapt = int(row["adaptation_oracle_calls"])
            heldout = int(row["heldout_final_attempts"])
            if not total == budget == adapt + heldout:
                raise ValueError(f"Inconsistent call budget for {method} at {budget}")
            counts[method]["attempts"] += total
            counts[method]["adaptation_calls"] += adapt
            counts[method]["sampling_calls"] += heldout
            counts[method]["qualified"] += int(row["unique_tier3_n"])
            timings[method].append(float(row["wall_seconds"]))
        if any(names != set(MOTIF_NAMES) for names in target_names.values()):
            raise ValueError(f"Incomplete motif inventory at budget {budget}")
        output[str(budget)] = {}
        for method, count in sorted(counts.items()):
            seconds = math.fsum(timings[method])
            output[str(budget)][method] = {
                **count,
                "online_seconds": seconds,
                "qualified_per_online_minute": 60 * count["qualified"] / seconds,
            }
    return output


ANALYSES["reinvent_scaling"] = reinvent_scaling
RECORDS["reinvent_scaling"] = tuple(
    _reinvent_budget_path(budget) for budget in SCALING_BUDGETS
)
