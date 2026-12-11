"""Post-qualification diagnostics from the Module 30B chemistry audit."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

from rdkit import Chem, DataStructs, RDConfig
from rdkit.Chem import FilterCatalog, rdFingerprintGenerator

_MORGAN = rdFingerprintGenerator.GetMorganGenerator(
    radius=2, fpSize=2048, includeChirality=False
)


def morgan_fingerprint(molecule: Chem.Mol) -> DataStructs.ExplicitBitVect:
    """Return the audit's radius-2, 2048-bit, achiral fingerprint."""
    return _MORGAN.GetFingerprint(molecule)


def maximum_source_similarity(
    molecule: Chem.Mol,
    source: Sequence[DataStructs.ExplicitBitVect],
) -> float:
    """Find the exact maximum Tanimoto over all supplied source fingerprints."""
    if not source:
        raise ValueError("A nonempty source reference is required")
    return max(DataStructs.BulkTanimotoSimilarity(morgan_fingerprint(molecule), source))


@lru_cache(maxsize=2)
def _catalog(
    kind: FilterCatalog.FilterCatalogParams.FilterCatalogs,
) -> FilterCatalog.FilterCatalog:
    return FilterCatalog.FilterCatalog(kind)


@dataclass(frozen=True)
class SecondaryScreen:
    """An optional screen layered on top of historical qualification."""

    sa: float
    pains: tuple[str, ...]
    brenk: tuple[str, ...]

    @property
    def passes(self) -> bool:
        return self.sa <= 6.0 and not self.pains and not self.brenk


@lru_cache(maxsize=1)
def _sa_module():
    try:
        from rdkit.Contrib.SA_Score import sascorer
    except ImportError:
        # Conda-based RDKit can install Contrib outside the Python package.
        source = Path(RDConfig.RDContribDir) / "SA_Score/sascorer.py"
        spec = spec_from_file_location("rdkit_contrib_sascorer", source)
        if not source.is_file() or spec is None or spec.loader is None:
            raise RuntimeError(
                "Install RDKit with its SA_Score contrib module"
            ) from None
        sascorer = module_from_spec(spec)
        spec.loader.exec_module(sascorer)
    return sascorer


def synthetic_accessibility(molecule: Chem.Mol) -> float:
    """Score a molecule using the RDKit-distributed SA contribution."""
    return float(_sa_module().calculateScore(molecule))


def secondary_screen(molecule: Chem.Mol) -> SecondaryScreen:
    """Calculate Ertl–Schuffenhauer SA and enumerate PAINS and Brenk alerts."""
    catalogs = FilterCatalog.FilterCatalogParams.FilterCatalogs
    return SecondaryScreen(
        sa=synthetic_accessibility(molecule),
        pains=tuple(
            entry.GetDescription()
            for entry in _catalog(catalogs.PAINS).GetMatches(molecule)
        ),
        brenk=tuple(
            entry.GetDescription()
            for entry in _catalog(catalogs.BRENK).GetMatches(molecule)
        ),
    )
