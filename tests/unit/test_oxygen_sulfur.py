import pytest

from amortized_molgen.chemistry.identity import get_molecule
from amortized_molgen.chemistry.oxygen_sulfur import TARGETS, motif_bits, score
from amortized_molgen.chemistry.quality import secondary_screen


@pytest.mark.parametrize(
    ("smiles", "labels"),
    [
        ("c1ccoc1", {"oxo_any_ring", "oxo_aromatic_five"}),
        ("c1ccc2occc2c1", {"oxo_any_ring", "oxo_aromatic_five", "oxo_fused_aromatic"}),
        ("C1COCO1", {"oxo_any_ring", "oxo_saturated_five", "oxo_dioxa_five"}),
        ("C1CCSCC1", {"thio_any_ring", "thio_saturated_six"}),
        ("c1ccsc1", {"thio_any_ring", "thio_aromatic_five"}),
    ],
)
def test_adapted_ring_encodings(smiles, labels):
    molecule = get_molecule(smiles)
    assert {
        target for target, present in zip(TARGETS, motif_bits(molecule)) if present
    } == labels


@pytest.mark.parametrize("smiles", ["C1COCSC1", "CCO", "c1cnco1"])
def test_adapted_exclusion(smiles):
    assert motif_bits(get_molecule(smiles)) is None


def test_score_and_secondary_alerts():
    furan = get_molecule("c1ccoc1")
    result = score(furan, "ok", TARGETS.index("thio_any_ring"), set(), set())
    assert result["valid"] and result["novel"] and not result["tier1"]
    catechol = secondary_screen(get_molecule("Oc1ccccc1O"))
    assert catechol.pains and catechol.brenk and not catechol.passes
    assert secondary_screen(get_molecule("c1ccncc1")).passes
