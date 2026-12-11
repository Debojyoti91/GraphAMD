from rdkit import Chem


def test_rdkit_murcko_decomposition_keeps_pyridine_ring():
    molecule = Chem.MolFromSmiles("Cc1ccncc1")
    assert Chem.MolToSmiles(Chem.MurckoDecompose(molecule)) == "c1ccncc1"
