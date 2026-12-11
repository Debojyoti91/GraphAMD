"""Check the RDKit Murcko operation independently of the research package."""

import platform

from rdkit import Chem, rdBase


if __name__ == "__main__":
    print(f"{platform.platform()} | Python {platform.python_version()}", flush=True)
    print(f"RDKit {rdBase.rdkitVersion} | {rdBase.rdkitBuild}", flush=True)
    molecule = Chem.MolFromSmiles("c1ccncc1")
    result = Chem.MolToSmiles(Chem.MurckoDecompose(molecule))
    if result != "c1ccncc1":
        raise SystemExit(f"Expected pyridine scaffold c1ccncc1, got {result!r}")
    print(result)
