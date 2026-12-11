from __future__ import annotations

import tempfile
import unittest

import numpy as np
import pandas as pd

from amortized_molgen.data.dataset_split import (
    MOTIF_COLUMNS,
    DatasetSplitConfig,
    create_scaffold_split,
    scaffold_record,
    split_assignment_hash,
)


class DatasetSplitTests(unittest.TestCase):
    def make_config(self, output_dir: str) -> DatasetSplitConfig:
        return DatasetSplitConfig(
            preprocessing_dir=output_dir,
            output_dir=output_dir,
            expected_dataset_sha256="test",
            refinement_passes=2,
        )

    def test_scaffold_policy(self) -> None:
        pyridine = scaffold_record("n1ccccc1")
        self.assertEqual(pyridine["scaffold_method"], "generic_murcko")
        self.assertTrue(pyridine["split_group_key"].startswith("GENERIC_MURCKO::"))

        acyclic = scaffold_record("NCCN")
        self.assertEqual(acyclic["scaffold_method"], "acyclic_unique_molecule")
        self.assertTrue(acyclic["split_group_key"].startswith("ACYCLIC_UNIQUE::"))

        for smiles in (
            "C1=[S+][Si-]23(OCCCO2)Oc2ccccc2C=[N+]3N1",
            "O=C1NP23(OCCO2)Oc2ccccc2C3O1",
        ):
            record = scaffold_record(smiles)
            self.assertTrue(record["scaffold_status"].startswith("ok_"))
            self.assertIn(
                record["scaffold_method"],
                {"generic_murcko", "typed_murcko_fallback"},
            )

    def test_split_is_group_safe_and_reproducible(self) -> None:
        rows = []
        for index in range(36):
            row = {
                "graph_index": index,
                "source_index": index,
                "graph_key_smiles": f"C{index}",
                "motif_positive": True,
                "split_group_key": f"GROUP::{index // 2}",
                "typed_scaffold_smiles": f"T{index // 2}",
                "generic_scaffold_smiles": f"G{index // 2}",
                "is_acyclic": False,
                "scaffold_method": "generic_murcko",
                "scaffold_status": "ok_generic_murcko",
            }
            for motif_index, column in enumerate(MOTIF_COLUMNS):
                row[column] = int((index + motif_index) % 5 == 0)
            rows.append(row)

        frame = pd.DataFrame(rows)
        with tempfile.TemporaryDirectory() as tmp:
            config = self.make_config(tmp)
            first, _, _ = create_scaffold_split(frame, config)
            second, _, _ = create_scaffold_split(frame, config)

        self.assertEqual(
            split_assignment_hash(first),
            split_assignment_hash(second),
        )
        self.assertTrue(
            np.array_equal(
                first["split"].astype(str).to_numpy(),
                second["split"].astype(str).to_numpy(),
            )
        )
        group_split_counts = first.groupby("split_group_key")["split"].nunique()
        self.assertTrue((group_split_counts == 1).all())


if __name__ == "__main__":
    unittest.main()
