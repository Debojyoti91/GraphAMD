# Release approval

The 0.1.0 candidate is based on `07b81eb`. Publication requires the author's explicit approval of the final contents.

## Decisions before publication

| Subject | Decision or permission |
| --- | --- |
| Project source | Confirm the copyright holder and institutional authority to release the code, including contributions, recovered Colab cells, tests and fixtures, and provenance records. Approve the copyright notice and a software license. MIT, BSD-3-Clause and Apache-2.0 are options for the rights holder. Apache-2.0 includes an express patent grant. [MIT](https://spdx.org/licenses/MIT.html) · [BSD-3-Clause](https://spdx.org/licenses/BSD-3-Clause.html) · [Apache-2.0](https://spdx.org/licenses/Apache-2.0.html) |
| Third-party code | Confirm provenance for copied or modified code, including any archived REINVENT4 runtime patches or upstream Graph DiT components proposed for release. Preserve the applicable copyright, license and notice files for any redistributed material. Ordinary installation obtains dependencies from their upstream distributions. [RDKit license](https://github.com/rdkit/rdkit/blob/master/license.txt) · [REINVENT4 license](https://github.com/MolecularAI/REINVENT4/blob/main/LICENSE) · [torch-molecule license](https://github.com/liugangcode/torch-molecule/blob/main/LICENSE) |
| ZINC and ChEMBL37 | Obtain author or institutional approval for any release of source data, derived registries or row-level exports. ZINC requires express written permission for redistribution of major portions. For ChEMBL37 confirm applicability of CC BY-SA 3.0, release-specific attribution and ShareAlike on covered derivatives. [ZINC terms](https://wiki.docking.org/index.php/Terms_And_Conditions) · [ChEMBL licensing](https://chembl.github.io/chembl-licensing/) |
| Weights and research artifacts | Clear distribution rights separately for project-trained CVAE and MLP weights, Graph DiT checkpoints, REINVENT4 priors and agents, and any training-derived artifacts. The candidate expects authorized local copies. |
| Manuscript and artwork | Confirm permission and any journal or embargo conditions before sharing manuscript files, figures, conformer files or plot data. Check the terms for the specific PyMOL distribution and fonts before bundling fonts, binaries or artwork. [PyMOL licensing](https://pymol.org/#licensing) |
| Citation metadata | Approve the software authors and order, any ORCIDs, and the repository URL. Restore `CITATION.cff` with confirmed metadata and include it in the source distribution. Compare the [citation additions](MISSING_MANUSCRIPT_CITATIONS.md) against the designated final bibliography when available. |

## Public source and history

Use the approved source snapshot as the starting point for a public GitHub repository. All three existing development commits contain a detailed internal archive inventory. The working release tree removes that inventory and retains the smaller artifact manifest and experiment mappings. The original Colab cells retain generic `/content/drive/MyDrive/` project locations for byte-for-byte provenance. Include these archived project names in the author's review of the intended public contents.

Once the rights holder approves the license and citation metadata, add them and verify the final source and distribution contents. Obtain the author's approval of that revision before tagging and publishing `v0.1.0`. Use the [changelog](../CHANGELOG.md) for the GitHub release text and link to the [known limitations](KNOWN_LIMITATIONS.md).
