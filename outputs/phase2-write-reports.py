import csv
import json
import subprocess
from collections import Counter
from pathlib import Path
from xml.etree import ElementTree as ET

out = Path('outputs')
repro = Path('reproducibility')

def metrics(file):
    return json.loads((out/file).read_text())

def count(suite):
    node=ET.parse(out/f'phase2-{suite}.xml').getroot().find('testsuite')
    n={k:int(node.get(k,0)) for k in ('tests','failures','errors','skipped')}
    return {'passed':n['tests']-n['failures']-n['errors']-n['skipped'], 'failed':n['failures']+n['errors'], 'skipped':n['skipped']}

def percent(n,d):
    return (100*n/d) if d else 100.

def extract_perc(x):
    s=x['totals']; return round(s['percent_statements_covered'], 2), round(s['percent_branches_covered'], 2)

def fmt(x):
    return '/'.join(f'{a:.2f}%' for a in extract_perc(x))

baseline=metrics('phase2-baseline-comparable.json')
cpu=metrics('phase2-coverage-cpu.json')
full=metrics('phase2-coverage-full.json')
art=metrics('phase2-coverage-combined.json')
counts={suite:count(suite) for suite in ('unit','integration','regression')}
totals={x:sum(c[x] for c in counts.values()) for x in ('passed','failed','skipped')}
assert sum(totals.values()) == 150

focus = [
 ('chemistry/preprocessing.py','Standardization, structural predicates and graph preprocessing'),
 ('chemistry/identity.py','Molecular identity'),
 ('chemistry/oxygen_sulfur.py','O/S structural predicates and gating'),
 ('chemistry/quality.py','Fingerprint and secondary chemistry'),
 ('evaluation/qualification.py','Molecular qualification'),
 ('generation/patched_decoder.py','Ring-first reconstruction'),
 ('generation/decoder_calibration.py','Reconstruction calibration'),
 ('optimization/residual.py','Residual coordinate transformations'),
 ('optimization/teacher.py','Surrogate optimization'),
 ('optimization/transport.py','Prototype retrieval, transport and distillation'),
 ('evaluation/statistics.py','Paired statistics'),
 ('evaluation/matched_depth.py','Matched-depth subsampling'),
 ('evaluation/failure_modes.py','Returned-string diagnostic'),
 ('evaluation/archive.py','Archive, donor-relative novelty and benchmark accounting'),
 ('benchmarks/reinvent.py','REINVENT4 accounting and statistics'),
 ('benchmarks/protocols.py','Benchmark timing and budgets'),
 ('benchmarks/graphdit.py','Graph DiT protocol and sampling interface'),
]

def get(d,name):
    path='src/amortized_molgen/'+name
    summary=d['files'].get(path,{}).get('summary',{})
    if not summary:
        return None
    return round(summary['percent_statements_covered'],2),round(summary['percent_branches_covered'],2)

def label(pair):
    return 'Added' if pair is None else f'{pair[0]:.2f}% / {pair[1]:.2f}%'

mod=[f'| {friendly} | {label(get(baseline,file))} | {label(get(cpu,file))} | {label(get(full,file))} |' for file,friendly in focus]
lines=['# Test report','', 'Scientific tests ran on macOS arm64 with Python 3.11.18, conda-forge RDKit 2026.09.3, NumPy 2.4.6, pandas 2.3.3 and CPU PyTorch 2.14.1. The isolated verification environment installed pytest 9.2.0, pytest-cov 7.1.0, coverage.py 7.18.0, Ruff 0.17.7, build 1.6.1 and Twine 7.0.0.','',
'| Suite | `dcf53ee` passed | Phase 2 passed | Failed | Skipped |','| --- | ---: | ---: | ---: | ---: |',
*[f'| {s} | {b} | {c["passed"]} | {c["failed"]} | {c["skipped"]} |' for (s,c),b in zip(counts.items(),(85,1,21))],
f'| Total | 107 | {totals["passed"]} | {totals["failed"]} | {totals["skipped"]} |','',
'The archive suite enabled source-identity rebuild, exact chemistry, large checkpoints and latent endpoint verification. The added tests cover invalid chemistry, scientific gate boundaries, ring/bond competition, surrogate behavior, residual transforms, prototype lookup, benchmark accounting, matched-depth yields and publication source records. The CPU run emitted one joblib warning about physical core detection.','',
'## Line and branch coverage','',
'| Run | Lines | Branches |','| --- | ---: | ---: |',
*[f'| {name} | {extract_perc(run)[0]:.2f}% | {extract_perc(run)[1]:.2f}% |' for name,run in [
 ('Baseline CPU with the same coverage.py instrument',baseline),('Phase 2 CPU unit and integration',cpu),('Phase 2 CPU with all authorized archive regressions',full),('Phase 2 full tests plus measured figure and table commands',art)]],
'',
'The Phase 1 fallback reported 45.19% using standard-library tracing. The baseline above was rerun with the same coverage.py counters as Phase 2. All installed package modules are included. Figure and table coverage was recorded separately with the verified CLI runs and Figure 1 environment. GPU-only orchestration and external program execution were outside the coverage measured here.','',
'| Scientific scope | Baseline CPU lines / branches | Phase 2 CPU lines / branches | CPU + archive lines / branches |','| --- | ---: | ---: | ---: |',*mod,'',
'The overall 80% objective remains unmet. The largest remaining gaps in the full test run are artwork and export code, then dataset splitting, training-policy and condition-expansion orchestration. The manual artwork run covers the verified Figure 1 path and archive redraws, and several generation and reconstruction modules still fall below 90%.','',
'Line-level HTML, XML, JSON and terminal missing-line reports are in `outputs/phase2-coverage-cpu*`, `outputs/phase2-coverage-full*` and `outputs/phase2-coverage-combined*`.','',
'## Package and release checks','',
'| Check | Result |','| --- | --- |',
'| Ruff lint and format | Passed with explicit Pyflakes and standard serious pycodestyle rules. The repository-wide formatter changed layout. The existing science tests and byte-identity checks were rerun after formatting. |',
'| Build | Wheel and sdist built via isolated `python -m build` using a local build-dependency wheelhouse. |',
'| Twine | `python -m twine check --strict` passed for both distributions. |',
'| Fresh wheel installation | Passed in a separate Python 3.11 virtual environment with PyPI RDKit 2025.09.6, NumPy 2.4.6 and pandas 2.3.3. `pip check` passed. Import and CLI were verified outside the checkout. |',
'| README quick start | Passed in the installed wheel environment. Printed `aromatic_n`, `pyrimidine`, `diazine`, `n_rich` and `strict_n_rich`. |',
'| Alternate PyPI environment | RDKit 2026.9.3 from PyPI raised `RuntimeError: bad any cast` in a direct RDKit Murcko-scaffold smoke probe on macOS arm64, using both Python 3.11 and Python 3.14. The working conda-forge build passed the full scientific suite. |',
'| Artwork and publication checks | Four Figure 1 formats, five SDFs and five standard PyMOL crops regenerated byte-identically. Figures 2–5 rendered archive-backed variants, and 17 historical SVGs matched manifest digests. Table 1 matches the earlier manuscript’s core numeric columns. |','',
'All GPU training, external-tool benchmarking and original hardware timing reruns remain pending. The [scientific report](SCIENTIFIC_REGRESSION_REPORT.json) records the archived-input checks and open provenance items.']
(repro/'TEST_REPORT.md').write_text('\n'.join(lines)+'\n')

existing=json.loads(subprocess.check_output(['git','show','dcf53ee:reproducibility/REPOSITORY_AUDIT.json']))
index=metrics('phase2-index-final.json')
assert not index['findings']
files=index['files']
with (repro/'MANUSCRIPT_MAPPING.csv').open() as f:
    inventory=Counter(row['item_type'] for row in csv.DictReader(f))
summary={
 'schema_version':2, 'comparison_base':'dcf53ee','status':'local author review; final audit inputs unavailable',
 'public_release_ready':False,'external_publication_performed':False,
 'source_archive':{'original_files_modified':False,'filesystem_entries_listed':10695,'manifest_artifacts_checked':138,'manifest_mismatches':0},
 'audit_inputs':{'manuscript_directory':'present and empty','matched_depth_directory':'present and empty','phase1_snapshots_used_for_edition_labeled_crosswalk':True},
 'inventory_by_item_type':dict(inventory),
 'git':{'before_phase2_commits':1,'new_phase2_commit':'direct child of dcf53ee; see local Git log','remote_configured':False,
   'tracked_file_count':len(files),'largest_tracked_file':max(files,key=lambda x:x['bytes']),
   'tracked_pattern_findings':index['findings'],
   'local_unreachable_objects':{'count':3,'credential_or_key_patterns':0,'absolute_path_patterns':1,'retained_locally':True},
   'commit_identity_metadata':'Historical author and committer contact fields are present and require owner review before publication',
 },
 'verification':{'suite_counts':counts,'total':totals,'coverage':{name:{'line_pct':extract_perc(run)[0],'branch_pct':extract_perc(run)[1]} for name,run in [('baseline_cpu',baseline),('cpu',cpu),('cpu_and_archive',full),('full_plus_artwork',art)]},
   'ruff_check':'passed','ruff_format_check':'passed','isolated_build':'passed','twine_strict':'passed','fresh_wheel_install_and_quick_start':'passed','gpu_reruns':'pending',
   'rdkit_pypi_2026_09_3_macos_arm64':'MurckoDecompose raises bad any cast on tested Python 3.11 and 3.14; full science uses conda-forge build, wheel smoke uses PyPI RDKit 2025.09.6',
 },
 'driver_findings':{'newly_recovered_complete_original_drivers':0,'new_verified_reconstructions':['Module 26 matched-depth summary','Module 30C returned-string failure counts'],'original_driver_boundaries':'See SOURCE_INVENTORY.md. Full original orchestration remains pending wherever identified as absent.'},
 'distribution_review':{'wheel_size_bytes':127253,'sdist_size_bytes':143165,'wheel_private_asset_findings':[],'sdist_private_asset_findings':[],
   'license_options':['BSD-3-Clause','MIT','Apache-2.0','controlled access'],'selected_license':None,'institutional_owner_confirmed':False,
   'redistribution_rights':{'zinc':'pending review and written approval where required','chembl37':'CC BY-SA 3.0 source terms; exact derived package review pending','checkpoints':'pending by artifact','artwork_and_fonts':'pending by asset'},
   'third_party_dependencies':{'rdkit':'BSD-3-Clause','numpy':'BSD-3-Clause plus bundled notices','pandas':'BSD-3-Clause','torch':'mixed bundled licenses; see installed metadata','scikit-learn':'BSD-3-Clause','scipy':'BSD-3-Clause and bundled notices','matplotlib':'Matplotlib license and bundled notices','pillow':'MIT-CMU','contourpy':'BSD-3-Clause','fonttools':'MIT','torch-molecule':'MIT','REINVENT4':'Apache-2.0','PyMOL':'external application, build terms apply'},
   'security_review':{'credential_scope':'Git index and history with pattern checks; no tracked hits; excludes secrets outside repository objects',
     'pytorch':'Known checkpoints are hash-locked before deserialization. Generic historical training resume uses pickle; restrict it to trusted checkpoints. Declared minimum torch version includes versions affected by upstream checkpoint security advisories. A supported deployment pin and a full dependency vulnerability scan remain pending.',
     'figure1':'Artwork workflow executes selected definitions from author-provided preprocessing code. Use the authorized Figure 1 source bundle, whose hashes were verified.',
     'references':['https://github.com/pytorch/pytorch/security/advisories/GHSA-53q9-r3pm-6pq6','https://docs.pytorch.org/docs/stable/generated/torch.load.html'],
   },
 },
 'figure_and_table_artifacts':{'figure1_byte_identical_exports':4,'byte_identical_regenerated_conformers':5,'byte_identical_regenerated_standard_pymol_crops':5,'verified_archived_svg_exports':17,'archive_main_redraws':4,'earlier_supplementary_tables_extracted':19,'historical_table1_core_values_verified':True,'archive_cross_reference_to_table_S34':'10 identities, 7 secondary GATE passes; final layout/columns unresolved'},
 'release_blockers':['Latest manuscript, SI and independent matched-depth per-motif audit inputs unavailable','Original orchestration and final figure layouts still missing for some items','Mode B GPU reruns pending','CPU coverage targets and RDKit PyPI compatibility unresolved','Institutional ownership, software authorship, licensing and redistribution approvals pending','Dependency advisory and trusted-input deployment policy review pending'],
}
(repro/'REPOSITORY_AUDIT.json').write_text(json.dumps(summary,indent=2)+'\n')
