import csv
import re
import subprocess
from pathlib import Path

path = Path('reproducibility/MANUSCRIPT_MAPPING.csv')
base = subprocess.check_output(['git', 'show', f'dcf53ee:{path}'], text=True)
reader = csv.DictReader(base.splitlines(keepends=True))
rows = list(reader)
print(reader.fieldnames)
print([next(iter(row.values())) for row in rows[:21]])
fields = [*reader.fieldnames, 'item_type', 'source_edition', 'reproduction_level', 'inventory_note']
legacy_main = Path('outputs/NCS_MultiMotif_Manuscript_Results_Figure_First_Revised.txt').read_text()
legacy_si = Path('outputs/NCS_MultiMotif_SI_NCS_Submission_Formatted.txt').read_text()
notes = dict(re.findall(r'^Supplementary Note (\d+)\. (.+)$', legacy_si, re.M))
figures = dict(re.findall(r'^Figure (S\d+)\. ([^.]+)\.', legacy_si, re.M))
tables = dict(re.findall(r'^Table (S\d+)\. (.+)$', legacy_si, re.M))
main = dict(re.findall(r'^Fig\. (\d+) \| ([^.]+)\.', legacy_main, re.M))
archive_revision = 'Earlier local manuscript and SI, archive-linked where identified'
latest_missing = 'Latest manuscript and SI unavailable in designated input directory'
reference = 'Historical numbered edition only. Confirm numbering, content and artwork with latest DOCX.'
descriptive = {1, 2, 3, 11, 14, 15, 16, 18, 19}
table_numbers = {4:'latent_endpoints', 5:'matched_generation', 6:'archive statistical summaries', 7:'archive timing summaries', 8:'archive timing summaries', 9:'reinvent_scaling', 10:'reinvent_three_seeds', 12:'oxygen_sulfur', 13:'oxygen_sulfur', 17:'reinvent_scaling'}
for row in rows:
    name = row['experiment']
    row.update(item_type='scientific claim', source_edition=archive_revision, reproduction_level='See analysis and test reports', inventory_note=reference)
    if name == 'Matched-depth source positivity':
        row.update(status='B · verified reconstruction against reported aggregate rows', original_implementation='Original analysis executable unavailable', configuration='Specified Supplementary Note 24.5 protocol', input_artifacts='archive:MULTIMOTIF_MODULE26_FIXED_LATENT_TRANSPORT_V1/run_20261208_090415/ALL_150000_ATTEMPTS.csv.gz', checkpoint='', analysis='audit --analysis matched_depth', supplementary_note='24.5 (number supplied by author)', expected_output='4 aggregate and 40 per-request rows using archive flags', sha256='77551978177e3b27dd88f3d7990bd3a49619cf573ad29cd80fa2922d1cba0787', source_edition='Protocol and aggregate reference supplied in task', reproduction_level='Aggregate numerical reproduction verified', inventory_note='Per-request independent reference comparison awaits original audit CSVs.')
    if match := re.fullmatch(r'Figure (S?)(\d+)', name):
        prefix, number = match[1], int(match[2])
        row['item_type'] = 'figure'
        if prefix and number > 12:
            row.update(status='Expected numbered item', source_edition=latest_missing, reproduction_level='Pending', inventory_note='Caption, source data, panels, and final reproduction command unverified.')
        elif prefix:
            row.update(status='Earlier SI artwork available', reproduction_level='Archived export only', inventory_note=f'{figures[prefix+str(number)]}. {reference}')
        elif number == 1:
            row.update(status='Original Figure 1 pipeline verified', reproduction_level='Byte-identical regeneration of four formats', inventory_note='Verified against author-staged Figure 1 provenance. The latest DOCX cross-reference awaits the supplied edition.')
        else:
            row.update(status='Earlier / archive figure variants available', reproduction_level='Partial data-driven rerender; latest layout and numeric panel equivalence pending', inventory_note=f'Earlier manuscript caption concerns {main[str(number)]}. {reference}')
            if number == 4:
                row['inventory_note'] += ' Archived six-panel and later four-panel designs coexist.'
            if number == 5:
                row['inventory_note'] += ' Earlier DOCX shows O/S adaptation. The current archive renderer uses common-origin structures. The simplified notebook continuation needs a missing plotting cell.'
    if match := re.fullmatch(r'Supplementary Table S(\d+)', name):
        number = int(match[1])
        if number > 19:
            row.update(item_type='table · classification pending', status='Expected numbered item', source_edition=latest_missing, reproduction_level='Pending', inventory_note='Editorial contents and classification await latest SI.')
        else:
            kind = 'descriptive methods / provenance' if number in descriptive else 'computational results'
            row.update(item_type=f'table · {kind}', status=f'Earlier SI · {kind}', reproduction_level='DOCX extraction verified' if number in descriptive else 'DOCX extraction verified; assess linked scientific results separately', inventory_note=f'{tables[f"S{number}"]} {reference}')
            if number in descriptive:
                row['expected_output'] = 'Descriptive or interpretive. No computational regeneration script required for this edition.'
            elif number in table_numbers:
                row['analysis'] = f'{row["analysis"]}; {table_numbers[number]}'
    if name == 'Table 1':
        row.update(item_type='table · computational results', status='Earlier manuscript six-method table', reproduction_level='Numerical reproduction of core counts and rates', inventory_note='Earlier paper reports 50,000 attempts per method. Layout and numerical equivalence to the latest DOCX remain unverified.')

def append(**values):
    rows.append(dict.fromkeys(fields, '') | values)

append(experiment='Graph DiT and CVAE returned-string failure analysis', status='B · Module 30C diagnostic reconstruction', original_implementation='Original Module 30C driver unavailable', configuration='Module 30 LOCKED_CONFIG.json; RDKit 2026.09.3', input_artifacts='archive:MULTIMOTIF_MODULE30_FINAL_VALIDATION_V1/ORIGINAL_BENCHMARK_ATTEMPTS.csv.gz', analysis='audit --analysis failure_modes', manuscript_section='Graph DiT comparison and failure modes', expected_output='Failure counts classified by parser, sanitizer and connectedness', item_type='scientific claim', source_edition='Module 30 report', reproduction_level='Numerical reproduction verified', inventory_note='Independent comparison against 30C_FAILURE_MODES/FAILURE_REASON_COUNTS.csv; qualification remains historical.')
for number in range(1,25):
    known = str(number) in notes
    append(experiment=f'Supplementary Note {number}', status='Earlier numbered note mapped' if known else 'Expected numbered note', manuscript_section=notes.get(str(number),'Final section title unverified'), supplementary_note=str(number), item_type='supplementary note', source_edition=archive_revision if known else latest_missing, reproduction_level='Documentation' if known else 'Pending', inventory_note=reference if known else ('Protocol from task verifies matched-depth aggregates; exact final note text unavailable.' if number == 24 else 'Final note text and claim cross-references unavailable.'))
with path.open('w', newline='') as f:
    writer = csv.DictWriter(f, fieldnames=fields, lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
