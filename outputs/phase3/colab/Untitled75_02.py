
# ============================================================
# MULTIMOTIF — COMPLETE NUMERICAL RESULTS LOADER
# Modules 1–25 | Recorded results | Source traceability
# ============================================================

from google.colab import drive, data_table
from pathlib import Path
from IPython.display import display, clear_output
import pandas as pd
import ipywidgets as widgets

# 1. Mount Google Drive
if not Path("/content/drive/MyDrive").exists():
    drive.mount("/content/drive")

BASE = Path(
    "/content/drive/MyDrive/gen_CADD_data/"
    "druglike_CVAE_WGAN_motifseeded_MANUSCRIPT_FINAL"
)

# 2. Load the original numerical audit
files = {
    "headline": "MultiMotif_Critical_Results.csv",
    "json_metrics": "MultiMotif_Master_Numerical_Ledger.csv",
    "table_metrics": "MultiMotif_Original_Table_Values.csv",
    "reconciliation": "MultiMotif_Reconciliation.csv",
}

for name, filename in files.items():
    assert (BASE / filename).is_file(), (
        f"Missing {name}: {BASE / filename}"
    )

headline = pd.read_csv(BASE / files["headline"], dtype={"Module": str})
json_metrics = pd.read_csv(BASE / files["json_metrics"],
                           dtype={"Module": str})
table_metrics = pd.read_csv(BASE / files["table_metrics"],
                            dtype={"Module": str})
reconciliation = pd.read_csv(BASE / files["reconciliation"])

# 3. Combine the JSON and CSV numerical records
from_json = pd.DataFrame({
    "Module": json_metrics["Module"],
    "Source file": json_metrics["Source file"],
    "Metric": json_metrics["Metric path"],
    "Value": json_metrics["Recorded value"],
    "Origin": "JSON",
    "Original Google Drive URL":
        json_metrics["Original Google Drive URL"],
})

from_tables = pd.DataFrame({
    "Module": table_metrics["Module"],
    "Source file": table_metrics["Source file"],
    "Metric": (
        table_metrics["Dimension keys"].fillna("")
        + " | "
        + table_metrics["Numeric column"].fillna("")
    ),
    "Value": table_metrics["Recorded value"],
    "Origin": "CSV",
    "Original Google Drive URL":
        table_metrics["Original Google Drive URL"],
})

all_values = pd.concat(
    [from_json, from_tables],
    ignore_index=True
)

all_values["Value"] = pd.to_numeric(
    all_values["Value"], errors="coerce"
)

# 4. Print inventory
print("=" * 70)
print("MULTIMOTIF — COMPLETE NUMERICAL RESULTS")
print("=" * 70)
print(f"Headline scientific metrics: {len(headline):,}")
print(f"JSON numerical entries:      {len(json_metrics):,}")
print(f"CSV numerical entries:       {len(table_metrics):,}")
print(f"TOTAL numerical entries:     {len(all_values):,}")
print(f"Reconciliation checks:       {len(reconciliation):,}")
print("=" * 70)

print("\nRECONCILIATION RESULTS:")
print(reconciliation["Verdict"].value_counts().to_string())

# 5. Enable Colab's interactive table display
data_table.enable_dataframe_formatter()

print("\nHEADLINE SCIENTIFIC RESULTS:")
display(headline)

# 6. Interactive module browser
options = ["ALL"] + sorted(all_values["Module"].dropna().unique())

module_select = widgets.Dropdown(
    options=options,
    value="21" if "21" in options else "ALL",
    description="Module:"
)

output = widgets.Output()

def show_module(change=None):
    with output:
        clear_output(wait=True)
        module = module_select.value

        if module == "ALL":
            subset = all_values
        else:
            subset = all_values[
                all_values["Module"] == module
            ]

        print(f"Module: {module} | {len(subset):,} values")
        display(subset.reset_index(drop=True))

module_select.observe(show_module, names="value")
display(module_select, output)
show_module()

# 7. Save consolidated numerical data to Google Drive
combined_csv = BASE / "MULTIMOTIF_ALL_NUMERICAL_VALUES.csv"
all_values.to_csv(combined_csv, index=False)

print("\n" + "=" * 70)
print("COMPLETE NUMERICAL VALUES SAVED")
print(combined_csv)
print("=" * 70)

# 8. Keep all datasets available for further analysis
RESULTS = {
    "headline": headline,
    "all_values": all_values,
    "json_metrics": json_metrics,
    "table_metrics": table_metrics,
    "reconciliation": reconciliation,
}

print("\nAvailable Python variables:")
print("  RESULTS['headline']")
print("  RESULTS['all_values']")
print("  RESULTS['json_metrics']")
print("  RESULTS['table_metrics']")
print("  RESULTS['reconciliation']")
