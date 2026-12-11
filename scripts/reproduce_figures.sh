#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 3 ]]; then
    echo "Usage: reproduce_figures.sh ARCHIVE_ROOT FIGURE1_INPUTS OUTPUT_DIRECTORY" >&2
    exit 2
fi
archive=$1
figure_one=$2
destination=$3
python_bin=${FIGURE_PYTHON:-python}
mkdir -p "$destination/historical" "$destination/rerender"
for number in 1 2 3 4 5 S01 S02 S03 S04 S05 S06 S07 S08 S09 S10 S11 S12; do
    "$python_bin" -m amortized_molgen.visualization.manuscript "$number" "$archive" \
        "$destination/historical/Figure$number.svg" --figure1-inputs "$figure_one"
done
for number in 2 3 4 5; do
    "$python_bin" -m amortized_molgen.visualization.manuscript "$number" "$archive" \
        "$destination/rerender/Figure$number.svg" --mode rerender
done
