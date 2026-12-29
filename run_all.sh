#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
python_bin="${PYTHON:-python}"
workers="${WORKERS:-2}"

run_simulations() {
    for design in gaussian pch matched; do
        "$python_bin" -m "simu.$design.run" --workers "$workers"
    done
    "$python_bin" -m simu.summarize
    "$python_bin" -m simu.figures
}

draw_figures() {
    mkdir -p output/figs output/tex
    if [[ "$1" == reference ]]; then
        "$python_bin" -m simu.figures --reference --output-dir output/figs
    else
        cp simu/results/split_curves_power.pdf simu/results/power_grid.pdf output/figs/
    fi
    pdflatex -halt-on-error -interaction=batchmode -output-directory=output/tex figures/flowchart.tex
    cp output/tex/flowchart.pdf output/figs/
    echo "Wrote the two simulation figures and flowchart to output/figs/."
}

case "${1:-all}" in
    figures) draw_figures reference ;;
    simulations) run_simulations ;;
    all) run_simulations; draw_figures computed ;;
    *) echo "Usage: bash run_all.sh [figures|simulations|all]" >&2; exit 2 ;;
esac
