# Reliability of deflated Newton solvers for gene network steady states near bifurcations

Code and data for the paper by Jumiatul Khusnah.

## Quick start (Google Colab)
Upload `Grafik_paper_Colab.ipynb` to https://colab.research.google.com and choose Runtime > Run all.
It draws Figures 1-14 from the stored results.

## Requirements (local)
Python 3 (tested with 3.13), numpy, scipy, mpmath, matplotlib.

    pip install -r requirements.txt

## Reproduce all results (run in this order, inside this folder)
| Script | Output |
|---|---|
| run_experiments.py | results.json |
| run_extra.py | extra.json, basins.npz |
| run_more.py | more.json |
| run_boxcost.py | boxcost.json |
| make_figures.py | fig1-fig10 |
| make_tables.py | tables of the main experiments |
| make_more.py | fig11-fig13 and their tables |
| fold_theory.py | tab_fold.tex |
| run_stability.py | fig14.png, tab_example.tex |

The full run takes about half an hour on 2 CPU cores. Random seeds are fixed.
`solvers.py` contains the models and solvers. File names fig1-fig14 are not the figure
numbers used in the paper.
