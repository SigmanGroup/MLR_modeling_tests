# Full-matrix validation tests (`matrix_tests_MLRmodeling.ipynb`)

Cross-validation and control tests for the multivariate linear regression models of
site-selectivity and enantioselectivity reported in the accompanying manuscript. The notebook runs
both responses in a single pass.

## Files

| Path | Contents |
|---|---|
| `matrix_tests_MLRmodeling.ipynb` | Main notebook, both responses |
| `loo_utils.py`, `mlr_utils.py`, `split_utils.py` | Helper modules, shared with the null-test notebook |
| `InputData/lactonization_modeling_outliers_out.xlsx` | Descriptor and response database, one sheet per response |
| `InputData/lacto_linear_substrates.xlsx` | External substrates S7–S11 |
| `OutputData/` | Result tables and figures from the run recorded in the notebook |

`mlr_utils.py` and `split_utils.py` derive from the Sigman group `python-modeling` workflow
(https://github.com/SigmanGroup/python-modeling); `loo_utils.py` was written for this work.

## Models

Both models are fitted by bidirectional stepwise regression with a collinearity cutoff of
R² ≥ 0.7, on descriptors normalised to z-scores relative to the training set.

- **Site-selectivity** — three descriptors, y-equidistant 70:30 split, 78 catalyst–substrate pairs.
- **Enantioselectivity** — four descriptors, stratified 80:20 split, 76 pairs (two outlying
  pairings excluded, see the manuscript).

The first cells after data loading let you refit either model with a different descriptor list, to
compare alternatives against the published selections.

## Notebook structure

1. Imports, data loading for both responses, settings
2. `RUN_EXPENSIVE_NESTED` toggle (see below)
3. Enantioselectivity: LOSO → LOCO → one-hot identity baseline → summary
4. Site-selectivity: same sequence
5. External prediction for S7–S11 (enantioselectivity only; the endocyclic pathway is not
   structurally accessible for several of these substrates, so site-selectivity is not defined)
6. Nested descriptor selection for both responses, gated behind `RUN_EXPENSIVE_NESTED`
7. Control tests: Y-mean, Y-scrambling, one-hot interpolation, two-way ANOVA
8. Descriptor correlation clustering
9. Save result tables

Figures are written to `OutputData/Figures/` as each cell runs.

## Tests implemented

**Leave-one-substrate-out and leave-one-catalyst-out.** All observations of one substrate (6 folds)
or one catalyst (13 folds) are withheld, the model coefficients are refitted on the remainder, and
predictions for the withheld group are pooled. This measures generalisation to a group absent from
training, rather than interpolation within the grid.

**One-hot identity baseline.** Catalyst and substrate are encoded as categorical 0/1 labels with
every physical descriptor discarded, and the resulting model is evaluated both on the standard
train/validation split and under LOSO/LOCO. Under the group-wise schemes the held-out group's own
identity column never appears in training, so the baseline cannot extrapolate by construction.

**Nested descriptor selection.** The stepwise search and collinearity filtering are rerun from the
full candidate pool independently within every fold, rather than holding the published descriptors
fixed. This tests whether the selection procedure generalises, not only the selected model.

**Control tests.** A Y-mean baseline, 1,000 Y-scrambling permutations, and a two-way ANOVA with
2,000 permutations of the response preserving the catalyst–substrate group structure.

**Descriptor correlation clustering.** For each descriptor in the published models, the number of
other pool descriptors correlated at |r| > 0.8 within the same class, against a baseline obtained
from random vectors held constant within the same groups.

## The `RUN_EXPENSIVE_NESTED` toggle

True in the committed notebook, so the saved outputs include the nested results; 
set it to False to skip this section (runs for about 4h in a local machine).

Nested selection reruns the entire stepwise and collinearity search separately for every fold —
13 catalysts and 6 substrates across two responses, 38 full searches. At the real candidate pool
size this took roughly 100 minutes for the enantioselectivity LOSO run and 222 minutes for LOCO;
budget several hours for both responses. Every nested cell checks the flag and prints a skip
message when it is off, so the notebook runs to completion either way.

## Reproducing the reported numbers

Run the notebook top to bottom after restarting the kernel. Changing the split method or ratio in
the data-loading section invalidates the z-score scaling and every downstream result, so re-run
from that cell rather than editing partway through.

## Acknowledgements

This project has received funding from the European Union’s Framework Programme for Research and Innovation Horizon Europe (2021-2027) under the Marie Skłodowska-Curie Grant Agreement No. 101206634.

## Cite this work:

Publication - update link after major revisions; Enantioselective γ-Lactonization of Alkyl Chains: Mechanistic Insights from Data-Driven Analysis, Eric Aparicio, Aleria Garcia Roca, David Dalmau, Sethuraman Muthuramalingam, Massimo Bietti, Arnau Call, Matthew S. Sigman, Miquel Costas

