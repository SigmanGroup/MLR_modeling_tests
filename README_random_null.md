# Random-descriptor null test (`Random_Descriptor_Null_Test.ipynb`)

Tests whether the descriptors selected for the published models outperform random variables drawn
from a candidate pool of the same size and composition. Kept separate from the matrix-tests
notebook because of its runtime.

## Files

| Path | Contents |
|---|---|
| `Random_Descriptor_Null_Test.ipynb` | Main notebook, both responses |
| `loo_utils.py`, `mlr_utils.py`, `split_utils.py` | Helper modules, shared with the matrix-tests notebook |
| `InputData/lactonization_modeling_outliers_out.xlsx` | Same database as the matrix-tests notebook |
| `OutputData/` | Per-trial results and figures |

## What the test does

A candidate pool as large as the one used here can, in principle, yield a well-fitting model from
variables carrying no chemical information at all. The size of that effect depends on the pool's
actual dimensionality, so it is estimated here rather than assumed.

`classify_pool()` labels every descriptor in the real pool as substrate-only (constant within every
substrate) or catalyst-only (constant within every catalyst). `make_random_pool()` then generates
pools of random normally distributed variables matched to those exact counts, and each pool is
passed through the identical stepwise selection and collinearity filtering used to build the real
models, `N_BOOTSTRAP` times per response.

The reported quantity is how many random pools match or exceed the real model's validation R² on
the same partition. Note that this partition is defined within this notebook and is not identical
to the one behind the published training and validation statistics, so the real-model reference
values quoted here differ slightly from those in the manuscript. The comparison within the test is
unaffected: the real model and all random pools are scored on the same split.

## Runtime

The real candidate pool has roughly 630 columns split between substrate-only and catalyst-only
descriptors, so each random pool is close to full nested-selection scale — this is not a quick
check. A single trial takes on the order of 4–6 minutes. At `N_BOOTSTRAP = 100`, expect 4–10 hours
per response, or 8–20 hours for both.

Run it locally, somewhere it can be left unattended. Results are written to CSV after every trial,
so an interrupted run still leaves usable partial results; reopen the CSV to see how far it got.

To shorten it, reduce `N_BOOTSTRAP` in the data-loading cell. Twenty to thirty trials still give a
usable empirical distribution, with less precision in the tail.

## Structure

Imports → data loading for both responses → function definitions (`classify_pool`,
`make_random_pool`, `_random_null_once`, `random_descriptor_null`, all defined in the notebook
rather than in a helper module, so the procedure is visible alongside its results) →
enantioselectivity run → site-selectivity run.

Each response section computes the real model's validation R² on that section's own split, runs the
bootstrap, and plots the distribution of random-pool validation R² against the real model's value,
together with the relationship between training fit and validation performance across the random
pools.

## Relationship to the other notebook

`matrix_tests_MLRmodeling.ipynb` asks whether the models generalise to substrates and catalysts
absent from training. This notebook asks a different question: whether a pool of this size could
have produced comparable performance from noise. The two are complementary and neither substitutes
for the other.

## Acknowledgements

This project has received funding from the European Union’s Framework Programme for Research and Innovation Horizon Europe (2021-2027) under the Marie Skłodowska-Curie Grant Agreement No. 101206634.

## Cite this work:

Publication - update link after major revisions; Enantioselective γ-Lactonization of Alkyl Chains: Mechanistic Insights from Data-Driven Analysis, Eric Aparicio, Aleria Garcia Roca, David Dalmau, Sethuraman Muthuramalingam, Massimo Bietti, Arnau Call, Matthew S. Sigman, Miquel Costas
