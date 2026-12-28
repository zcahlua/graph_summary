# Reproducing E1–E4

All observations are synthetic. The supplied checks use local data only and require no model weights. The exact checks use Python 3.9 or newer and its standard library. For the pilot we tested Python 3.12.16 with NumPy 2.3.5. Do not pass -O. Use the following commands from this directory.

~~~sh
python3 -I -B verify_exact.py
python3 -I -B catalogs/verify.py
python3 -I -B verify_pilot.py
python3 -I -B training/pilot.py
~~~

The pilot check and input check need NumPy. The first two are exact integer or rational calculations. Per-program logs are in [logs](logs/). The input check does not import PyTorch.

## What each program checks

1. **E1 and E2.** verify_exact.py uses a multinomial occupancy calculation independent of the original experiments. It checks 16 finite problems, including all legal observations, 1,923,584 conditional means in total, 3,164 exact perturbation ratios and 388 matched support comparisons. The source CSVs are data/minimax.csv and data/min_bits.csv for E1, and data/ratios.csv, data/summary.csv and data/matched.csv for E2. The selected law strings and graph edge orders are part of the verifier.
2. **Product catalogs.** catalogs/verify.py checks all seven finite lower and upper certificates with integer intervals. It reads catalogs/catalogs.json and catalogs/catalog_proofs.json. The test laws are treated as exact binary rationals and normalized. Each block is free to choose any law in a catalog. This post hoc problem differs from the 128 jointly sampled triples.
3. **E3 and E4.** verify_pilot.py checks the 760,704 labels by a second implementation, the complete test grid and all 6,720 validation scores for 336 fits. Each family has one NPZ with counts, flags, reference, test probabilities, residual targets, training and validation query indices, normalization constants and 48 arrays of standardized predictions. All arrays are numeric and load with allow_pickle=False. Original binary64 signed log errors are recoverable using the following exact operation order in NumPy.

~~~python
delta = prediction.astype("float64") * sigma + mu - test_y
relative_error = abs(numpy.expm1(delta))
~~~

For compact storage, the standardized prediction was recovered by undoing the normalization of the recorded residual and rounding to binary32. Reapplying the expression above reproduced the archived signed log differences entry by entry on all 24,127,488 entries. The verifier compares the digest of each little-endian binary64 error array with data/records.csv before deriving statistics. Each test family has 128 triples and all 561 legal count pairs. Flags 0, 1 and 2 mark training, validation and reserved counts. The family name box here refers to the finite generator of Appendix Z.7. Its test behavior is not a measurement of the asymptotic interval theorem.

The trained networks are compared on exactly the stored grid. The analytic comparison uses a simulated single-precision feature vector and a double-precision decoder, once per family. No original training checkpoints were available. The archive allows statistical replay and new fits. It cannot restore the prior fitted parameters. Minor arithmetic differences in regenerated labels and simulated special functions are possible across platforms.

## Rebuilding the typeset tables

The script supports either generating into a new directory or checking the files in an extracted paper directory. It reads the archived tables and arrays. Run verify_pilot.py first to check the source metrics.

~~~sh
python3 -I -B make_tables.py --create new-tables
python3 -I -B make_tables.py --check ../paper/tables
~~~

For the second command, replace ../paper by the actual extracted source path. Percentages are rendered once. The pilot table means average the per-entry errors over three seeds. Each maximum column corresponds to one fit. The final All seven panel takes a maximum over the family maxima for each seed.

## Optional fresh fits

The independent sample-generation and fitting modules are in training/gs. Their mathematical operations follow the pilot implementation. Comments and messages have been edited for this package. The CPU command below compares regenerated inputs with the saved arrays. Random indices and counts should agree. Floating-point laws and labels can differ slightly with the platform.

~~~sh
python3 -I -B training/pilot.py --regenerate
~~~

Fresh fitting is separate from verification. The recorded environment used Ubuntu 24.04.3, Python 3.12.13, PyTorch 2.7.0+cu128 and NumPy 2.4.2. Use a compatible CUDA environment for this optional step. The runner uses the saved arrays with the same splits, public-query assignments and normalization as the pilot. It creates a new output directory and rejects an existing one.

~~~sh
python3 -I -B training/pilot.py --case mixture role 16 0 --out new-fit
python3 -I -B training/pilot.py --all --out new-grid
~~~

The --all command is a full training experiment. It is not needed to reproduce any reported summary. Case keys are listed in data/records.csv. Each device run uses the same training budget, validation metric and checkpoint rule. The data hash in a fresh fit identifies its source family cache before repacking. The package checksums identify the actual distributed files.
