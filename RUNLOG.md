# RUNLOG

> Replace the bracketed values with the actual outputs produced during the timed run. One entry is added immediately after each experiment.

## Experiment 0 — Metric diagnosis
**Hypothesis:** The operating point is limited mainly by EOT recall because a missed EOT incurs the full 1.6 s timeout, while only holds longer than the selected delay can cause a cutoff.  
**Changed:** Ran `diagnose.py` separately for English and Hindi; counted long holds both by pause and by distinct turn; computed the perfect-ranker oracle.  
**Before:** N/A.  
**After:** English oracle = `[fill]`; Hindi oracle = `[fill]`; binding delays/turn budgets = `[fill]`.  
**Conclusion:** `[State which language/delay is constrained by long-hold turns and how many EOTs must still fire.]`

## Experiment 1 — Logistic regression baseline
**Hypothesis:** Full-turn-normalized energy and F0 features should produce a stable causal ranking across speakers.  
**Changed:** Added energy decay/final level, pyin F0 declination, multi-scale windows, and earlier-pause context; GroupKFold by turn; 3 shuffled seeds.  
**Before:** Oracle only.  
**After:** English `[mean ± std]`; Hindi `[mean ± std]`.  
**Conclusion:** `[fill]`

## Experiment 2 — Shallow HistGradientBoosting
**Hypothesis:** A low-capacity nonlinear model can capture interactions such as low final energy plus terminal F0 without memorizing ~250 pauses.  
**Changed:** `max_depth=3`, `min_samples_leaf=20`, strong L2 regularization.  
**Before:** `[baseline]`.  
**After:** `[score]`.  
**Conclusion:** `[fill]`

## Experiment 3 — RandomForest
**Hypothesis:** Bagged trees may improve robustness to nonlinear speaker-normalized features.  
**Changed:** 500 trees, depth 5, leaf size 8, balanced subsampling.  
**Before:** `[best prior]`.  
**After:** `[score]`.  
**Conclusion:** `[Include whether it overfit or helped only one language.]`

## Experiment 4 — Rank-average ensemble
**Hypothesis:** Averaging ranks, rather than probabilities, should improve the scorer because only ordering is used.  
**Changed:** Averaged within-language ranks from logistic regression, HistGradientBoosting, and RandomForest.  
**Before:** `[best single]`.  
**After:** `[ensemble score]`.  
**Conclusion:** `[fill]`

## Experiment 5 — Joint-language training (losing experiment)
**Hypothesis:** Full-turn normalization may allow one shared ranker to learn language-independent finality cues.  
**Changed:** Concatenated English and Hindi training folds while preserving turn-group separation.  
**Before:** `[per-language score]`.  
**After:** `[joint score]`.  
**Conclusion:** `[Explain whether language-specific energy/F0 relationships caused a loss.]`

## Experiment 6 — Ambitious feature: pitch–energy trajectory interaction
**Hypothesis:** A terminal prosodic contour can be identified from the interaction between declining F0 and fading energy across 0.4/0.8/1.6 s windows.  
**Changed:** Added cross-scale deltas and trajectory interactions without future audio.  
**Before:** `[score]`.  
**After:** `[score]`.  
**Conclusion:** `[Explain gain/loss and whether variance increased.]`

## Final selection
**Selected configuration:** `[model and per-language/joint choice]`.  
**OOF official score:** English `[mean ± std]`; Hindi `[mean ± std]`.  
**Reason:** Selected strictly by official out-of-fold scorer, not AUC or in-sample performance.  
**Submission verification:** Ran `python predict.py --data_dir <held-out-folder> --out predictions.csv` from the submission directory as current working directory.
