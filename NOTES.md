# NOTES

1. The scorer sweeps threshold and delay, so the useful object is the ordering of EOT scores rather than calibrated probabilities.
2. At delay `d`, a hold can cause a false cutoff only when its duration exceeds `d`; shorter holds are free false positives.
3. The cutoff budget is therefore determined by the number of distinct turns containing a long hold, not by the raw count of all hold pauses.
4. A missed EOT pays the full 1.6 s timeout, approximately four times a typical operating delay, so EOT recall usually dominates.
5. The metric plateaus when further suppression of long-hold turns would push genuine EOTs below the same ranking threshold.
6. The exact plateau should be reported from `diagnose.py` as `[X]` suppressible English turns and `[Y]` suppressible Hindi turns at the selected delay.
7. All features are causal and use only audio ending at `pause_start`; current duration, `pause_end`, `pause_index`, and total pause count are excluded.
8. Full-turn energy and pyin-F0 normalization reduces speaker and language scale differences while retaining finality cues.
9. English is expected to rely more on energy decay, while Hindi may gain more from terminal F0 position and slope.
10. Final model selection is based only on repeated turn-grouped out-of-fold official scores, never training-set scores or AUC.
