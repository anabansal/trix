"""Experiment drivers for every phase of the report.

Phase 1-2  collect.collect + evaluate.evaluate           (Tables 7-10, 12)
Ablations  ablations.run_ablations                        (Table 11)
Phase 3    longform.collect_longform + longform_metrics   (Table 14)
Phase 4    risk.conformal_experiment / error_taxonomy /
           mutation_stats / scorer_strength               (Tables 13, 15-17)
Anchors    anchors.build_calibration                      (Sec. 10.3)
Demo       simulate.demo (synthetic, CPU only)
"""
