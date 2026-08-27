# Reading Text Baselines 0.1.0

Experimental population-level baselines trained on real ROAMM, ZuCo, and DERCo targets.
They use runtime text features only and do not claim TRIBE-enhanced training.

| Target | Test rows | Test subjects | Metrics |
|---|---:|---:|---|
| attention | 35830 | 4 | auroc=0.509927, average_precision=0.066963, brier=0.060799, calibration_error=0.004395 |
| processing | 12984 | 3 | mae=0.187818, r2=0.065928 |
| surprisal | 4421 | 2 | mae=0.275612, r2=0.117302 |
| salience | 4438 | 2 | mae=0.174216, r2=-0.000627 |

## Boundaries

- Subject-disjoint train, validation, and test cohorts are preserved.
- Target scaling is fitted on train subjects only.
- Uncertainty radii are fitted on validation subjects only.
- Metrics are computed on held-out test subjects only.
- These models do not establish a causal typography or memory effect.
- A later version may add real aligned TRIBE features under a new artifact version.
