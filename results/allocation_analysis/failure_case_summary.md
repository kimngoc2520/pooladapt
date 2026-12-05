# P4 failure-case summary

Exploratory, Development-only, owner-authorized; group approval pending.

## Allocation Error
Allocation Error is reported descriptively in `allocation_error_analysis.csv` using Tolerance-based Exact, Over, and Under. These counts do not establish targeting quality.

## Mis-targeting
Mis-targeting belongs to P5b and is not computed here because P4 does not establish the required downstream target-quality definition.

## Realized Quality Loss
Realized Quality Loss is reported separately in `realized_quality_loss.csv` using exact measured nDCG@10 values at predicted K. Harm cases in the K-step analysis are Harm cases, not failure cases by themselves.

Easy/Hard are Oracle-outcome-derived groups; these conditional decompositions are not evidence of intrinsic query difficulty, and all-query statistics are unaffected.
