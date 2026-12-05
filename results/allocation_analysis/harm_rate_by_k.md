# P4 harm rate by K

Exploratory, Development-only, owner-authorized; group approval pending. Rates use only valid finite paired nDCG denominators.

| group | step | total_queries | valid_denominator | missing_or_ineligible | gain_count | harm_count | no_change_count | harm_rate | harm_mean_loss |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| All Development | 10->20 | 809 | 809 | 0 | 43 | 84 | 682 | 0.103831891223733 | -0.15764925620214357 |
| Easy | 10->20 | 757 | 757 | 0 | 9 | 84 | 664 | 0.11096433289299867 | -0.15764925620214357 |
| Hard | 10->20 | 52 | 52 | 0 | 34 | 0 | 18 | 0.0 | None |
| All Development | 10->30 | 809 | 809 | 0 | 50 | 98 | 661 | 0.1211372064276885 | -0.18211024511823257 |
| Easy | 10->30 | 757 | 757 | 0 | 10 | 98 | 649 | 0.12945838837516513 | -0.18211024511823257 |
| Hard | 10->30 | 52 | 52 | 0 | 40 | 0 | 12 | 0.0 | None |
| All Development | 10->50 | 809 | 809 | 0 | 54 | 105 | 650 | 0.12978986402966625 | -0.20963842959756834 |
| Easy | 10->50 | 757 | 757 | 0 | 3 | 105 | 649 | 0.13870541611624834 | -0.20963842959756834 |
| Hard | 10->50 | 52 | 52 | 0 | 51 | 0 | 1 | 0.0 | None |
| All Development | 10->100 | 809 | 809 | 0 | 52 | 107 | 650 | 0.13226205191594562 | -0.21951627096334866 |
| Easy | 10->100 | 757 | 757 | 0 | 0 | 107 | 650 | 0.14134742404227213 | -0.21951627096334866 |
| Hard | 10->100 | 52 | 52 | 0 | 52 | 0 | 0 | 0.0 | None |

Easy/Hard are Oracle-outcome-derived groups; these conditional decompositions are not evidence of intrinsic query difficulty, and all-query statistics are unaffected.
