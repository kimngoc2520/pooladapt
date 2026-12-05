# P4 realized quality loss

Exploratory, Development-only, owner-authorized; group approval pending. Exact K lookups only; no interpolation.

| operating_point | comparison | group | total_queries | evaluable_queries | not_evaluable | gain_count | harm_count | no_change_count | delta_mean | mean_ndcg_at_k_pred |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| OP1 | Fixed-10 | All Development | 809 | 809 | 0 | 2 | 15 | 792 | -0.002771264558065151 | 0.702496242502484 |
| OP1 | Fixed-10 | Easy | 757 | 757 | 0 | 0 | 15 | 742 | -0.003912410055305136 | 0.7458955390103439 |
| OP1 | Fixed-10 | Hard | 52 | 52 | 0 | 2 | 0 | 50 | 0.013841180469063095 | 0.07070263757075447 |
| OP1 | M_star | All Development | 809 | 809 | 0 | 0 | 65 | 744 | -0.03414779462781186 | 0.702496242502484 |
| OP1 | M_star | Easy | 757 | 757 | 0 | 0 | 15 | 742 | -0.003912410055305136 | 0.7458955390103439 |
| OP1 | M_star | Hard | 52 | 52 | 0 | 0 | 50 | 2 | -0.4743052200391117 | 0.07070263757075447 |
| OP2 | Fixed-10 | All Development | 809 | 809 | 0 | 28 | 51 | 730 | 0.0030020522975772374 | 0.7082695593581264 |
| OP2 | Fixed-10 | Easy | 757 | 757 | 0 | 4 | 51 | 702 | -0.011642500553786692 | 0.7381654485118624 |
| OP2 | Fixed-10 | Hard | 52 | 52 | 0 | 24 | 0 | 28 | 0.21619294669147138 | 0.27305440379316276 |
| OP2 | M_star | All Development | 809 | 809 | 0 | 4 | 81 | 724 | -0.028374477772169473 | 0.7082695593581264 |
| OP2 | M_star | Easy | 757 | 757 | 0 | 4 | 51 | 702 | -0.011642500553786692 | 0.7381654485118624 |
| OP2 | M_star | Hard | 52 | 52 | 0 | 0 | 30 | 22 | -0.27195345381670344 | 0.27305440379316276 |
