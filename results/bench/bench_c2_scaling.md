# Benchmark C2 — data-size effect, strong generalization (NDCG@100 vs. fraction of training users)

| train users | #users | #interactions | Popular | ALS (tuned) | EASE | ALS train s | EASE train s (incl. Gram) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 10% | 20414 | 1150793 | 0.1666 | 0.3333 | 0.3551 | 21.4000 | 14.6000 |
| 25% | 51036 | 2921568 | 0.1668 | 0.3379 | 0.3657 | 54.6000 | 14.7000 |
| 50% | 102073 | 5823980 | 0.1670 | 0.3415 | 0.3720 | 101.1000 | 22.9000 |
| 100% | 204147 | 11638846 | 0.1671 | 0.3409 | 0.3759 | 202.5000 | 32.1000 |

Same validation-tuned hyper-parameters at every size; the same 10,000 held-out test users; item vocabulary fixed.
