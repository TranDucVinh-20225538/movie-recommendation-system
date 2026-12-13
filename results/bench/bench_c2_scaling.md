# Benchmark C2 — data-size effect, strong generalization (NDCG@100 vs. fraction of training users)

| train users | #users | #interactions | Popular | ALS (tuned) | EASE | ALS train s | EASE train s (incl. Gram) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 10% | 20414 | 1150793 | 0.1666 | 0.3332 | 0.3551 | 3.1000 | 7.5000 |
| 25% | 51036 | 2921568 | 0.1668 | 0.3379 | 0.3658 | 7.0000 | 13.1000 |
| 50% | 102073 | 5823980 | 0.1670 | 0.3414 | 0.3720 | 13.9000 | 20.8000 |
| 100% | 204147 | 11638846 | 0.1671 | 0.3408 | 0.3759 | 28.1000 | 38.4000 |

Same validation-tuned hyper-parameters at every size; the same 10,000 held-out test users; item vocabulary fixed.
