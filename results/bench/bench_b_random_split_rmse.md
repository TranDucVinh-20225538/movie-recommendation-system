# Benchmark B — full ratings, random 90:10 split, RMSE

| method | RMSE | MAE | train s | dataset |
| --- | --- | --- | --- | --- |
| GlobalMean | 1.0651 | 0.8467 |  | ours (~26M ML) |
| UserItemBias | 0.8860 | 0.6773 | 1.0000 | ours (~26M ML) |
| SVD / biased MF (numba SGD), 64 factors, reg 0.01 | 0.7877 | 0.5962 | 110.6000 | ours (~26M ML) |
| SVD / biased MF (numba SGD), 128 factors, reg 0.02 | 0.7888 | 0.5985 | 181.8000 | ours (~26M ML) |
| PUBLISHED: SGD MF (Rendle et al. 2019, ML-10M, 90:10) | 0.7720 |  |  | ML-10M |
| PUBLISHED: Bayesian MF (Rendle et al. 2019, ML-10M, 90:10) | 0.7633 |  |  | ML-10M |
| PUBLISHED: best result reported there (ML-10M, 90:10) | 0.7485 |  |  | ML-10M |

Ours: 26,024,289 ratings, 270,896 users, 45,115 movies, all of them (no filtering), random 90:10 split, seed 42; regularization picked on a 5% validation slice of the training part.
Published: Rendle et al., 'On the Difficulty of Evaluating Baselines' (https://arxiv.org/abs/1905.01395) on MovieLens 10M with the same random 90:10 protocol. **Different dataset** (ML-10M has 10M ratings, ours ~26M with more sparse users/items), so the comparison is indicative only; their baselines were also tuned far more heavily than our short grid.
