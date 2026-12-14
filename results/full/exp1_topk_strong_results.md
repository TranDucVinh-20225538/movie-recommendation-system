## Exp1 Top-K — strong generalization (held-out users, random 80% fold-in / 20% target; Liang/Steck protocol)

| method | P@5 | R@5 | NDCG@5 | P@10 | R@10 | NDCG@10 | P@20 | R@20 | NDCG@20 | Recall@20 (Liang) | Recall@50 (Liang) | NDCG@100 | train_seconds | n_eval_users |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Popular | 0.0924 | 0.0576 | 0.1106 | 0.0756 | 0.0901 | 0.1105 | 0.0608 | 0.1435 | 0.1199 | 0.1572 | 0.2318 | 0.1671 | 0.0000 | 9986 |
| ItemKNN (cosine, all items) | 0.1685 | 0.1239 | 0.2122 | 0.1330 | 0.1837 | 0.2114 | 0.1001 | 0.2581 | 0.2217 | 0.2791 | 0.3775 | 0.2813 | 33.1000 | 9986 |
| EASE (lambda=1000.0) | 0.2386 | 0.1703 | 0.2957 | 0.1883 | 0.2510 | 0.2930 | 0.1427 | 0.3508 | 0.3064 | 0.3812 | 0.5027 | 0.3759 | 39.2000 | 9986 |
| ALS / iALS (implicit, f=128, alpha=20.0, reg=1.0) | 0.1787 | 0.1537 | 0.2255 | 0.1487 | 0.2318 | 0.2378 | 0.1173 | 0.3309 | 0.2611 | 0.3515 | 0.4870 | 0.3409 | 230.0000 | 9986 |
| Content TF-IDF (genres, overview, keywords, cast, director) | 0.0302 | 0.0239 | 0.0399 | 0.0234 | 0.0339 | 0.0394 | 0.0180 | 0.0469 | 0.0417 | 0.0501 | 0.0720 | 0.0573 | 1.5000 | 9986 |

10,000 test users never seen in training (10,000 validation users for tuning), 11,210-item vocabulary, ratings >= 4 binarized. P@K = hits/K, R@K = hits/|target|, NDCG@K ideal DCG over min(K,|target|) (proposal metrics); 'Liang' columns use Recall normalized by min(k,|target|) and NDCG@100, as in the Mult-VAE/EASE papers. Tuned parameters: {"itemknn_k": null, "ease_lambda": 1000.0, "als": {"factors": 128, "alpha": 20.0, "reg": 1.0, "iterations": 15}}. Comparison with published numbers: results/bench/bench_c_strong_generalization.md
