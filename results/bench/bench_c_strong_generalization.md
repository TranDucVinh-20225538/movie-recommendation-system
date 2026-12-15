# Benchmark C — strong-generalization Top-K (Liang et al. 2018 / Steck 2019 protocol)

| method | Recall@20 | Recall@50 | NDCG@100 |
| --- | --- | --- | --- |
| Popular | 0.1572 | 0.2318 | 0.1671 |
| ItemKNN (cosine, all items) | 0.2791 | 0.3775 | 0.2813 |
| EASE (lambda=1000.0) | 0.3812 | 0.5027 | 0.3759 |
| ALS / iALS (implicit, f=128, alpha=20.0, reg=1.0) | 0.3515 | 0.4870 | 0.3409 |
| Content TF-IDF (genres, overview, keywords, cast, director) | 0.0501 | 0.0720 | 0.0573 |
| PUBLISHED Popularity (EASE/Mult-VAE protocol, ML-20M) | 0.1620 |  | 0.1910 |
| PUBLISHED EASE (Steck 2019, ML-20M) | 0.3910 | 0.5210 | 0.4200 |
| PUBLISHED Mult-VAE^PR (Liang 2018, ML-20M) | 0.3950 | 0.5370 | 0.4260 |
| PUBLISHED tuned iALS (Rendle et al. 2021, ML-20M) | 0.3950 |  | 0.4250 |
| PUBLISHED RecVAE (Shenbin 2020, ML-20M) | 0.4140 | 0.5530 | 0.4420 |

**Ours** (full `ratings.csv`, MovieLens-derived): ratings >= 4 binarized, users with >= 5 positives (224,147 users), 10,000 validation + 10,000 test users held out (never seen in training); each held-out user's items are split 80% fold-in / 20% target at random; items already in the fold-in are not recommended; item vocabulary = 11,210 items with >= 20 positives among training users (capped at 17,000 so the EASE Gram matrix fits in RAM). Recall@k is normalized by min(k, |target|) and NDCG@100 uses the ideal DCG of min(100, |target|) items, as in Liang et al. Hyper-parameters tuned on the validation users (see results/tuned_params_bench.json): {"itemknn_k": null, "ease_lambda": 1000.0, "als": {"factors": 128, "alpha": 20.0, "reg": 1.0, "iterations": 15}}.

**Published** rows are the numbers reported on **MovieLens-20M** (136k train users, 10k+10k held-out users, ~20k items) in: EASE https://arxiv.org/abs/1905.03375; Mult-VAE https://arxiv.org/abs/1802.05814; iALS https://arxiv.org/abs/2110.14037; RecVAE https://arxiv.org/abs/1912.11160. Popularity is quoted from the same tables. **The datasets differ** (our file is a ~26M-rating MovieLens-derived dump with more, sparser users and items), so only the ordering of methods and rough magnitudes are comparable, not exact values. Mult-VAE and RecVAE are listed as published references only; we did not train them.
