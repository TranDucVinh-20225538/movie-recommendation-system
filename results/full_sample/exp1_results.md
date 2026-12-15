## Exp1 — full dataset, per-user temporal split

| method | task | RMSE | MAE | n_test_rows | train_seconds | peak_rss_mb | Precision@5 | Recall@5 | NDCG@5 | Precision@10 | Recall@10 | NDCG@10 | Precision@20 | Recall@20 | NDCG@20 | n_users_eval | frac_users_with_recs | note |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| GlobalMean | rating | 1.0537 | 0.8303 | 469137 | 0.0 | 359 |  |  |  |  |  |  |  |  |  |  |  |  |
| UserItemBias | rating | 0.8932 | 0.6801 | 469137 | 0.0 | 359 |  |  |  |  |  |  |  |  |  |  |  |  |
| Popular | topk |  |  |  | 0.0 | 359 | 0.0458 | 0.0285 | 0.0471 | 0.0382 | 0.0474 | 0.0469 | 0.0328 | 0.0806 | 0.0638 | 10000 | 1.0000 |  |
| ALS | topk |  |  |  | 3.0 | 359 | 0.0518 | 0.0324 | 0.0520 | 0.0516 | 0.0647 | 0.0588 | 0.0503 | 0.1257 | 0.0894 | 10000 | 1.0000 |  |
| SVD | rating | 0.8396 | 0.6369 | 469137 | 3.8 | 561 |  |  |  |  |  |  |  |  |  |  |  |  |
| SVD_topk | topk |  |  |  | 3.8 | 561 | 0.0116 | 0.0070 | 0.0124 | 0.0100 | 0.0120 | 0.0122 | 0.0084 | 0.0201 | 0.0163 | 10000 | 1.0000 |  |
| ItemKNN_topk | topk |  |  |  | 1.0 | 799 | 0.0687 | 0.0423 | 0.0727 | 0.0611 | 0.0756 | 0.0745 | 0.0525 | 0.1285 | 0.1015 | 10000 | 1.0000 | top-5000 items only |
| ContentTFIDF | topk |  |  |  | 0.8 | 799 | 0.0179 | 0.0109 | 0.0200 | 0.0142 | 0.0171 | 0.0187 | 0.0110 | 0.0261 | 0.0233 | 10000 | 0.9976 |  |

User-kNN: skipped on the full dataset (dense ~270k x 270k user-user similarity does not fit in RAM).

Top-K metrics: 10,000 randomly sampled test users (seed 42); ground truth = each user's first up-to-10 warm test movies. RMSE/MAE: all warm test rows.
