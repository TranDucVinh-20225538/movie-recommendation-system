## Exp1 — full dataset, per-user temporal split

| method | task | RMSE | MAE | n_test_rows | train_seconds | peak_rss_mb | Precision@5 | Recall@5 | NDCG@5 | Precision@10 | Recall@10 | NDCG@10 | Precision@20 | Recall@20 | NDCG@20 | n_users_eval | frac_users_with_recs | note |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| GlobalMean | rating | 1.0550 | 0.8302 | 5007454 | 0.0 | 1741 |  |  |  |  |  |  |  |  |  |  |  |  |
| UserItemBias | rating | 0.8874 | 0.6748 | 5007454 | 0.4 | 1741 |  |  |  |  |  |  |  |  |  |  |  |  |
| Popular | topk |  |  |  | 0.1 | 1741 | 0.0455 | 0.0281 | 0.0457 | 0.0386 | 0.0474 | 0.0459 | 0.0329 | 0.0799 | 0.0625 | 10000 | 1.0000 |  |
| ALS | topk |  |  |  | 134.9 | 1741 | 0.0547 | 0.0339 | 0.0554 | 0.0544 | 0.0672 | 0.0620 | 0.0525 | 0.1288 | 0.0932 | 10000 | 1.0000 |  |
| ALS_tuned | topk |  |  |  | 97.9 | 1741 | 0.0712 | 0.0438 | 0.0725 | 0.0690 | 0.0845 | 0.0793 | 0.0634 | 0.1541 | 0.1147 | 10000 | 1.0000 | {"factors": 64, "alpha": 0.3, "reg": 0.1, "iterations": 15, "conf": "rating"} |
| SVD | rating | 0.8044 | 0.6071 | 5007454 | 67.4 | 1741 |  |  |  |  |  |  |  |  |  |  |  |  |
| SVD_topk | topk |  |  |  | 67.4 | 1741 | 0.0140 | 0.0086 | 0.0143 | 0.0117 | 0.0142 | 0.0140 | 0.0097 | 0.0234 | 0.0188 | 10000 | 1.0000 |  |
| SVD_topk_filtered | topk |  |  |  | 67.4 | 1741 | 0.0467 | 0.0286 | 0.0488 | 0.0404 | 0.0492 | 0.0490 | 0.0345 | 0.0834 | 0.0665 | 10000 | 1.0000 | {"min_count": 0, "beta": 1.0} |
| EASE | topk |  |  |  | 108.1 | 2377 | 0.0755 | 0.0463 | 0.0778 | 0.0717 | 0.0882 | 0.0835 | 0.0659 | 0.1609 | 0.1205 | 10000 | 1.0000 | lambda=1000.0 |
| ItemKNN_all_topk | topk |  |  |  | 94.6 | 2377 | 0.0708 | 0.0431 | 0.0740 | 0.0626 | 0.0762 | 0.0753 | 0.0529 | 0.1274 | 0.1016 | 10000 | 1.0000 | k_neighbors=None |
| ItemKNN_topk | topk |  |  |  | 5.7 | 2377 | 0.0705 | 0.0430 | 0.0737 | 0.0626 | 0.0762 | 0.0751 | 0.0526 | 0.1269 | 0.1012 | 10000 | 1.0000 | top-5000 items only |
| ContentTFIDF | topk |  |  |  | 1.6 | 2377 | 0.0137 | 0.0083 | 0.0148 | 0.0111 | 0.0133 | 0.0140 | 0.0089 | 0.0209 | 0.0180 | 10000 | 0.9974 |  |

User-kNN: skipped on the full dataset (dense user-user similarity does not fit in RAM).

Top-K metrics: 10,000 randomly sampled test users (seed 42); ground truth = each user's first up-to-10 warm test movies. RMSE/MAE: all warm test rows.
