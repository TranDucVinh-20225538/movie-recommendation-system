## Exp2 — Ảnh hưởng kích thước tập train

| train_fraction | train_rows | method | task | train_seconds | RMSE | MAE | Precision@5 | Precision@10 | Precision@20 | Recall@5 | NDCG@5 | Recall@10 | NDCG@10 | Recall@20 | NDCG@20 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.1000 | 7201 | UserItemBias | rating | 0.0018 | 1.1068 | 0.8335 | nan | nan | nan | nan | nan | nan | nan | nan | nan |
| 0.1000 | 7201 | SVD | rating | 1.4884 | 1.1120 | 0.8432 | nan | nan | nan | nan | nan | nan | nan | nan | nan |
| 0.1000 | 7201 | Popular | topk | 0.0012 | nan | nan | nan | nan | nan | nan | nan | nan | nan | nan | nan |
| 0.1000 | 7201 | ALS | topk | 1.1077 | nan | nan | nan | nan | nan | nan | nan | nan | nan | nan | nan |
| 0.2500 | 18003 | UserItemBias | rating | 0.0028 | 1.1165 | 0.8319 | nan | nan | nan | nan | nan | nan | nan | nan | nan |
| 0.2500 | 18003 | SVD | rating | 3.7051 | 1.1270 | 0.8538 | nan | nan | nan | nan | nan | nan | nan | nan | nan |
| 0.2500 | 18003 | Popular | topk | 0.0011 | nan | nan | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| 0.2500 | 18003 | ALS | topk | 3.4917 | nan | nan | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| 0.5000 | 36006 | UserItemBias | rating | 0.0031 | 1.0337 | 0.7887 | nan | nan | nan | nan | nan | nan | nan | nan | nan |
| 0.5000 | 36006 | SVD | rating | 7.5266 | 1.1100 | 0.8428 | nan | nan | nan | nan | nan | nan | nan | nan | nan |
| 0.5000 | 36006 | Popular | topk | 0.0016 | nan | nan | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| 0.5000 | 36006 | ALS | topk | 6.2908 | nan | nan | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| 1.0000 | 72012 | UserItemBias | rating | 0.0069 | 0.9369 | 0.7297 | nan | nan | nan | nan | nan | nan | nan | nan | nan |
| 1.0000 | 72012 | SVD | rating | 15.0791 | 0.9507 | 0.7207 | nan | nan | nan | nan | nan | nan | nan | nan | nan |
| 1.0000 | 72012 | Popular | topk | 0.0024 | nan | nan | 0.0600 | 0.0500 | 0.0425 | 0.0312 | 0.0811 | 0.0512 | 0.1001 | 0.0862 | 0.1260 |
| 1.0000 | 72012 | ALS | topk | 13.3613 | nan | nan | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
