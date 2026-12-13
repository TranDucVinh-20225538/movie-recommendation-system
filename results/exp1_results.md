## Exp1 — So sánh phương pháp (ratings_small)

| method | type | RMSE | MAE | train_seconds | Precision@5 | Recall@5 | NDCG@5 | Precision@10 | Recall@10 | NDCG@10 | Precision@20 | Recall@20 | NDCG@20 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| GlobalMean | rating | 1.1100 | 0.8415 | 0.0001 | nan | nan | nan | nan | nan | nan | nan | nan | nan |
| UserItemBias | rating | 0.9369 | 0.7297 | 0.0063 | nan | nan | nan | nan | nan | nan | nan | nan | nan |
| UserKNN | rating | 1.0840 | 0.8103 | 0.0280 | nan | nan | nan | nan | nan | nan | nan | nan | nan |
| ItemKNN | rating | 0.9905 | 0.7990 | 0.3105 | nan | nan | nan | nan | nan | nan | nan | nan | nan |
| SVD | rating | 0.9507 | 0.7207 | 15.2790 | nan | nan | nan | nan | nan | nan | nan | nan | nan |
| Popular | topk | nan | nan | 0.0033 | 0.0600 | 0.0312 | 0.0811 | 0.0500 | 0.0512 | 0.1001 | 0.0425 | 0.0862 | 0.1260 |
| ALS | topk | nan | nan | 13.4312 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| ContentTFIDF | topk | nan | nan | 0.2317 | 0.0100 | 0.0050 | 0.0315 | 0.0100 | 0.0121 | 0.0494 | 0.0050 | 0.0121 | 0.0494 |
| UserKNN_topk | topk | nan | nan | 0.0280 | 0.0500 | 0.0263 | 0.1496 | 0.0400 | 0.0412 | 0.1817 | 0.0450 | 0.0913 | 0.2056 |
| ItemKNN_topk | topk | nan | nan | 0.3105 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| SVD_topk | topk | nan | nan | 15.2790 | 0.0400 | 0.0225 | 0.0903 | 0.0250 | 0.0287 | 0.0923 | 0.0150 | 0.0338 | 0.1040 |

### Thời gian huấn luyện (giây)

{
  "GlobalMean": 0.00014828100006525347,
  "UserItemBias": 0.00629414699994868,
  "UserKNN": 0.027991854000106287,
  "ItemKNN": 0.31052879900005337,
  "SVD": 15.279021395999962,
  "Popular": 0.003318519999993441,
  "ALS": 13.431206434000046,
  "ContentTFIDF": 0.231691952999995
}

### Chia dữ liệu / Top-K

{
  "test_rows_raw": 18003,
  "test_rows_warm": 1528,
  "test_rows_dropped": 16475,
  "test_drop_fraction": 0.9151252569016275,
  "test_users_raw": 159,
  "test_users_warm": 20,
  "cold_start_users_dropped": 139,
  "train_rows": 72012,
  "train_users": 533,
  "train_items": 3292,
  "topk_eval_users": 20,
  "topk_users_with_M_or_more": 13
}
