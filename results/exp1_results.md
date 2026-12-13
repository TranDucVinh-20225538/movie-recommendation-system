## Exp1 — method comparison (per-user temporal split)

| method | type | RMSE | MAE | train_seconds | Precision@5 | Recall@5 | NDCG@5 | Precision@10 | Recall@10 | NDCG@10 | Precision@20 | Recall@20 | NDCG@20 | n_users_eval | Precision@5_rel4 | Recall@5_rel4 | NDCG@5_rel4 | Precision@10_rel4 | Recall@10_rel4 | NDCG@10_rel4 | Precision@20_rel4 | Recall@20_rel4 | NDCG@20_rel4 | n_users_rel4 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| GlobalMean | rating | 1.0523 | 0.8353 | 0.0009 |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| UserItemBias | rating | 0.9046 | 0.6897 | 0.0068 |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| UserKNN | rating | 0.9864 | 0.7664 | 0.0283 |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| ItemKNN | rating | 0.9138 | 0.7029 | 0.3366 |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| SVD | rating | 0.9174 | 0.7026 | 16.3673 |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| Popular | topk |  |  | 0.0036 | 0.0414 | 0.0266 | 0.0434 | 0.0365 | 0.0460 | 0.0445 | 0.0313 | 0.0765 | 0.0602 | 671.0000 | 0.0419 | 0.0344 | 0.0472 | 0.0348 | 0.0561 | 0.0498 | 0.0296 | 0.0925 | 0.0665 | 658.0000 |
| ALS | topk |  |  | 0.3970 | 0.0519 | 0.0335 | 0.0535 | 0.0526 | 0.0686 | 0.0620 | 0.0478 | 0.1217 | 0.0887 | 671.0000 | 0.0429 | 0.0361 | 0.0497 | 0.0447 | 0.0763 | 0.0634 | 0.0389 | 0.1304 | 0.0873 | 658.0000 |
| ContentTFIDF | topk |  |  | 3.5840 | 0.0212 | 0.0122 | 0.0246 | 0.0188 | 0.0213 | 0.0233 | 0.0142 | 0.0322 | 0.0291 | 671.0000 | 0.0210 | 0.0150 | 0.0245 | 0.0188 | 0.0261 | 0.0255 | 0.0147 | 0.0394 | 0.0321 | 658.0000 |
| UserKNN_topk | topk |  |  | 0.0283 | 0.0674 | 0.0433 | 0.0682 | 0.0602 | 0.0763 | 0.0720 | 0.0539 | 0.1343 | 0.1016 | 671.0000 | 0.0690 | 0.0539 | 0.0732 | 0.0582 | 0.0916 | 0.0799 | 0.0505 | 0.1593 | 0.1107 | 658.0000 |
| ItemKNN_topk | topk |  |  | 0.3366 | 0.0271 | 0.0171 | 0.0254 | 0.0288 | 0.0363 | 0.0309 | 0.0273 | 0.0675 | 0.0468 | 671.0000 | 0.0149 | 0.0145 | 0.0154 | 0.0170 | 0.0323 | 0.0226 | 0.0172 | 0.0632 | 0.0360 | 658.0000 |
| SVD_topk | topk |  |  | 16.3673 | 0.0137 | 0.0085 | 0.0153 | 0.0124 | 0.0153 | 0.0154 | 0.0107 | 0.0262 | 0.0210 | 671.0000 | 0.0158 | 0.0099 | 0.0172 | 0.0143 | 0.0191 | 0.0181 | 0.0124 | 0.0331 | 0.0250 | 658.0000 |

### Training time (seconds)

```json
{
  "GlobalMean": 0.0009159870000985393,
  "UserItemBias": 0.006829283000115538,
  "UserKNN": 0.0283228280000003,
  "ItemKNN": 0.33660421200011115,
  "SVD": 16.36732661499991,
  "Popular": 0.0035742959998970036,
  "ALS": 0.3969821660002708,
  "ContentTFIDF": 3.5840336400001434
}
```

### Split / tuning

```json
{
  "split_type": "per_user_temporal",
  "min_ratings_for_split": 10,
  "train_frac": 0.8,
  "users_train_only": 0,
  "users_with_test": 671,
  "test_rows_raw": 18257,
  "test_rows_warm": 18247,
  "test_rows_dropped_cold_item": 10,
  "test_drop_fraction": 0.0005477351152982646,
  "test_users_raw": 671,
  "test_users_warm": 671,
  "cold_item_only_in_test": 10,
  "train_rows": 71758,
  "train_users": 671,
  "train_items": 3491,
  "topk_eval_users_chronological": 671,
  "topk_avg_gt_size": 8.670640834575261,
  "tuned_params": {
    "KNN_NEIGHBORS": 50,
    "SVD_LATENT_DIM": 64,
    "ALS_LATENT_DIM": 64,
    "ALS_ALPHA": 12.0,
    "ALS_ITERATIONS": 20,
    "val_ndcg@10": {
      "UserKNN": 0.08640071322526417,
      "SVD": 0.021087904650459604,
      "ALS": 0.06392557886423696
    }
  }
}
```
