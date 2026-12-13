# Benchmark A — ratings_small, random 5-fold CV

| method | RMSE (mean) | RMSE (std) | MAE (mean) | MAE (std) |
| --- | --- | --- | --- | --- |
| GlobalMean | 1.0581 | 0.0066 | 0.8498 | 0.0054 |
| UserItemBias | 0.8985 | 0.0050 | 0.6886 | 0.0033 |
| SVD (ours, numba; Surprise-default settings) | 0.8976 | 0.0035 | 0.6908 | 0.0024 |
| scikit-surprise SVD (defaults) | 0.8969 | 0.0034 | 0.6906 | 0.0033 |
| scikit-surprise SVD++ (defaults) | 0.8858 | 0.0049 | 0.6789 | 0.0036 |
| PUBLISHED: Surprise SVD, rounakbanik Kaggle notebook (ratings_small, 5-fold) | 0.8963 |  |  |  |
| PUBLISHED: Surprise SVD, ibtesama Kaggle notebook (ratings_small, 5-fold) | 0.8976 |  |  |  |

Same data file as the notebooks (`ratings_small.csv`, 100,004 ratings), random 5-fold CV. Published values are copied from the notebooks' printed output (sources: https://www.kaggle.com/code/rounakbanik/movie-recommender-systems and the ibtesama notebook); they use the Surprise library's own folds, ours use a seeded random 5-fold split, so equal numbers are not expected to the last digit.
