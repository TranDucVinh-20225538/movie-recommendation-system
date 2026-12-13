# Hệ thống gợi ý phim (Movie Recommender System)

**Môn:** Web Mining — **Nhóm 19**

Dự án xây dựng hệ thống gợi ý phim trên bộ dữ liệu [The Movies Dataset](https://www.kaggle.com/datasets/rounakbanik/the-movies-dataset) (MovieLens + metadata TMDB). Hai bài toán:

1. **Dự đoán điểm** (rating prediction): RMSE, MAE  
2. **Gợi ý Top-K** (chỉ phim chưa xem): Precision@K, Recall@K, NDCG@K với K ∈ {5, 10, 20}

## Yêu cầu tài nguyên (ước lượng)

| Thành phần | Dung lượng / RAM |
|------------|------------------|
| `data/raw/` (đủ 5 file bắt buộc) | **~230 MB** đĩa (`credits.csv` ~180–190 MB) |
| `ratings.csv` đầy đủ (~26M dòng) | **~700 MB** — **không** tải trong script mặc định |
| Chạy thực nghiệm `ratings_small` | **RAM ~2–4 GB** (đỉnh khi tính ma trận tương đồng item–item) |

## Cấu trúc thư mục

```
scripts/download_data.py   # tải dữ liệu (chỉ file cần thiết)
src/
  data/preprocess.py         # làm sạch & ghép bảng
  split.py                   # chia train/test theo thời gian
  models/                    # baseline, kNN, SVD, ALS, content-based
  metrics.py                 # RMSE, MAE, P@K, R@K, NDCG@K
  experiment/run_exp1.py     # so sánh phương pháp
  experiment/run_exp2.py     # 10/25/50/100% train
  demo.py                    # CLI gợi ý Top-10
results/                     # bảng CSV/Markdown + biểu đồ Exp2
requirements.txt
```

## Tải dữ liệu

Chỉ tải **5 file** dùng trong dự án:  
`ratings_small.csv`, `links_small.csv`, `movies_metadata.csv`, `credits.csv`, `keywords.csv`.

### Cách 1 — Hugging Face (không cần Kaggle, khuyến nghị nếu máy ít dung lượng)

```bash
pip install -r requirements.txt
python scripts/download_data.py --source huggingface
```

Mirror: [jamil1016/Movie_Dataset](https://huggingface.co/datasets/jamil1016/Movie_Dataset).

### Cách 2 — Kaggle API

1. Cài CLI: `pip install kaggle`  
2. Đặt token tại `~/.kaggle/kaggle.json`  
3. Tải **từng file** (không giải nén cả bộ ~944 MB):

```bash
python scripts/download_data.py --source kaggle
```

Script tự **xóa** các file không dùng (ví dụ `ratings.csv`, `links.csv`) nếu có trong `data/raw/`.

## Chạy pipeline

Từ thư mục gốc repo (`PYTHONPATH=.`):

```bash
# Tiền xử lý → data/processed/
python -m src.data.preprocess

# Thực nghiệm 1: so sánh phương pháp
python -m src.experiment.run_exp1

# Thực nghiệm 2: quy mô dữ liệu train + biểu đồ
python -m src.experiment.run_exp2

# Demo CLI
python -m src.demo --user-id 297
```

Seed cố định: `src/config.py` → `RANDOM_SEED = 42`.

## Tiền xử lý & chia dữ liệu

- Ghép rating với `links_small` (`movieId` → `tmdbId`), bỏ ID lỗi.  
- Lọc user/phim có **≥ 5** lượt rating (lặp đến ổn định).  
- Parse JSON: `genres`, `cast`, `crew` (đạo diễn), `keywords`.  
- **Train/Test:** sắp xếp theo `timestamp`, **80%** đầu train, **20%** sau test (không chia ngẫu nhiên).  
- **Test warm-start:** chỉ giữ cặp (user, phim) đã có trong train; báo số dòng/user bị loại (xem `results/split_stats.json`).

## Phương pháp

| Nhóm | Mô hình |
|------|---------|
| Baseline | Trung bình toàn cục; bias user + item (rating) |
| Baseline Top-K | Phim phổ biến nhất (Most Popular) |
| CF | User-kNN, Item-kNN (cosine) |
| MF | SVD / biased matrix factorization (SGD) — rating |
| Implicit | ALS weighted (confidence) — Top-K |
| Content | TF-IDF trên genres + overview + keywords + cast + director |

**Chưa làm:** Neural Collaborative Filtering (NCF), hybrid CF + content (nice-to-have trong đề xuất).

## Kết quả

Sau khi chạy, xem `results/exp1_results.md`, `results/exp2_results.md` và các file CSV/plot.

### Ghi chú về đánh giá Top-K

Với split thời gian toàn cục trên `ratings_small`, tập test warm-start còn **rất nhỏ** (~20 user có interaction trong test mà đã thấy trong train). Ground truth: **M = 10** phim tiếp theo (theo thời gian) trong test warm. Do đó metric Top-K mang tính minh họa; **Popular** thường mạnh vì gợi ý phim được nhiều người xem. **ALS** tối ưu hóa phù hợp latent (implicit), trên split này có thể **không vượt Popular** — xem bảng Exp1.

### Tham khảo số liệu (ratings_small, Hugging Face mirror)

- **SVD RMSE** ~ **0.95** (trong khoảng kỳ vọng ~0.85–0.95 tùy lọc/split).  
- **User–item bias** RMSE ~ **0.94**.  
- Chi tiết đầy đủ: `results/exp1_results.csv`.

## Tài liệu tham khảo

Xem đề xuất nhóm và slide môn học (Machine Learning cơ bản, D2L Recommender Systems, Koren et al. 2009, bộ Movies Dataset trên Kaggle).

## Nhóm 19

Đề xuất dự án: *Hệ thống gợi ý phim* (Web Mining, 26/10/2026).