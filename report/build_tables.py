#!/usr/bin/env python3
"""Build LaTeX table fragments for the report from results/full and results/bench."""
import csv, json, re, pathlib
HERE = pathlib.Path(__file__).resolve().parent
RES = HERE.parent / "results"
OUT = HERE / "tables"
OUT.mkdir(exist_ok=True)

def esc(s):
    for a, b in [("\\", "/"), ("&", "\\&"), ("%", "\\%"), ("_", "\\_"), ("#", "\\#"), ("^", "\\^{}")]:
        s = s.replace(a, b)
    return s

def md_tables(path):
    tabs, cur = [], []
    for line in pathlib.Path(path).read_text().splitlines():
        if line.startswith("|"):
            cur.append([c.strip() for c in line.strip().strip("|").split("|")])
        elif cur:
            tabs.append(cur); cur = []
    if cur: tabs.append(cur)
    return [(t[0], t[2:]) for t in tabs]

def csv_rows(path):
    return list(csv.DictReader(open(path)))

def write(name, text):
    (OUT / name).write_text(text)

def fnum(x, d=4):
    return "" if x in ("", None) else f"{float(x):.{d}f}"

def tabular(colspec, header, rows, bold_cols=None, best="max", bold_rows=None):
    """rows: list of list of str. bold_cols: indices where the best value is bold (over rows flagged ok)."""
    best_idx = {}
    if bold_cols:
        for c in bold_cols:
            vals = [(float(r[c]), n) for n, r in enumerate(rows) if r[c] not in ("", None) and (bold_rows is None or n in bold_rows)]
            if vals:
                b = (max if best == "max" else min)(v for v, _ in vals)
                best_idx[c] = b
    lines = [r"\begin{tabular}{" + colspec + "}", r"\toprule", " & ".join(header) + r" \\", r"\midrule"]
    for n, r in enumerate(rows):
        if r == "MID":
            lines.append(r"\midrule"); continue
        cells = []
        for c, v in enumerate(r):
            if c in best_idx and v not in ("", None) and (bold_rows is None or n in bold_rows) and float(v) == best_idx[c]:
                v = r"\textbf{" + v + "}"
            cells.append(v)
        lines.append(" & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"

# ---------- Exp1 rating
e1 = {r["method"]: r for r in csv_rows(RES / "full/exp1_results.csv")}
rows = [[n, fnum(e1[k]["RMSE"]), fnum(e1[k]["MAE"]), fnum(e1[k]["train_seconds"], 1)] for n, k in
        [("GlobalMean", "GlobalMean"), ("UserItemBias", "UserItemBias"), ("SVD (biased MF)", "SVD")]]
write("exp1_rating.tex", tabular("lrrr", ["Method", "RMSE", "MAE", "Train (s)"], rows, bold_cols=[1, 2], best="min"))

# ---------- Exp1 temporal top-k
names = [("Popular", "Popular"), ("ALS (small-data)", "ALS"), ("ALS (tuned)", "ALS_tuned"),
         ("SVD (raw)", "SVD_topk"), ("SVD (filtered)", "SVD_topk_filtered"), ("Item-kNN (5000)", "ItemKNN_topk"),
         ("Item-kNN (all)", "ItemKNN_all_topk"), ("EASE", "EASE"), ("Content TF-IDF", "ContentTFIDF")]
cols = ["Precision@5", "Recall@5", "NDCG@5", "Precision@10", "Recall@10", "NDCG@10", "Precision@20", "Recall@20", "NDCG@20"]
hdr = ["Method", "P@5", "R@5", "N@5", "P@10", "R@10", "N@10", "P@20", "R@20", "N@20"]
rows = [[n] + [fnum(e1[k][c]) for c in cols] for n, k in names]
write("exp1_topk_temporal.tex", tabular("l" + "r" * 9, hdr, rows, bold_cols=range(1, 10)))

# ---------- Exp1 strong top-k
t = md_tables(RES / "full/exp1_topk_strong_results.md")[0]
head, body = t
short = {"Popular": "Popular", "ItemKNN (cosine, all items)": "Item-kNN (cosine)", "EASE (lambda=1000.0)": "EASE",
         "ALS / iALS (implicit, f=128, alpha=20.0, reg=1.0)": "iALS (implicit)", "Content TF-IDF (genres, overview, keywords, cast, director)": "Content TF-IDF"}
rows = [[short[r[0]]] + [f"{float(x):.4f}" for x in r[1:10]] for r in body]
write("exp1_topk_strong.tex", tabular("l" + "r" * 9, hdr, rows, bold_cols=range(1, 10)))
rows = [[short[r[0]]] + [f"{float(x):.4f}" for x in r[10:13]] + [f"{float(r[13]):.1f}", r[14]] for r in body]
write("exp1_strong_liang.tex", tabular("lrrrrr", ["Method", "Recall@20", "Recall@50", "NDCG@100", "Train (s)", "Users"], rows, bold_cols=[1, 2, 3]))

# ---------- training time (Exp1 temporal run)
rows = [[n, fnum(e1[k]["train_seconds"], 1)] for n, k in
        [("UserItemBias", "UserItemBias"), ("Popular", "Popular"), ("ALS (ratings\\_small params)", "ALS"), ("ALS (tuned)", "ALS_tuned"),
         ("SVD (rating; same model gives SVD top-K)", "SVD"), ("EASE", "EASE"), ("Item-kNN (top-5000)", "ItemKNN_topk"),
         ("Item-kNN (all items)", "ItemKNN_all_topk"), ("Content TF-IDF", "ContentTFIDF")]]
write("exp1_times.tex", tabular("lr", ["Method", "Train time (s)"], rows))

# ---------- Exp2
def exp2(csvname, out):
    d = csv_rows(RES / "full" / csvname)
    fr = ["0.1", "0.25", "0.5", "1.0"]
    def get(f, m, c): 
        for r in d:
            if r["train_fraction"] == f and r["method"] == m: return r[c]
    rows = []
    for f in fr:
        rows.append([f"{int(float(f)*100)}\\%", f"{int(get(f,'Popular','train_rows') if False else get(f,'UserItemBias','train_rows')):,}".replace(",", "\\,"),
                     fnum(get(f, "UserItemBias", "RMSE")), fnum(get(f, "SVD", "RMSE")),
                     fnum(get(f, "Popular", "NDCG@10")), fnum(get(f, "ALS", "NDCG@10")), fnum(get(f, "ALS_tuned", "NDCG@10")),
                     fnum(get(f, "Popular", "Recall@20")), fnum(get(f, "ALS", "Recall@20")), fnum(get(f, "ALS_tuned", "Recall@20"))])
    tab = tabular("lrrrrrrrrr", ["Train", "Rows", "Bias", "SVD", "Pop", "ALS", "ALS-t", "Pop", "ALS", "ALS-t"], rows)
    # group header
    tab = tab.replace(r"\toprule", r"\toprule" + "\n" + r" & & \multicolumn{2}{c}{RMSE} & \multicolumn{3}{c}{NDCG@10} & \multicolumn{3}{c}{Recall@20} \\" + "\n" + r"\cmidrule(lr){3-4}\cmidrule(lr){5-7}\cmidrule(lr){8-10}", 1)
    write(out, tab)
    rows = [[f"{int(float(f)*100)}\\%"] + [fnum(get(f, m, "train_seconds"), 1) for m in ["SVD", "ALS", "ALS_tuned"]] for f in fr]
    write(out.replace(".tex", "_time.tex"), tabular("lrrr", ["Train", "SVD (s)", "ALS (s)", "ALS tuned (s)"], rows))
exp2("exp2_results.csv", "exp2_first.tex")
exp2("exp2_last_results.csv", "exp2_last.tex")

# ---------- benchmarks
bd = RES / "bench"
def clean(s): return esc(s).replace("PUBLISHED: ", "").replace("PUBLISHED ", "")
h, b = md_tables(bd / "bench_a_ratings_small_cv.md")[0]
rows = []
for r in b:
    pub = r[0].startswith("PUBLISHED")
    lab = {"GlobalMean": "GlobalMean", "UserItemBias": "UserItemBias"}.get(r[0])
    if r[0].startswith("SVD (ours"): lab = "SVD (ours, Surprise-default settings)"
    if "rounakbanik" in r[0]: lab = r"\textit{Published: Surprise SVD, Banik Kaggle notebook}"
    if "ibtesama" in r[0]: lab = r"\textit{Published: Surprise SVD, ibtesama Kaggle notebook}"
    cell = lambda x: x if x == "" else f"{float(x):.4f}"
    rows.append([lab, cell(r[1]), cell(r[2]), cell(r[3]), cell(r[4])])
write("bench_a.tex", tabular("lrrrr", ["Method", "RMSE", "RMSE std", "MAE", "MAE std"], rows))

h, b = md_tables(bd / "bench_b_random_split_rmse.md")[0]
rows = []
for r in b:
    lab = clean(r[0]).replace("Rendle et al. 2019, ML-10M, 90:10", "Rendle et al.\\ 2019, ML-10M")
    if r[0].startswith("PUBLISHED"): lab = r"\textit{Published: " + lab + "}"
    rows.append([lab, f"{float(r[1]):.4f}", "" if r[2] == "" else f"{float(r[2]):.4f}", "" if r[3] == "" else f"{float(r[3]):.1f}"])
write("bench_b.tex", tabular("lrrr", ["Method", "RMSE", "MAE", "Train (s)"], rows))

h, b = md_tables(bd / "bench_b2_scaling_rmse.md")[0]
rows = [[r[0].replace("%", "\\%"), f"{int(r[1]):,}".replace(",", "\\,"), r[2], r[4], f"{float(r[6]):.1f}"] for r in b]
write("bench_b2.tex", tabular("lrrrr", ["Train ratings", "n", "Bias RMSE", "SVD-64 RMSE", "SVD train (s)"], rows))

h, b = md_tables(bd / "bench_c_strong_generalization.md")[0]
lab = {"Popular": "Popular (ours)", "ItemKNN (cosine, all items)": "Item-kNN (ours)", "EASE (lambda=1000.0)": "EASE (ours)",
       "ALS / iALS (implicit, f=128, alpha=20.0, reg=1.0)": "iALS (ours)", "Content TF-IDF (genres, overview, keywords, cast, director)": "Content TF-IDF (ours)",
       "PUBLISHED Popularity (EASE/Mult-VAE protocol, ML-20M)": r"\textit{Popularity (published)}",
       "PUBLISHED EASE (Steck 2019, ML-20M)": r"\textit{EASE (Steck 2019)}",
       "PUBLISHED Mult-VAE^PR (Liang 2018, ML-20M)": r"\textit{Mult-VAE\textsuperscript{PR} (Liang 2018)}",
       "PUBLISHED tuned iALS (Rendle et al. 2021, ML-20M)": r"\textit{tuned iALS (Rendle et al.\ 2021)}",
       "PUBLISHED RecVAE (Shenbin 2020, ML-20M)": r"\textit{RecVAE (Shenbin 2020)}"}
rows = []
for r in b:
    rows.append([lab[r[0]]] + ["" if x == "" else f"{float(x):.4f}" for x in r[1:4]])
    if r[0] == "Content TF-IDF (genres, overview, keywords, cast, director)": rows.append("MID")
write("bench_c.tex", tabular("lrrr", ["Method", "Recall@20", "Recall@50", "NDCG@100"], rows))

h, b = md_tables(bd / "bench_c2_scaling.md")[0]
rows = [[r[0].replace("%", "\\%"), f"{int(r[1]):,}".replace(",", "\\,"), r[3], r[4], r[5], f"{float(r[6]):.1f}", f"{float(r[7]):.1f}"] for r in b]
write("bench_c2.tex", tabular("lrrrrrr", ["Train users", "\\#users", "Popular", "iALS", "EASE", "iALS (s)", "EASE (s)"], rows))

# ---------- split stats
s = json.load(open(RES / "full/split_stats.json"))
f = lambda x: f"{int(x):,}".replace(",", "\\,")
rows = [["Raw \\texttt{ratings.csv}", f(s["raw_rows_read"]), f(s["users_after_user_sampling"]), f(s["items_after_user_sampling"])],
        ["After filtering ($\\geq$20 per user and per movie)", f(s["rows_after_filter"]), f(s["users_after_filter"]), f(s["items_after_filter"])],
        ["Train (first 80\\% of each user)", f(s["train_rows"]), f(s["train_users"]), f(s["train_items"])],
        ["Test (last 20\\% of each user, warm items)", f(s["test_rows_warm"]), f(s["test_users_warm"]), "--"]]
write("split.tex", tabular("lrrr", ["Stage", "Ratings", "Users", "Movies"], rows))
print("ok", sorted(p.name for p in OUT.iterdir()))
