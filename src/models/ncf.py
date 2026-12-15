from __future__ import annotations

from typing import Literal

import numpy as np
import pandas as pd
import torch
from torch import nn

from src import config
from src.matrices import RatingMatrix, build_rating_matrix


class _NeuMF(nn.Module):
    """Neural Matrix Factorization (GMF + MLP fusion, D2L / He et al. 2017)."""

    def __init__(
        self,
        n_users: int,
        n_items: int,
        gmf_dim: int,
        mlp_dim: int,
        mlp_layers: tuple[int, ...],
        dropout: float = 0.2,
    ):
        super().__init__()
        self.user_gmf = nn.Embedding(n_users, gmf_dim)
        self.item_gmf = nn.Embedding(n_items, gmf_dim)
        self.user_mlp = nn.Embedding(n_users, mlp_dim)
        self.item_mlp = nn.Embedding(n_items, mlp_dim)

        layers: list[nn.Module] = []
        in_dim = mlp_dim * 2
        for h in mlp_layers:
            layers.append(nn.Linear(in_dim, h))
            layers.append(nn.ReLU())
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            in_dim = h
        self.mlp = nn.Sequential(*layers)
        self.head = nn.Linear(gmf_dim + in_dim, 1)

        for emb in (self.user_gmf, self.item_gmf, self.user_mlp, self.item_mlp):
            nn.init.normal_(emb.weight, std=0.05)

    def forward(self, u: torch.Tensor, i: torch.Tensor) -> torch.Tensor:
        gmf = self.user_gmf(u) * self.item_gmf(i)
        mlp = self.mlp(torch.cat([self.user_mlp(u), self.item_mlp(i)], dim=-1))
        return self.head(torch.cat([gmf, mlp], dim=-1)).squeeze(-1)


class NCFRecommender:
    """NeuMF recommender supporting rating prediction (MSE) and Top-K ranking (BCE/BPR)."""

    def __init__(
        self,
        task: Literal["topk", "rating"] = "topk",
        gmf_dim: int = config.NCF_GMF_DIM,
        mlp_dim: int = config.NCF_MLP_DIM,
        mlp_layers: tuple[int, ...] = config.NCF_MLP_LAYERS,
        dropout: float = config.NCF_DROPOUT,
        n_epochs: int = config.NCF_EPOCHS,
        batch_size: int = config.NCF_BATCH_SIZE,
        lr: float = config.NCF_LR,
        reg: float = config.NCF_REG,
        num_negatives: int = config.NCF_NEGATIVES,
        loss_type: Literal["bce", "bpr"] = config.NCF_LOSS,
        seed: int = config.RANDOM_SEED,
        device: str | None = None,
    ):
        self.task = task
        self.gmf_dim = gmf_dim
        self.mlp_dim = mlp_dim
        self.mlp_layers = mlp_layers
        self.dropout = dropout
        self.n_epochs = n_epochs
        self.batch_size = batch_size
        self.lr = lr
        self.reg = reg
        self.num_negatives = num_negatives
        self.loss_type = loss_type
        self.seed = seed
        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.rm_: RatingMatrix | None = None
        self.model_: _NeuMF | None = None
        self.global_mean_: float = 0.0

    def _sample_negatives(
        self,
        u_rep: torch.Tensor,
        seen_mask: torch.Tensor,
        n_items: int,
    ) -> torch.Tensor:
        # ponytail: dense bool seen_mask assumes n_users*n_items fits in memory (~2.3MB on ratings_small); swap to CSR lookup for 26M full data
        neg_i = torch.randint(0, n_items, (len(u_rep),), device=self.device)
        bad = seen_mask[u_rep, neg_i]
        while bad.any():
            n_bad = int(bad.sum().item())
            neg_i[bad] = torch.randint(0, n_items, (n_bad,), device=self.device)
            bad = seen_mask[u_rep, neg_i]
        return neg_i

    def fit(self, ratings: pd.DataFrame) -> "NCFRecommender":
        torch.manual_seed(self.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.seed)

        self.rm_ = build_rating_matrix(ratings)
        self.global_mean_ = self.rm_.global_mean
        n_users, n_items = self.rm_.n_users, self.rm_.n_items

        self.model_ = _NeuMF(
            n_users=n_users,
            n_items=n_items,
            gmf_dim=self.gmf_dim,
            mlp_dim=self.mlp_dim,
            mlp_layers=self.mlp_layers,
            dropout=self.dropout,
        ).to(self.device)

        coo = self.rm_.matrix.tocoo()
        pos_u = torch.tensor(coo.row, dtype=torch.long, device=self.device)
        pos_i = torch.tensor(coo.col, dtype=torch.long, device=self.device)
        opt = torch.optim.AdamW(self.model_.parameters(), lr=self.lr, weight_decay=self.reg)

        self.model_.train()
        if self.task == "rating":
            targets = torch.tensor(
                coo.data - self.global_mean_, dtype=torch.float32, device=self.device
            )
            loss_fn = nn.MSELoss()
            n_samples = len(pos_u)
            for _ in range(self.n_epochs):
                perm = torch.randperm(n_samples, device=self.device)
                for s in range(0, n_samples, self.batch_size):
                    idx = perm[s : s + self.batch_size]
                    opt.zero_grad()
                    loss = loss_fn(self.model_(pos_u[idx], pos_i[idx]), targets[idx])
                    loss.backward()
                    opt.step()
        else:
            seen_mask = torch.zeros((n_users, n_items), dtype=torch.bool, device=self.device)
            seen_mask[pos_u, pos_i] = True
            # guard against pathological users who rated every item
            full_users = seen_mask.all(dim=1)
            if full_users.any():
                seen_mask[full_users, 0] = False

            u_rep = pos_u.repeat_interleave(self.num_negatives)
            pi_rep = pos_i.repeat_interleave(self.num_negatives)
            loss_fn = nn.BCEWithLogitsLoss()
            pos_y = torch.ones(len(pos_u), dtype=torch.float32, device=self.device)
            neg_y = torch.zeros(len(u_rep), dtype=torch.float32, device=self.device)
            y_all = torch.cat([pos_y, neg_y])
            u_all = torch.cat([pos_u, u_rep])

            for _ in range(self.n_epochs):
                neg_i = self._sample_negatives(u_rep, seen_mask, n_items)
                if self.loss_type == "bpr":
                    n_samples = len(u_rep)
                    perm = torch.randperm(n_samples, device=self.device)
                    for s in range(0, n_samples, self.batch_size):
                        idx = perm[s : s + self.batch_size]
                        bu = u_rep[idx]
                        opt.zero_grad()
                        diff = self.model_(bu, pi_rep[idx]) - self.model_(bu, neg_i[idx])
                        loss = -torch.nn.functional.logsigmoid(diff).mean()
                        loss.backward()
                        opt.step()
                else:
                    i_all = torch.cat([pos_i, neg_i])
                    n_samples = len(u_all)
                    perm = torch.randperm(n_samples, device=self.device)
                    for s in range(0, n_samples, self.batch_size):
                        idx = perm[s : s + self.batch_size]
                        opt.zero_grad()
                        loss = loss_fn(self.model_(u_all[idx], i_all[idx]), y_all[idx])
                        loss.backward()
                        opt.step()

        self.model_.eval()
        return self

    @torch.no_grad()
    def predict(self, user_ids: np.ndarray, item_ids: np.ndarray) -> np.ndarray:
        assert self.rm_ is not None and self.model_ is not None
        self.model_.eval()
        out = np.full(len(user_ids), self.global_mean_, dtype=float)
        u_idx: list[int] = []
        i_idx: list[int] = []
        pos: list[int] = []
        for idx, (u, m) in enumerate(zip(user_ids, item_ids)):
            ui = self.rm_.user_index.get(int(u))
            ii = self.rm_.item_index.get(int(m))
            if ui is not None and ii is not None:
                u_idx.append(ui)
                i_idx.append(ii)
                pos.append(idx)
        if pos:
            ut = torch.tensor(u_idx, dtype=torch.long, device=self.device)
            it = torch.tensor(i_idx, dtype=torch.long, device=self.device)
            raw = self.model_(ut, it).cpu().numpy()
            if self.task == "rating":
                vals = raw + self.global_mean_
            else:
                vals = 0.5 + 4.5 * (1.0 / (1.0 + np.exp(-raw)))
            out[pos] = np.clip(vals, 0.5, 5.0)
        return out

    @torch.no_grad()
    def recommend(
        self,
        user_id: int,
        seen_items: set[int],
        k: int = 20,
    ) -> list[int]:
        assert self.rm_ is not None and self.model_ is not None
        ui = self.rm_.user_index.get(int(user_id))
        if ui is None:
            return []
        self.model_.eval()
        n_items = self.rm_.n_items
        ut = torch.full((n_items,), ui, dtype=torch.long, device=self.device)
        it = torch.arange(n_items, dtype=torch.long, device=self.device)
        scores = self.model_(ut, it).cpu().numpy()
        for mid in seen_items:
            ii = self.rm_.item_index.get(int(mid))
            if ii is not None:
                scores[ii] = -np.inf
        top_n = min(k, n_items)
        part = np.argpartition(-scores, top_n - 1)[:top_n]
        ranked = part[np.argsort(-scores[part])]
        return [int(self.rm_.item_ids[ii]) for ii in ranked if np.isfinite(scores[ii])]
