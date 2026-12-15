"""Sequence models (M4): a GRU and a small causal transformer that read a game play by play.

Each target play in a game is one step. The input vector at step t is
(a) play t's pre-snap features and (b) what happened on the previous play (call, yards,
first down, success, ...). Those are already leakage-safe columns of the feature table.
The network carries a running summary of the game forward, so it can learn the
"history" features that M3 hand-engineered.

Causality: the GRU is unidirectional. The transformer uses a causal attention mask, so
step t attends only to steps <= t. Padding is appended *after* the last real step, so a
real step never sees padding. Predictions at step t therefore never depend on later plays
(tested in ``tests/test_sequence_models.py``).

The class follows the ``PassModel`` interface. ``X`` must contain whole games (every
target play of each game), since a play's prediction depends on the earlier plays of its
game.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from torch import nn

from playlm.features.build import ALIGNMENT_FEATURES, SITUATION_FEATURES

PREV_OUTCOME = [
    "prev_call_pass",
    "prev_call_run",
    "prev_call_none",
    "prev_yards",
    "prev_first_down",
    "prev_same_drive",
    "prev_success",
    "prev_sack",
    "prev_penalty",
    "prev_is_no_play",
]
# "Raw" inputs: only what a play-by-play reader would see, no aggregates or streaks.
SEQ_RAW_A = SITUATION_FEATURES + PREV_OUTCOME
SEQ_RAW_B = SEQ_RAW_A + ALIGNMENT_FEATURES
# Word-like token of the previous event (call x success), for the A2 comparison.
TOKEN_COL = "hist_game_outcome"
TOKENS = ["^", "P", "p", "R", "r", "K", "S"]
SEQ_TOKEN_A = SITUATION_FEATURES  # + the previous-event token embedding
MAX_LEN = 128


class _Net(nn.Module):
    def __init__(
        self,
        n_in: int,
        arch: str,
        d_model: int,
        layers: int,
        heads: int,
        dropout: float,
        use_token: bool,
        positions: str = "none",
    ) -> None:
        super().__init__()
        self.arch = arch
        self.positions = positions
        tok_dim = 8 if use_token else 0
        self.tok = nn.Embedding(len(TOKENS), tok_dim) if use_token else None
        self.inp = nn.Sequential(nn.Linear(n_in + tok_dim, d_model), nn.GELU())
        if arch == "gru":
            self.core = nn.GRU(
                d_model, d_model, layers, batch_first=True, dropout=dropout if layers > 1 else 0
            )
        elif arch == "mlp":  # no sequence mixing: each play sees only its own inputs
            self.core = nn.Identity()
        elif arch == "transformer":
            # Default "none": the causal mask already tells each play which plays came before.
            # Learned positions overfit on validation (train 0.48 vs val 0.54 log loss); see
            # DECISIONS D16. Small init as in GPT-2 if they are used.
            if positions == "learned":
                self.pos = nn.Embedding(MAX_LEN, d_model)
                nn.init.normal_(self.pos.weight, std=0.02)
            layer = nn.TransformerEncoderLayer(
                d_model, heads, 2 * d_model, dropout, batch_first=True, norm_first=True
            )
            self.core = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        else:
            raise ValueError(arch)
        self.head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, 1),
        )

    def forward(self, x: torch.Tensor, tok: torch.Tensor | None) -> torch.Tensor:
        if self.tok is not None and tok is not None:
            x = torch.cat([x, self.tok(tok)], dim=-1)
        h = self.inp(x)
        if self.arch == "gru":
            h, _ = self.core(h)
        elif self.arch == "mlp":
            h = self.core(h)
        else:
            t = h.shape[1]
            if self.positions == "learned":
                h = h + self.pos(torch.arange(t, device=h.device))
            causal = torch.triu(torch.ones(t, t, dtype=torch.bool, device=h.device), 1)
            h = self.core(h, mask=causal)
        return self.head(h).squeeze(-1)


class SequenceModel:
    def __init__(
        self,
        features: list[str],
        arch: str = "gru",
        d_model: int = 48,
        layers: int = 1,
        heads: int = 4,
        dropout: float = 0.1,
        lr: float = 2e-3,
        weight_decay: float = 1e-2,
        epochs: int = 20,
        batch_games: int = 16,
        use_token: bool = False,
        positions: str = "none",
        seed: int = 0,
    ) -> None:
        self.features = list(features)
        self.hp = dict(
            arch=arch, d_model=d_model, layers=layers, heads=heads, dropout=dropout,
            use_token=use_token, positions=positions,
        )  # fmt: skip
        self.lr, self.weight_decay = lr, weight_decay
        self.epochs, self.batch_games, self.seed = epochs, batch_games, seed
        self.use_token = use_token

    # ---------- data ----------
    def _fit_scaler(self, X: pd.DataFrame) -> None:
        v = X[self.features].to_numpy(float)
        self.mu_ = np.nanmean(v, axis=0)
        sd = np.nanstd(v, axis=0)
        self.sd_ = np.where(sd > 0, sd, 1.0)
        self.mu_ = np.where(np.isnan(self.mu_), 0.0, self.mu_)
        self.nan_cols_ = [
            i for i, f in enumerate(self.features) if X[f].isna().any() or f in ALIGNMENT_FEATURES
        ]

    def _matrix(self, X: pd.DataFrame) -> np.ndarray:
        v = X[self.features].to_numpy(float)
        miss = np.isnan(v[:, self.nan_cols_]).astype(np.float32)
        z = np.nan_to_num((v - self.mu_) / self.sd_, nan=0.0).astype(np.float32)
        return np.concatenate([z, miss], axis=1)

    def _games(
        self, X: pd.DataFrame, y: np.ndarray | None = None, w: np.ndarray | None = None
    ) -> list[dict]:
        order = np.lexsort((X["event_index"].to_numpy(), X["game_id"].to_numpy()))
        Xs = X.iloc[order]
        mat = self._matrix(Xs)
        tok = (
            Xs[TOKEN_COL].str[-1].map({t: i for i, t in enumerate(TOKENS)}).fillna(0).to_numpy()
            if self.use_token
            else None
        )
        games = []
        gid = Xs["game_id"].to_numpy()
        bounds = np.flatnonzero(np.r_[True, gid[1:] != gid[:-1], True])
        for a, b in zip(bounds[:-1], bounds[1:], strict=True):
            if b - a > MAX_LEN:
                raise ValueError(f"game longer than {MAX_LEN} plays")
            g = {"x": mat[a:b], "rows": order[a:b]}
            if tok is not None:
                g["tok"] = tok[a:b].astype(np.int64)
            if y is not None:
                g["y"] = np.asarray(y, np.float32)[order[a:b]]
                g["w"] = (
                    np.ones(b - a, np.float32)
                    if w is None
                    else np.asarray(w, np.float32)[order[a:b]]
                )
            games.append(g)
        return games

    @staticmethod
    def _batch(games: list[dict]) -> dict[str, torch.Tensor]:
        n, t = len(games), max(len(g["x"]) for g in games)
        f = games[0]["x"].shape[1]
        out = {"x": torch.zeros(n, t, f), "mask": torch.zeros(n, t)}
        has_tok, has_y = "tok" in games[0], "y" in games[0]
        if has_tok:
            out["tok"] = torch.zeros(n, t, dtype=torch.long)
        if has_y:
            out["y"], out["w"] = torch.zeros(n, t), torch.zeros(n, t)
        for i, g in enumerate(games):
            k = len(g["x"])
            out["x"][i, :k] = torch.from_numpy(g["x"])
            out["mask"][i, :k] = 1
            if has_tok:
                out["tok"][i, :k] = torch.from_numpy(g["tok"])
            if has_y:
                out["y"][i, :k] = torch.from_numpy(g["y"])
                out["w"][i, :k] = torch.from_numpy(g["w"])
        return out

    # ---------- training ----------
    def fit(
        self,
        X: pd.DataFrame,
        y: np.ndarray,
        sample_weight: np.ndarray | None = None,
        eval_X: pd.DataFrame | None = None,
        eval_y: np.ndarray | None = None,
    ) -> SequenceModel:
        """Train for ``epochs`` epochs. If an eval set is given, ``history_`` records its
        log loss after each epoch (used to choose ``epochs`` on validation)."""
        torch.manual_seed(self.seed)
        torch.use_deterministic_algorithms(True)
        rng = np.random.default_rng(self.seed)
        self._fit_scaler(X)
        games = self._games(X, y, sample_weight)
        n_in = games[0]["x"].shape[1]
        self.net_ = _Net(n_in, **self.hp)
        opt = torch.optim.AdamW(self.net_.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        steps = self.epochs * int(np.ceil(len(games) / self.batch_games))
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, self.lr, total_steps=max(steps, 1))
        loss_fn = nn.BCEWithLogitsLoss(reduction="none")
        self.history_: list[float] = []
        for _ in range(self.epochs):
            self.net_.train()
            perm = rng.permutation(len(games))
            for i in range(0, len(games), self.batch_games):
                b = self._batch([games[j] for j in perm[i : i + self.batch_games]])
                logit = self.net_(b["x"], b.get("tok"))
                wm = b["w"] * b["mask"]
                loss = (loss_fn(logit, b["y"]) * wm).sum() / wm.sum()
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.net_.parameters(), 1.0)
                opt.step()
                sched.step()
            if eval_X is not None and eval_y is not None:
                p = np.clip(self.predict_proba(eval_X), 1e-6, 1 - 1e-6)
                yy = np.asarray(eval_y, float)
                self.history_.append(float(-np.mean(yy * np.log(p) + (1 - yy) * np.log(1 - p))))
        return self

    @torch.no_grad()
    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        self.net_.eval()
        games = self._games(X)
        out = np.empty(len(X))
        for i in range(0, len(games), 64):
            chunk = games[i : i + 64]
            b = self._batch(chunk)
            p = torch.sigmoid(self.net_(b["x"], b.get("tok"))).numpy()
            for k, g in enumerate(chunk):
                out[g["rows"]] = p[k, : len(g["rows"])]
        return out
