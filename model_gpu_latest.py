"""
model.py — ONLY FILE MODIFIED IN THE LOOP
Contains: hyperparameters + model architecture.
"""
import torch
import torch.nn as nn
import math

# --- Hyperparameters ---
BATCH_SIZE = 512
EPOCHS = 35
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
HIDDEN_DIMS = [256, 256, 256, 256, 128]
DROPOUT = 0.3
FEAT_DIM = 64
N_ATTN_LAYERS = 2
N_HEADS = 8
FOCAL_GAMMA = 0.0  # Focal loss gamma (0 = standard CE)


class ResBlock(nn.Module):
    def __init__(self, dim, dropout):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, dim),
            nn.BatchNorm1d(dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
            nn.BatchNorm1d(dim),
        )
        self.act = nn.ReLU()
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        return self.drop(self.act(x + self.net(x)))


class FeatureAttentionBlock(nn.Module):
    """Single attention block with pre-norm and FFN."""
    def __init__(self, embed_dim, n_heads, dropout):
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attn = nn.MultiheadAttention(embed_dim, n_heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim * 2, embed_dim),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        h = self.norm1(x)
        x = x + self.attn(h, h, h)[0]
        x = x + self.ffn(self.norm2(x))
        return x


class AttentionPooling(nn.Module):
    """Learnable weighted pooling over feature tokens."""
    def __init__(self, embed_dim):
        super().__init__()
        self.query = nn.Linear(embed_dim, 1)

    def forward(self, x):
        # x: (B, N, D)
        weights = torch.softmax(self.query(x), dim=1)  # (B, N, 1)
        return (x * weights).sum(dim=1)  # (B, D)


# --- Model ---
class IrrigationNet(nn.Module):
    def __init__(self, cat_dims, num_input_dim, n_classes):
        super().__init__()
        self.feat_dim = FEAT_DIM

        self.cat_embeddings = nn.ModuleList([
            nn.Embedding(n_cat, emb_dim) for n_cat, emb_dim in cat_dims
        ])
        self.cat_proj = nn.ModuleList([
            nn.Sequential(
                nn.Linear(emb_dim, self.feat_dim // 2),
                nn.ReLU(),
                nn.Linear(self.feat_dim // 2, self.feat_dim),
            ) for _, emb_dim in cat_dims
        ])
        # Deeper numerical projections: 1 → 32 → 64
        self.num_proj = nn.ModuleList([
            nn.Sequential(
                nn.Linear(1, self.feat_dim // 2),
                nn.ReLU(),
                nn.Linear(self.feat_dim // 2, self.feat_dim),
            ) for _ in range(num_input_dim)
        ])

        n_features = len(cat_dims) + num_input_dim
        self.attn_layers = nn.ModuleList([
            FeatureAttentionBlock(self.feat_dim, N_HEADS, dropout=0.1)
            for _ in range(N_ATTN_LAYERS)
        ])
        self.final_norm = nn.LayerNorm(self.feat_dim)

        # Attention-based pooling
        self.pool = AttentionPooling(self.feat_dim)
        flat_dim = self.feat_dim

        self.input_proj = nn.Sequential(
            nn.Linear(flat_dim, HIDDEN_DIMS[0]),
            nn.BatchNorm1d(HIDDEN_DIMS[0]),
            nn.ReLU(),
            nn.Dropout(DROPOUT),
        )

        blocks = []
        prev = HIDDEN_DIMS[0]
        for h in HIDDEN_DIMS[1:]:
            if h == prev:
                blocks.append(ResBlock(h, DROPOUT))
            else:
                blocks.append(nn.Sequential(
                    nn.Linear(prev, h), nn.BatchNorm1d(h), nn.ReLU(), nn.Dropout(DROPOUT)
                ))
            prev = h

        self.blocks = nn.ModuleList(blocks)
        self.head = nn.Linear(prev, n_classes)

    def forward(self, x_cat, x_num):
        feat_list = []
        for i, (emb, proj) in enumerate(zip(self.cat_embeddings, self.cat_proj)):
            feat_list.append(proj(emb(x_cat[:, i])))
        for i in range(x_num.shape[1]):
            feat_list.append(self.num_proj[i](x_num[:, i:i+1]))

        features = torch.stack(feat_list, dim=1)  # (B, 19, 64)
        for layer in self.attn_layers:
            features = layer(features)
        features = self.final_norm(features)

        # Weighted attention pooling
        x = self.pool(features)  # (B, 64)
        x = self.input_proj(x)
        for block in self.blocks:
            x = block(x)
        return self.head(x)
