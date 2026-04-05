"""
model.py — ONLY FILE MODIFIED IN THE LOOP
Contains: hyperparameters + model architecture.
"""
import torch
import torch.nn as nn

# --- Hyperparameters ---
BATCH_SIZE = 1024
EPOCHS = 30
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
HIDDEN_DIMS = [256, 128, 64]
DROPOUT = 0.3


# --- Model ---
class IrrigationNet(nn.Module):
    def __init__(self, cat_dims, num_input_dim, n_classes):
        super().__init__()
        self.embeddings = nn.ModuleList([
            nn.Embedding(n_cat, emb_dim) for n_cat, emb_dim in cat_dims
        ])
        total_emb_dim = sum(emb_dim for _, emb_dim in cat_dims)
        input_dim = total_emb_dim + num_input_dim

        layers = []
        prev = input_dim
        for h in HIDDEN_DIMS:
            layers += [nn.Linear(prev, h), nn.BatchNorm1d(h), nn.ReLU(), nn.Dropout(DROPOUT)]
            prev = h
        layers.append(nn.Linear(prev, n_classes))
        self.mlp = nn.Sequential(*layers)

    def forward(self, x_cat, x_num):
        embs = [emb(x_cat[:, i]) for i, emb in enumerate(self.embeddings)]
        x = torch.cat(embs + [x_num], dim=1)
        return self.mlp(x)
