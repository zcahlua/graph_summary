"""Six summary designs. Only the decoder sees the query."""
import torch
from torch import nn
from .graphs import EDGES, roles, size

MODELS = ("shared", "role", "independent", "matched_shared", "powers", "full")


class Block(nn.Module):
    """Shared pointwise features followed by averaging within one block."""

    def __init__(self, h, width, role_dim=0):
        super().__init__()
        self.pointwise = nn.Sequential(nn.Linear(1, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU())
        self.readout = nn.Sequential(nn.Linear(h+role_dim, h), nn.SiLU(), nn.Linear(h, width))

    def forward(self, p, role=None):
        features = self.pointwise(torch.log1p(p * p.shape[-1]).unsqueeze(-1)).mean(-2)
        if role is not None:
            features = torch.cat([features, role.expand(len(p), -1, -1)], dim=-1)
        return self.readout(features)


def count_parameters(module):
    return sum(p.numel() for p in module.parameters() if p.requires_grad)


def matched_hidden(h, width, blocks):
    def count(k):
        return 2*k + 2*(k*k+k) + (k+1)*width
    target = blocks * count(h)
    return min(range(h, blocks*h+1), key=lambda k: abs(count(k)-target))


def query_features(w, graph, d):
    """Construct decoder features from the public counts and incidence totals."""
    w = w.float()
    deg = w.new_zeros((len(w), size(graph)))
    for k, (u, v) in enumerate(EDGES[graph]):
        deg[:, u] += w[:, k]
        deg[:, v] += w[:, k]
    joined = torch.cat([w, deg, w.sum(-1, keepdim=True)], dim=-1)
    return torch.cat([joined/(2*d+2), torch.log1p(joined)], dim=-1)


class SummaryModel(nn.Module):
    def __init__(self, graph, d, mode, width, hidden):
        super().__init__()
        if mode not in MODELS:
            raise ValueError(mode)
        self.mode = mode
        self.blocks = size(graph)
        self.width = 2*d+1 if mode == "full" else width
        self.encoder_hidden = hidden
        if mode == "independent":
            self.encoders = nn.ModuleList([Block(hidden, width) for _ in range(self.blocks)])
        elif mode == "role":
            ids = torch.tensor(roles(graph), dtype=torch.long)
            embedding = nn.functional.one_hot(ids).float()
            self.register_buffer("role", embedding.unsqueeze(0))
            self.encoder = Block(hidden, width, embedding.shape[1])
        elif mode in ("shared", "matched_shared"):
            if mode == "matched_shared":
                self.encoder_hidden = matched_hidden(hidden, width, self.blocks)
            self.encoder = Block(self.encoder_hidden, width)
        elif mode == "powers":
            self.register_buffer("orders", torch.arange(2, width+1, dtype=torch.float32))
        features = self.blocks*self.width + 2*(len(EDGES[graph])+self.blocks+1)
        self.decoder = nn.Sequential(
            nn.Linear(features, 2*hidden), nn.SiLU(),
            nn.Linear(2*hidden, 2*hidden), nn.SiLU(),
            nn.Linear(2*hidden, hidden), nn.SiLU(), nn.Linear(hidden, 1))

    def encode(self, p):
        if self.mode == "independent":
            return torch.stack([enc(p[:, i]) for i, enc in enumerate(self.encoders)], dim=1)
        if self.mode == "full":
            return torch.log1p(p.sort(dim=-1).values*p.shape[-1])
        if self.mode == "powers":
            largest = p.amax(-1, keepdim=True)
            if self.width == 1:
                return largest
            logp = p.log().unsqueeze(-1)
            stats = torch.logsumexp(logp*self.orders, dim=-2)/self.orders
            return torch.cat([largest, stats], dim=-1)
        return self.encoder(p, self.role if self.mode == "role" else None)

    def decode(self, z, q):
        return self.decoder(torch.cat([z.flatten(1), q], dim=-1)).squeeze(-1)

    def forward(self, p, q):
        return self.decode(self.encode(p), q)
