"""Smoke test: LinkNeighborLoader on the HI-Small train view, batches moved to the GPU."""
import sys
import time

sys.path.insert(0, "src")
import pandas  # noqa: F401  (import-order quirk)
import torch
from torch_geometric.loader import LinkNeighborLoader

from graph import load, split_view

g = load("HI-Small")
view, mask = split_view(g, "train")
label_idx = mask.nonzero().view(-1)
loader = LinkNeighborLoader(
    view,
    num_neighbors=[100, 100],
    edge_label_index=view.edge_index[:, label_idx],
    edge_label=view.y[label_idx],
    batch_size=8192,
    shuffle=True,
)
dev = torch.device("cuda")
torch.cuda.reset_peak_memory_stats()
t0 = time.time()
for i, batch in enumerate(loader):
    batch = batch.to(dev)
    if i == 0:
        print(batch)
    if i == 19:
        break
dt = (time.time() - t0) / 20
print(f"{dt:.2f}s per batch -> ~{dt * len(loader) / 60:.1f} min per epoch ({len(loader)} batches)")
print(f"peak GPU memory {torch.cuda.max_memory_allocated() / 1e9:.2f} GB")
