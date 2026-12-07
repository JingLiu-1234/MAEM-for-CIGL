"""PyG dataset loader for MAEM (all graphs are made undirected)."""

import torch
from sklearn.decomposition import TruncatedSVD

from torch_geometric.data import Data
from torch_geometric.utils import add_self_loops, to_undirected
from torch.utils.data import Dataset

try:
    from ogb.nodeproppred import PygNodePropPredDataset
    OGB_AVAILABLE = True
except ImportError:
    OGB_AVAILABLE = False


SUPPORTED_DATASETS = {
    'ogbn-arxiv', 'cora-full', 'coauthor-cs', 'wikics',
}

FIXED_SVD_DIMS = {
    'cora-full': 512,
    'coauthor-cs': 256,
}


class GraphDataset(Dataset):
    """Undirected graph dataset sorting classes by node count."""

    def __init__(self, dataset, data_path):
        self.dataset = dataset
        self.data_path = data_path
        if dataset not in SUPPORTED_DATASETS:
            raise ValueError(
                f"Unknown dataset '{dataset}'. Supported: {SUPPORTED_DATASETS}"
            )
        self.data, self.id_by_class = self._load_data()

    def __getitem__(self, idx):
        return {
            'node_id': idx,
            'labels': self.data.y[idx].to(torch.long),
        }

    def __len__(self):
        return self.data.x.shape[0]

    def _load_data(self):
        if self.dataset == 'cora-full':
            return self._load_cora_full()
        elif self.dataset == 'coauthor-cs':
            return self._load_coauthor()
        elif self.dataset == 'wikics':
            return self._load_wikics()
        elif self.dataset == 'ogbn-arxiv':
            return self._load_ogbn()

    def _load_cora_full(self):
        from torch_geometric.datasets import CitationFull
        print("Loading CoraFull from PyG CitationFull...")
        pyg_dataset = CitationFull(root=self.data_path, name='Cora')
        return self._process(pyg_dataset[0])

    def _load_coauthor(self):
        from torch_geometric.datasets import Coauthor
        print("Loading Coauthor CS from PyG...")
        pyg_dataset = Coauthor(root=self.data_path, name='CS')
        return self._process(pyg_dataset[0])

    def _load_wikics(self):
        from torch_geometric.datasets import WikiCS
        print("Loading WikiCS from PyG...")
        pyg_dataset = WikiCS(root=self.data_path)
        return self._process(pyg_dataset[0])

    def _load_ogbn(self):
        if not OGB_AVAILABLE:
            raise ImportError("ogb not installed. Install with: pip install ogb")
        print(f"Loading OGB dataset: {self.dataset} ...")
        ogb_dataset = PygNodePropPredDataset(
            name=self.dataset, root=self.data_path
        )
        return self._process(ogb_dataset[0])

    def _process(self, data):
        """Make undirected, remove isolated nodes, add self-loops, and reorder."""
        data.y = data.y.to(torch.long)
        if data.y.dim() > 1:
            data.y = data.y.squeeze(-1)

        edge_index = to_undirected(data.edge_index)
        edge_index, x, y = self._remove_isolated_nodes(
            edge_index, data.x, data.y)
        self.original_edge_index = edge_index.clone()

        svd_dim = FIXED_SVD_DIMS.get(self.dataset)
        if svd_dim is not None and x.size(1) > svd_dim:
            print(f"Applying fixed Truncated SVD: {x.size(1)} -> {svd_dim} dims...")
            svd = TruncatedSVD(n_components=svd_dim, random_state=0)
            x = torch.tensor(svd.fit_transform(x.numpy()), dtype=x.dtype)
            explained = svd.explained_variance_ratio_.sum() * 100
            print(f"  Explained variance: {explained:.1f}%")

        edge_index_sl, _ = add_self_loops(edge_index)
        new_data = Data(x=x, edge_index=edge_index_sl, y=y)

        id_by_class = self._build_and_reorder_classes(new_data)
        self._print_info(new_data, id_by_class)
        return new_data, id_by_class

    @staticmethod
    def _remove_isolated_nodes(edge_index, x, y):
        """Remove nodes with no incident edge and relabel the remaining graph."""
        num_nodes = x.size(0)
        has_edge = torch.zeros(num_nodes, dtype=torch.bool)
        has_edge[edge_index[0].unique()] = True
        has_edge[edge_index[1].unique()] = True

        num_removed = (~has_edge).sum().item()
        if num_removed > 0:
            print(f"Removing {num_removed} isolated nodes...")
            old_to_new = torch.full((num_nodes,), -1, dtype=torch.long)
            old_indices = torch.where(has_edge)[0]
            old_to_new[old_indices] = torch.arange(old_indices.size(0))

            x = x[has_edge]
            y = y[has_edge]

            new_src = old_to_new[edge_index[0]]
            new_dst = old_to_new[edge_index[1]]
            valid = (new_src >= 0) & (new_dst >= 0)
            edge_index = torch.stack([new_src[valid], new_dst[valid]])

        return edge_index, x, y

    @staticmethod
    def _build_and_reorder_classes(data):
        """Remap classes so larger classes receive smaller class IDs."""
        old_id_by_class = {}
        for idx, label in enumerate(data.y.tolist()):
            old_id_by_class.setdefault(int(label), []).append(idx)

        ordered_classes = sorted(
            old_id_by_class,
            key=lambda class_id: (-len(old_id_by_class[class_id]), class_id))
        class_mapping = {
            old_class: new_class
            for new_class, old_class in enumerate(ordered_classes)
        }

        reordered_labels = data.y.clone()
        id_by_class = {}
        for old_class, node_ids in old_id_by_class.items():
            new_class = class_mapping[old_class]
            reordered_labels[node_ids] = new_class
            id_by_class[new_class] = node_ids
        data.y = reordered_labels
        return dict(sorted(id_by_class.items()))

    def _print_info(self, data, id_by_class):
        print(f"\n{'='*50}")
        print(f"Dataset: {self.dataset} (undirected)")
        print(f"  Nodes: {data.x.shape[0]}")
        print(f"  Edges (with self-loops): {data.edge_index.shape[1]}")
        print(f"  Edges (no self-loops): {self.original_edge_index.shape[1]}")
        print(f"  Eligible classes: {len(id_by_class)}")
        print(f"  Feature dim: {data.x.shape[1]}")
        print(f"  Samples per class:")
        for cls in sorted(id_by_class.keys()):
            print(f"    Class {cls}: {len(id_by_class[cls])}")
        print(f"{'='*50}\n")
