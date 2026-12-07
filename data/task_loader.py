"""
Task loader for MAEM.

Subgraph construction (per session k):
- ``subgraph_per_task[k]`` (training & per-task evaluation, CGLB protocol):
    target nodes = all classes seen up to session k (cumulative);
    external neighbors restricted to the same cumulative class set.
    Used for both session-k training propagation **and** the per-task tests
    that fill row k of the CL accuracy matrix -- cell (k, t) evaluates this
    same cumulative graph on ``test_idx_per_task[t]``.
- ``subgraph_joint[k]`` (joint Micro/Macro test): identical construction,
    kept as a separate field for API clarity.

Data splitting follows CGLB: per-class 60/20/20 by default, using two
``train_test_split`` calls and a persistent split cache shared by all trials.
"""

import os
import pickle

import numpy as np
import torch
from sklearn.model_selection import train_test_split

from torch.utils.data import Subset, DataLoader


class TaskLoader:
    """CGLB class-IL loader with cumulative inter-task-edge subgraphs."""

    def __init__(self, batch_size, graph_dataset, classes_per_task,
                 train_ratio=0.6, val_ratio=0.2, test_ratio=0.2,
                 split_seed=0, drop_last_incomplete_task=True):
        self.batch_size = batch_size
        self.graph_dataset = graph_dataset
        self.data = graph_dataset.data
        self.id_by_class = graph_dataset.id_by_class
        self.original_edge_index = graph_dataset.original_edge_index

        self.classes_per_task = int(classes_per_task)
        if self.classes_per_task < 1:
            raise ValueError("classes_per_task must be at least 1")

        self.train_ratio = float(train_ratio)
        self.val_ratio = float(val_ratio)
        self.test_ratio = float(test_ratio)
        if min(self.train_ratio, self.val_ratio, self.test_ratio) < 0:
            raise ValueError("train/val/test ratios must be non-negative")
        if not np.isclose(
                self.train_ratio + self.val_ratio + self.test_ratio, 1.0):
            raise ValueError("train_ratio + val_ratio + test_ratio must equal 1")
        if self.train_ratio <= 0 or self.val_ratio <= 0 or self.test_ratio <= 0:
            raise ValueError("CGLB splitting requires all three ratios > 0")

        self.split_seed = int(split_seed)
        self.drop_last_incomplete_task = bool(drop_last_incomplete_task)
        eligible_classes = sorted(self.id_by_class)
        self.class_splits = []
        for start in range(0, len(eligible_classes), self.classes_per_task):
            task_classes = eligible_classes[start:start + self.classes_per_task]
            if len(task_classes) < self.classes_per_task:
                if self.drop_last_incomplete_task:
                    break
            self.class_splits.append(task_classes)
        if not self.class_splits:
            raise ValueError(
                "No complete tasks can be formed; reduce classes_per_task")

        self.sessions = len(self.class_splits)

        self.all_classes = sorted(
            set(c for split in self.class_splits for c in split)
        )

        self.class_split_indices = self._load_or_create_class_splits()
        self._split_data()

        print(f"TaskLoader initialized:")
        print(f"  Sessions: {self.sessions}")
        print(f"  Class splits: {self.class_splits}")
        print(f"  Split ratio: train={self.train_ratio:.2f}, "
              f"val={self.val_ratio:.2f}, test={self.test_ratio:.2f}")
        print(f"  Protocol: classIL, inter_task_edges=True")

    def _split_cache_path(self):
        name = self.graph_dataset.dataset
        filename = (
            f"tr{self.train_ratio:g}_va{self.val_ratio:g}_"
            f"te{self.test_ratio:g}_seed{self.split_seed}_"
            f"undirected_noisolated_size_order_split_{name}.pkl")
        return os.path.join(self.graph_dataset.data_path, filename)

    def _load_or_create_class_splits(self):
        """Create one CGLB-style split per class and reuse it across trials."""
        cache_path = self._split_cache_path()
        if os.path.exists(cache_path):
            with open(cache_path, 'rb') as stream:
                cached = pickle.load(stream)
            if all(c in cached for c in self.all_classes):
                print(f"Loading fixed CGLB split: {cache_path}")
                return cached

        rng = np.random.RandomState(self.split_seed)
        val_test_ratio = self.val_ratio + self.test_ratio
        test_share = self.test_ratio / val_test_ratio
        split_by_class = {}
        for class_id in self.all_classes:
            node_ids = self.id_by_class[class_id]
            try:
                train_ids, val_test_ids = train_test_split(
                    node_ids, test_size=val_test_ratio, random_state=rng)
                val_ids, test_ids = train_test_split(
                    val_test_ids, test_size=test_share, random_state=rng)
            except ValueError as exc:
                raise ValueError(
                    f"Class {class_id} with {len(node_ids)} nodes cannot be "
                    "split by the CGLB train/val/test protocol") from exc
            split_by_class[class_id] = [
                list(train_ids), list(val_ids), list(test_ids)]

        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        with open(cache_path, 'wb') as stream:
            pickle.dump(split_by_class, stream)
        print(f"Saved fixed CGLB split: {cache_path}")
        return split_by_class

    def _split_data(self):
        """Split data into train/valid/test for each session."""
        self.train_idx_per_task = []
        self.valid_idx_per_task = []
        self.test_idx_per_task = []
        self.test_idx_joint = []

        self.subgraph_per_task = []
        self.subgraph_joint = []

        cumulative_classes = []

        for session_id, classes in enumerate(self.class_splits):
            train_idx = []
            valid_idx = []
            test_idx = []

            for cla in classes:
                class_train, class_val, class_test = (
                    self.class_split_indices[cla])
                train_idx.extend(class_train)
                valid_idx.extend(class_val)
                test_idx.extend(class_test)

            self.train_idx_per_task.append(train_idx)
            self.valid_idx_per_task.append(valid_idx)
            self.test_idx_per_task.append(test_idx)

            if session_id == 0:
                self.test_idx_joint.append(test_idx.copy())
            else:
                self.test_idx_joint.append(self.test_idx_joint[-1] + test_idx)

            cumulative_classes.extend(classes)

            # Training subgraph: all seen-class nodes (aligned with CGLB inter_edge)
            curr_subgraph = self._create_task_subgraph(
                list(cumulative_classes),
                allowed_external_classes=list(cumulative_classes)
            )
            self.subgraph_per_task.append(curr_subgraph)

            # Joint test subgraph: external neighbors restricted to seen classes
            joint_subgraph = self._create_task_subgraph(
                list(cumulative_classes),
                allowed_external_classes=list(cumulative_classes)
            )
            self.subgraph_joint.append(joint_subgraph)

            print(f"  Session {session_id}: classes={classes}, "
                  f"train={len(train_idx)}, valid={len(valid_idx)}, "
                  f"test={len(test_idx)}, "
                  f"subgraph_nodes={len(curr_subgraph['all_nodes'])}, "
                  f"joint_nodes={len(joint_subgraph['all_nodes'])}")

    def _create_task_subgraph(self, class_ids, allowed_external_classes=None):
        """
        Create task subgraph.

        Args:
            class_ids: target class IDs
            allowed_external_classes: if None, all external neighbors allowed;
                otherwise only nodes from these classes

        Returns dict with target_nodes, external_neighbors, all_nodes,
        edge_index (with self-loops), edge_index_no_selfloop, x, y.
        """
        target_idx = []
        for cls in class_ids:
            if cls in self.id_by_class:
                target_idx.extend(self.id_by_class[cls])
        target_idx_set = set(target_idx)

        num_nodes = len(self.data.y)
        target_mask = torch.zeros(num_nodes, dtype=torch.bool)
        target_mask[list(target_idx_set)] = True

        edge_index = self.original_edge_index
        src, dst = edge_index[0], edge_index[1]

        edges_from_target = target_mask[src]
        edges_to_target = target_mask[dst]
        connected_edges = edges_from_target | edges_to_target

        connected_src = src[connected_edges]
        connected_dst = dst[connected_edges]
        neighbor_ids = torch.cat([connected_src, connected_dst]).unique()
        external_mask = ~target_mask[neighbor_ids]
        external_ids = neighbor_ids[external_mask]

        if allowed_external_classes is not None:
            allowed_mask = torch.zeros(num_nodes, dtype=torch.bool)
            for cls in allowed_external_classes:
                if cls in self.id_by_class:
                    allowed_mask[self.id_by_class[cls]] = True
            external_ids = external_ids[allowed_mask[external_ids]]

        external_neighbors = set(external_ids.tolist())
        all_nodes = target_idx_set | external_neighbors
        all_nodes_list = sorted(all_nodes)

        all_nodes_mask = torch.zeros(num_nodes, dtype=torch.bool)
        all_nodes_mask[all_nodes_list] = True

        edge_in_subgraph = all_nodes_mask[src] & all_nodes_mask[dst]
        edge_has_target = target_mask[src] | target_mask[dst]
        valid_edges = edge_in_subgraph & edge_has_target
        subgraph_edge_index = edge_index[:, valid_edges]

        edge_index_with_sl = self.data.edge_index
        src_sl, dst_sl = edge_index_with_sl[0], edge_index_with_sl[1]
        edge_in_sub_sl = all_nodes_mask[src_sl] & all_nodes_mask[dst_sl]
        edge_has_target_sl = target_mask[src_sl] | target_mask[dst_sl]
        is_selfloop = src_sl == dst_sl
        valid_sl = edge_in_sub_sl & (edge_has_target_sl | is_selfloop)
        subgraph_edge_index_sl = edge_index_with_sl[:, valid_sl]

        return {
            'target_nodes': sorted(target_idx_set),
            'external_neighbors': sorted(external_neighbors),
            'all_nodes': all_nodes_list,
            'edge_index': subgraph_edge_index_sl,
            'edge_index_no_selfloop': subgraph_edge_index,
            'x': self.data.x,
            'y': self.data.y,
        }

    def get_task(self, task_id):
        """
        Get data for a specific task.

        Returns:
            curr_classes, all_classes_so_far,
            subgraph, joint_subgraph,
            train_loader, valid_loader, test_loader_joint
        """
        if task_id >= self.sessions:
            raise ValueError(f"Task {task_id} >= total sessions {self.sessions}")

        curr_classes = self.class_splits[task_id]
        all_classes_so_far = sorted(
            set(c for i in range(task_id + 1) for c in self.class_splits[i])
        )

        train_idx = self.train_idx_per_task[task_id]
        valid_idx = self.valid_idx_per_task[task_id]
        test_idx_joint = self.test_idx_joint[task_id]

        subgraph = self.subgraph_per_task[task_id]
        joint_subgraph = self.subgraph_joint[task_id]

        train_loader = DataLoader(
            Subset(self.graph_dataset, train_idx),
            batch_size=self.batch_size, shuffle=True
        )
        valid_loader = DataLoader(
            Subset(self.graph_dataset, valid_idx),
            batch_size=self.batch_size, shuffle=False
        )
        test_loader_joint = DataLoader(
            Subset(self.graph_dataset, test_idx_joint),
            batch_size=self.batch_size, shuffle=False
        )

        return (curr_classes, all_classes_so_far,
                subgraph, joint_subgraph,
                train_loader, valid_loader,
                test_loader_joint)
