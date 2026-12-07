"""MAEM main entry point."""

import os
import argparse
import yaml
import numpy as np

import torch

from data import GraphDataset, TaskLoader
from data.dataset import SUPPORTED_DATASETS
from models import MAEMCL
from utils import seed_everything


def main():
    parser = argparse.ArgumentParser(description='MAEM')
    parser.add_argument('--dataset', type=str, default='ogbn-arxiv',
                        choices=sorted(SUPPORTED_DATASETS))
    parser.add_argument('--data_path', type=str, default='./data_files/')
    parser.add_argument('--ntrials', type=int, default=5)
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--method', type=str, default='maem',
                        choices=['maem'],
                        help='CL method to run (default: maem)')
    parser.add_argument('--backbone', type=str, default=None,
                        choices=['identity', 'gcn', 'sage', 'rw', 'ppr'],
                        help='Parameter-free propagation backbone for '
                             '--method maem (overrides config)')
    parser.add_argument('--ppr_alpha', type=float, default=None,
                        help='Restart probability for --backbone ppr '
                             '(overrides config; default 0.1)')
    parser.add_argument('--classes_per_task', type=int, default=None,
                        help='Classes per incremental task '
                             '(overrides config_maem.yaml)')
    parser.add_argument('--max_experts', type=int, default=None,
                        help='Maximum active experts before fusion '
                             '(overrides config_maem.yaml)')
    parser.add_argument('--merge_init', type=str, default=None,
                        choices=['rebasin', 'random'],
                        help='Merged-expert initialization (default: config)')
    parser.add_argument('--no_pseudo_distillation', action='store_true',
                        help='Disable pseudo-data distillation and neighbor '
                             'predictor training')
    args = parser.parse_args()

    # Load config
    config_path = os.path.join(
        os.path.dirname(__file__), 'configs', 'config_maem.yaml')
    with open(config_path, 'r', encoding='utf-8') as f:
        full_config = yaml.safe_load(f)
    config = full_config['default']

    if args.backbone is not None:
        config['backbone'] = args.backbone
    if args.ppr_alpha is not None:
        config['ppr_alpha'] = args.ppr_alpha
    if args.classes_per_task is not None:
        config['classes_per_task'] = args.classes_per_task
    if args.max_experts is not None:
        config['max_experts'] = args.max_experts
    if args.merge_init is not None:
        config['merge_init'] = args.merge_init
    if args.no_pseudo_distillation:
        config['use_pseudo_distillation'] = False

    # Device
    device = torch.device(
        f'cuda:{args.gpu}' if torch.cuda.is_available() else 'cpu'
    )
    print(f"Device: {device}")
    print(f"Method: {args.method}")
    print(f"Backbone: {config.get('backbone', 'gcn')}")
    print(f"Dataset: {args.dataset}")
    print(f"Classes per task: {config['classes_per_task']}")
    print(f"Merge initialization: {config['merge_init']}")
    print("Pseudo-data distillation: "
          f"{config['use_pseudo_distillation']}")
    print(f"Split ratio: train={config['train_ratio']:.2f}, "
          f"val={config['val_ratio']:.2f}, "
          f"test={config['test_ratio']:.2f}")
    # Seeds
    seeds = config.get('seed', [0, 1, 2, 3, 4])
    ntrials = min(args.ntrials, len(seeds))

    # CGLB reuses one fixed node split and one task sequence for all trials.
    seed_everything(config.get('split_seed', 0))
    graph_dataset = GraphDataset(args.dataset, args.data_path)
    task_loader = TaskLoader(
        batch_size=config.get('batch_size', 256),
        graph_dataset=graph_dataset,
        classes_per_task=config['classes_per_task'],
        train_ratio=config['train_ratio'],
        val_ratio=config['val_ratio'],
        test_ratio=config['test_ratio'],
        split_seed=config.get('split_seed', 0),
        drop_last_incomplete_task=config.get(
            'drop_last_incomplete_task', True),
    )
    print(f"Class splits: {task_loader.class_splits}")

    # Run trials
    all_acc = []
    all_ap = []
    all_af = []

    for trial in range(ntrials):
        seed = seeds[trial]
        print(f"\n{'#'*60}")
        print(f"Trial {trial + 1}/{ntrials}, Seed: {seed}")
        print(f"{'#'*60}")

        seed_everything(seed)

        model = MAEMCL(
            task_loader=task_loader,
            config=config,
            device=device,
        )

        results = model.fit(trial)

        last_acc = results['joint_acc'][-1]
        all_acc.append(last_acc)
        all_ap.append(results.get('final_ap', 0.0))
        all_af.append(results.get('af', 0.0))

        print(f"\nTrial {trial + 1} Summary:")
        print(f"  Last Joint Accuracy: {last_acc:.4f}")
        print(f"  AP: {results.get('final_ap', 0.0):.4f}    "
              f"AF: {results.get('af', 0.0):+.4f}")

    # Final summary across trials
    print(f"\n{'='*60}")
    print(f"FINAL SUMMARY [{args.method.upper()}] ({ntrials} trials)")
    print(f"{'='*60}")
    print(f"Joint Accuracy: {np.mean(all_acc):.4f} "
          f"\u00b1 {np.std(all_acc):.4f}")
    print(f"AP (CGLB):      {np.mean(all_ap):.4f} "
          f"\u00b1 {np.std(all_ap):.4f}")
    print(f"AF (CGLB):      {np.mean(all_af):+.4f} "
          f"\u00b1 {np.std(all_af):.4f}")


if __name__ == '__main__':
    main()
