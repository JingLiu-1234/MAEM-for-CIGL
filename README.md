# MAEM

## Requirements

The experiments were run on a single NVIDIA GeForce RTX 4060 Laptop
GPU. Create a Python environment and install the dependencies with:

```bash
conda create -n maem python=3.10 -y
conda activate maem
pip install -r requirements.txt
```

The code automatically uses CUDA when it is available and otherwise
falls back to CPU. Select a CUDA device with `--gpu`.

## Supported Datasets

Only the four datasets reported in the paper are supported:

- `ogbn-arxiv`
- `cora-full`
- `coauthor-cs`
- `wikics`

Datasets are downloaded automatically to `./data_files/`. Use
`--data_path` to select another cache directory. Cora-Full is always
reduced to 512 feature dimensions and Coauthor-CS is always reduced to
256 dimensions with Truncated SVD. OGBN-Arxiv and WikiCS retain their
original feature dimensions.

## Running the Main Experiments

Run the four datasets with:

```bash
python main.py --dataset ogbn-arxiv --classes_per_task 4 --gpu 0
python main.py --dataset cora-full --classes_per_task 4 --gpu 0
python main.py --dataset coauthor-cs --classes_per_task 2 --gpu 0
python main.py --dataset wikics --classes_per_task 2 --gpu 0
```

The default configuration runs five trials with random seeds
`0, 1, 2, 3, 4`. All training and fusion hyperparameters are stored in
`configs/config_maem.yaml`.

## Fusion Ablations

Use random initialization for each merged expert while retaining
pseudo-data distillation:

```bash
python main.py --dataset cora-full --classes_per_task 4 \
  --max_experts 11 --merge_init random --gpu 0
```

Disable pseudo-data distillation and neighbor-predictor training while
retaining Re-Basin initialization:

```bash
python main.py --dataset cora-full --classes_per_task 4 \
  --max_experts 11 --no_pseudo_distillation --gpu 0
```

Random initialization cannot be combined with disabled distillation,
because that would leave the merged expert untrained.

## Expert-Capacity Analysis

The capacity analysis script varies the maximum number of active
experts and writes its outputs under `results/expert_ablation/`:

```bash
python run_expert_ablation.py --dataset ogbn-arxiv \
  --min_experts 6 --max_experts 10 --ntrials 5 --gpu 0

python run_expert_ablation.py --dataset cora-full \
  --min_experts 9 --max_experts 17 --step 2 --ntrials 5 --gpu 0
```

All command-line options can be listed with:

```bash
python main.py --help
python run_expert_ablation.py --help
```
