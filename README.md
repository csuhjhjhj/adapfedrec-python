# AdapFedRec

Python implementation for:

**AdapFedRec: A Framework for Enhanced Federated Recommendations with Adaptive Client Aggregation and Sampling**

The code implements the three core modules of AdapFedRec:

- **CD-ENS**: cluster-driven enhanced negative sampling.
- **IC-WA**: interaction-clustered weighted aggregation.
- **LDP-MAD**: adaptive local differential privacy with median absolute deviation.

## Requirements

```bash
pip install -r requirements.txt
```

Tested with Python 3.11, PyTorch, pandas, NumPy, scikit-learn, SciPy, and
Matplotlib.

## Data

Raw rating data are not redistributed in this repository. Prepare the datasets
with the following layout:

```text
data/
  ml-100k/ratings.dat
  ml-1m/ratings.dat
  lastfm-2k/ratings.dat
```

Expected columns are:

```text
uid,mid,rating,timestamp
```

For MovieLens-1M, the loader expects the original `::`-separated format. For
MovieLens-100K and LastFM-2K, the loader expects comma-separated files.

The repository includes precomputed item-cluster files in `pre_cal/`:

```text
pre_cal/
  ml-100k-new.csv
  ml-1m-new.csv
  lastfm-2k-new.csv
```

These files are used by CD-ENS and IC-WA. You can regenerate clusters with
`ItemClusterGenerator.py` if you change the raw data format or preprocessing.

## Quick Smoke Test

After preparing data, run:

```bash
python run_experiments.py --experiment smoke --result_dir results_smoke
python summarize_results.py --result_dir results_smoke
```

This checks data loading, CD-ENS, IC-WA, local differential privacy, evaluation,
and CSV/JSON result writing.

## Main AdapFedRec Runs

```bash
python run_experiments.py --experiment main --datasets ml-100k ml-1m lastfm-2k --repeats 5 --num_round 100 --latent_dim 32 --batch_size 512 --num_negative 40 --num_negative_sample 99 --result_dir results_main
python summarize_results.py --result_dir results_main
```

## Ablation Study

The following command verifies the contribution of the two main accuracy modules:

```bash
python run_experiments.py --experiment ablation --datasets ml-100k ml-1m lastfm-2k --repeats 5 --num_round 2 --latent_dim 32 --batch_size 512 --num_negative 40 --num_negative_sample 99 --eval_kmeans_inherit_train 1 --cdens_strategy hybrid --cdens_popularity_bias mixed --result_dir results_ablation
python summarize_results.py --result_dir results_ablation
```

Ablation variants:

- `AdapFedRec`: full model with CD-ENS and IC-WA.
- `Variation1_no_CD_ENS`: disables cluster-driven enhanced negative sampling.
- `Variation2_no_IC_WA`: disables interaction-clustered weighted aggregation.

Important paper-profile options:

- `--latent_dim 32`
- `--batch_size 512`
- `--top_k 20`
- `--lr_eta 20`
- `--mlp_arch simple`
- `--aggregate_scope item`
- `--eval_with_server_state 0`
- `--eval_kmeans_inherit_train 1`
- `--local_dp_eval 1`
- `--dp_noise_scope all`
- `--icwa_transform paper`
- `--icwa_alpha 0.15`
- `--cdens_strategy hybrid`
- `--cdens_random_ratio 0.6`
- `--cdens_popularity_bias mixed`

The manuscript reports HR@10/NDCG@10. The historical experiment code uses
`top_k=20`; this implementation keeps that default for compatibility with the
original experimental protocol.

## LDP-MAD Noise Study

```bash
python run_experiments.py --experiment noise --datasets ml-100k ml-1m lastfm-2k --repeats 5 --num_round 100 --latent_dim 32 --batch_size 512 --num_negative 40 --num_negative_sample 99 --noise_lambdas 0 0.1 0.2 0.3 0.4 0.5 --result_dir results_noise
python summarize_results.py --result_dir results_noise
```

## Outputs

Each run writes:

- Per-run JSON files: `results*/<run_name>.json`
- Raw summaries: `results*/summary.csv`
- Aggregated tables: `results*/table_summary.csv`
- Logs: `log/*.txt`

## Citation

If this repository helps your research, please cite the AdapFedRec paper:

```bibtex
@article{he2025adapfedrec,
  title = {AdapFedRec: A framework for enhanced federated recommendations with adaptive client aggregation and sampling},
  journal = {Knowledge-Based Systems},
  year = {2025},
  pages = {113754},
  author = {Jie He and Xiao Song and Ming Liu and Yong Li}
}
```

## License

This project is released under the MIT License.
