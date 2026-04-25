import os
import sys
from pathlib import Path
import argparse

# Import this in scripts to access self-made packages (ie. src.utils)
current_dir = os.getcwd()
sys.path.append(current_dir)

import matplotlib.pyplot as plt
import pandas as pd
import torch

from src.data.collate import collate_all_batches
from src.utils import (
    get_result_filepath,
    get_visualization_filepath,
    get_log_dir,
    load_config,
    load_datamodule_from_config,
    load_model_from_ckpt,
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Plot validation Poisson log-likelihood for all models in a sweep directory."
    )
    parser.add_argument(
        "--sweep-dir",
        default="configs/allen_vc/beta_search",
        help="Directory containing sweep YAML config files.",
    )
    parser.add_argument(
        "--split",
        default="val",
        choices=["train", "val", "test"],
        help="Dataset split used for likelihood evaluation.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=4096,
        help="Batch size for evaluating the selected split.",
    )
    parser.add_argument(
        "--x-param",
        default="beta",
        help=(
            "Config parameter to use on x-axis (e.g. beta, latent_dim, model.hidden). "
            "Supports dotted keys for nested fields."
        ),
    )
    return parser.parse_args()


def poisson_nll(rate_preds, spikes):
    return torch.nn.functional.poisson_nll_loss(
        rate_preds,
        spikes,
        log_input=False,
        full=False,
        reduction="mean",
    )


def poisson_log_likelihood(rate_preds, spikes):
    return -poisson_nll(rate_preds, spikes)


def kl_per_dim(mu, logvar):
    return 0.5 * (mu.pow(2) + logvar.exp() - logvar - 1.0)


def _numeric_value(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _sort_results(results):
    if all(item["param_numeric"] is not None for item in results):
        return sorted(results, key=lambda x: x["param_numeric"])
    return sorted(results, key=lambda x: x["config_name"])


def _get_cfg_value(cfg, key_path):
    cursor = cfg
    for key in key_path.split("."):
        if key not in cursor:
            return None
        cursor = cursor[key]
    return cursor


def evaluate_sweep(sweep_dir, split, batch_size, x_param):
    config_paths = sorted(Path(sweep_dir).glob("*.yaml"))
    if not config_paths:
        raise FileNotFoundError(f"No YAML configs found in sweep dir: {sweep_dir}")

    results = []
    for config_path in config_paths:
        cfg = load_config(filepath=str(config_path))
        log_dir = get_log_dir(cfg, str(config_path))

        try:
            model = load_model_from_ckpt(cfg, log_dir)
        except Exception as exc:
            print(f"Skipping {config_path.name}: could not load checkpoint ({exc})")
            continue

        datamodule = load_datamodule_from_config(cfg)
        dataloader = torch.utils.data.DataLoader(
            dataset=datamodule.dataset(split),
            batch_size=batch_size,
            shuffle=False,
        )
        batch = collate_all_batches(dataloader)

        with torch.no_grad():
            rate_preds, mu, logvar = model.forward_deter(batch["spikes"])
            log_likelihood = poisson_log_likelihood(rate_preds, batch["spikes"]).item()
            kl = kl_per_dim(mu, logvar).mean().item()

        param_value = _get_cfg_value(cfg, x_param)
        results.append(
            {
                "config_name": config_path.name,
                "config_path": str(config_path),
                "x_param": x_param,
                "param_value": param_value,
                "param_numeric": _numeric_value(param_value),
                "poisson_log_likelihood": log_likelihood,
                "mean_kl": kl,
            }
        )

    if not results:
        raise RuntimeError("No sweep models could be evaluated. Check checkpoints and sweep configs.")

    return _sort_results(results)


def _x_label(row):
    if row["param_value"] is None:
        return row["config_name"]
    return f"{row['x_param']}={row['param_value']}"


def plot_results(results, out_log_dir, split, x_param):
    x_labels = [_x_label(row) for row in results]
    y_values = [row["poisson_log_likelihood"] for row in results]
    kl_values = [row["mean_kl"] for row in results]

    fig, ax = plt.subplots(figsize=(max(8, 1.2 * len(results)), 5))
    ax.plot(range(len(results)), y_values, marker="o", linewidth=1.8)
    ax.set_xticks(range(len(results)))
    ax.set_xticklabels(x_labels, rotation=45, ha="right")
    ax.set_ylabel("Poisson log-likelihood (mean over samples x neurons)")
    ax.set_xlabel(x_param)
    ax.set_title(f"{split.capitalize()} Poisson Log-Likelihood Across Sweep ({x_param})")
    ax.grid(alpha=0.3)
    fig.tight_layout()

    safe_param = x_param.replace(".", "_")
    plot_path = get_visualization_filepath(
        out_log_dir,
        f"poisson_log_likelihood_{split}_sweep_{safe_param}.png",
    )
    fig.savefig(plot_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved plot: {plot_path}")

    fig, ax = plt.subplots(figsize=(max(8, 1.2 * len(results)), 5))
    ax.plot(range(len(results)), kl_values, marker="o", linewidth=1.8, color="#2a9d8f")
    ax.set_xticks(range(len(results)))
    ax.set_xticklabels(x_labels, rotation=45, ha="right")
    ax.set_ylabel("Average KL over latent dimensions")
    ax.set_xlabel(x_param)
    ax.set_title(f"{split.capitalize()} Average KL Across Sweep ({x_param})")
    ax.grid(alpha=0.3)
    fig.tight_layout()

    kl_plot_path = get_visualization_filepath(
        out_log_dir,
        f"mean_kl_{split}_sweep_{safe_param}.png",
    )
    fig.savefig(kl_plot_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved plot: {kl_plot_path}")


def save_table(results, out_log_dir, split, x_param):
    table = pd.DataFrame(results)
    safe_param = x_param.replace(".", "_")
    csv_path = get_result_filepath(
        out_log_dir,
        f"poisson_log_likelihood_{split}_sweep_{safe_param}.csv",
    )
    table.to_csv(csv_path, index=False)
    print(f"Saved table: {csv_path}")


def get_sweep_output_dir(sweep_dir):
    first_cfg_path = sorted(Path(sweep_dir).glob("*.yaml"))[0]
    first_cfg = load_config(filepath=str(first_cfg_path))
    sweep_name = Path(sweep_dir).name
    return f"logs/{first_cfg.dataset}_{sweep_name}"


def main():
    args = parse_args()
    results = evaluate_sweep(args.sweep_dir, args.split, args.batch_size, args.x_param)
    out_log_dir = get_sweep_output_dir(args.sweep_dir)

    save_table(results, out_log_dir, args.split, args.x_param)
    plot_results(results, out_log_dir, args.split, args.x_param)

    print(f"\nTop models by highest Poisson log-likelihood ({args.x_param}):")
    for row in sorted(results, key=lambda x: x["poisson_log_likelihood"], reverse=True)[:5]:
        print(
            f"  {row['config_name']} ({args.x_param}={row['param_value']}): "
            f"LL={row['poisson_log_likelihood']:.6f}, mean KL={row['mean_kl']:.6f}"
        )

    print(f"\nTop models by lowest mean KL ({args.x_param}):")
    for row in sorted(results, key=lambda x: x["mean_kl"])[:5]:
        print(
            f"  {row['config_name']} ({args.x_param}={row['param_value']}): "
            f"mean KL={row['mean_kl']:.6f}, LL={row['poisson_log_likelihood']:.6f}"
        )


if __name__ == "__main__":
    main()
