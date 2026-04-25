import os
import sys
import argparse

# Import this in scripts to access self-made packages (ie. src.utils)
current_dir = os.getcwd()
sys.path.append(current_dir)

import matplotlib.pyplot as plt
import numpy as np
import torch

from src.data.collate import collate_all_batches
from src.utils import (
    get_visualization_filepath,
    get_log_dir,
    load_config,
    load_datamodule_from_config,
    load_model_from_ckpt,
)


ATTRIBUTES = [
    ("orientation", "Orientation", True),
    ("temporal_frequency", "Temporal Frequency", True),
    ("speed", "Speed", False),
    ("pupil_size", "Pupil Size", False),
]

LATENT_PAIRS = [
    (0, 1),  # z1 vs z2
    (2, 3),  # z3 vs z4
]

STIMULUS_NAMES = {
    "orientation": lambda val: f"{val:.0f}°",
    "temporal_frequency": lambda val: f"{val:.1f} Hz",
}


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Plot z1 vs z2 and z3 vs z4, each colored by orientation, temporal_frequency, "
            "speed, and pupil_size."
        )
    )
    parser.add_argument(
        "config_filepath",
        help="Path to the model config file (used to load model checkpoint and data).",
    )
    parser.add_argument(
        "--split",
        default="val",
        choices=["train", "val", "test"],
        help="Dataset split to visualize.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=4096,
        help="Batch size used to load all samples for the selected split.",
    )
    parser.add_argument(
        "--point-size",
        type=float,
        default=3.0,
        help="Scatter point size.",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=0.65,
        help="Scatter point alpha.",
    )
    return parser.parse_args()


def _to_numpy_1d(values):
    if isinstance(values, torch.Tensor):
        values = values.detach().cpu().numpy()
    values = np.asarray(values)
    if values.ndim > 1:
        values = values[:, 0]
    return values


def _plot_categorical(ax, x, y, values, attr_name, title, point_size, alpha):
    categories = np.unique(values)
    category_to_idx = {cat: idx for idx, cat in enumerate(categories)}
    encoded = np.array([category_to_idx[v] for v in values], dtype=np.int64)

    scatter = ax.scatter(
        x,
        y,
        c=encoded,
        cmap="tab10",
        s=point_size,
        alpha=alpha,
        linewidths=0,
    )

    cbar = plt.colorbar(scatter, ax=ax, fraction=0.046, pad=0.04)
    tick_positions = np.arange(len(categories))
    cbar.set_ticks(tick_positions)
    
    # Use proper stimulus names if available
    if attr_name in STIMULUS_NAMES:
        labels = []
        for cat in categories:
            if cat == -1:
                labels.append("NS")
            else:
                labels.append(STIMULUS_NAMES[attr_name](cat))
    else:
        labels = [f"{cat:g}" if isinstance(cat, (int, float, np.floating)) else str(cat) for cat in categories]
    
    cbar.set_ticklabels(labels)
    cbar.set_label(title)


def _plot_continuous(ax, x, y, values, attr_name, title, point_size, alpha):
    # For speed, filter out invalid/negative values
    if attr_name == "speed":
        valid_mask = values >= 0
        x_plot = x[valid_mask]
        y_plot = y[valid_mask]
        values_plot = values[valid_mask]
        vmin, vmax = np.percentile(values_plot[values_plot > 0], [1, 99]) if np.any(values_plot > 0) else (0, 1)
    else:
        x_plot = x
        y_plot = y
        values_plot = values
        vmin, vmax = None, None
    
    scatter = ax.scatter(
        x_plot,
        y_plot,
        c=values_plot,
        cmap="viridis",
        s=point_size,
        alpha=alpha,
        linewidths=0,
        vmin=vmin,
        vmax=vmax,
    )
    cbar = plt.colorbar(scatter, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label(title)


def plot_latent_pairs(latents, batch, log_dir, split, point_size, alpha):
    if latents.shape[1] < 4:
        raise ValueError(
            f"Expected at least 4 latent dimensions, found {latents.shape[1]}."
        )

    fig, axes = plt.subplots(
        nrows=2,
        ncols=4,
        figsize=(21, 9),
        constrained_layout=True,
    )

    for col_idx, (attr_name, dis_name, is_categorical) in enumerate(ATTRIBUTES):
        attr_values = _to_numpy_1d(batch[attr_name])

        for row_idx, (d1, d2) in enumerate(LATENT_PAIRS):
            ax = axes[row_idx, col_idx]
            x = latents[:, d1]
            y = latents[:, d2]

            if is_categorical:
                _plot_categorical(
                    ax,
                    x,
                    y,
                    attr_values,
                    attr_name,
                    title=dis_name,
                    point_size=point_size,
                    alpha=alpha,
                )
            else:
                _plot_continuous(
                    ax,
                    x,
                    y,
                    attr_values,
                    attr_name,
                    title=dis_name,
                    point_size=point_size,
                    alpha=alpha,
                )

            ax.set_xlabel(f"z{d1 + 1}")
            ax.set_ylabel(f"z{d2 + 1}")
            ax.set_title(f"{dis_name}: z{d1 + 1} vs z{d2 + 1}")

    fig.suptitle(f"Latent Pair Projections Colored by Attributes", fontsize=16)

    save_path = get_visualization_filepath(
        log_dir,
        f"latent_pairs_z1z2_z3z4_colored_by_attrs_{split}.png",
    )
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {save_path}")


def main():
    args = parse_args()
    cfg = load_config(filepath=str(args.config_filepath))
    log_dir = get_log_dir(cfg, args.config_filepath)

    model = load_model_from_ckpt(cfg, log_dir)
    datamodule = load_datamodule_from_config(cfg)

    dataloader = torch.utils.data.DataLoader(
        dataset=datamodule.dataset(args.split),
        batch_size=args.batch_size,
        shuffle=False,
    )

    batch = collate_all_batches(dataloader)

    with torch.no_grad():
        _, mu, _ = model(batch["spikes"])
        latents = mu.detach().cpu().numpy()

    plot_latent_pairs(
        latents=latents,
        batch=batch,
        log_dir=log_dir,
        split=args.split,
        point_size=args.point_size,
        alpha=args.alpha,
    )


if __name__ == "__main__":
    main()
