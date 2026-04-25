import argparse
import copy
import itertools
import os
import re
import subprocess
import sys
from pathlib import Path

try:
    import yaml
except ImportError as exc:
    raise SystemExit(
        "PyYAML is required. Install dependencies first (for example: conda env create -f environment.yaml)."
    ) from exc


# Import this in scripts to access self-made packages (ie. src.utils)
current_dir = os.getcwd()
sys.path.append(current_dir)


RANGE_PATTERN = re.compile(
    r"^\s*(-?\d+(?:\.\d+)?)\s*:\s*(-?\d+(?:\.\d+)?)\s*(?::\s*(-?\d+(?:\.\d+)?))?\s*$"
)


def parse_scalar(raw_value):
    return yaml.safe_load(raw_value)


def parse_assignment(raw_assignment):
    if "=" not in raw_assignment:
        raise ValueError(f"Invalid assignment '{raw_assignment}'. Expected key=value.")
    key, value = raw_assignment.split("=", 1)
    key = key.strip()
    value = value.strip()
    if not key:
        raise ValueError(f"Invalid assignment '{raw_assignment}'. Key cannot be empty.")
    return key, value


def numeric_range(start, end, step):
    if step == 0:
        raise ValueError("Range step cannot be 0.")

    values = []
    epsilon = abs(step) * 1e-9

    if step > 0:
        current = start
        while current <= end + epsilon:
            values.append(current)
            current += step
    else:
        current = start
        while current >= end - epsilon:
            values.append(current)
            current += step

    # Convert whole floats to int for cleaner configs (e.g. 1.0 -> 1).
    normalized = []
    for value in values:
        if float(value).is_integer():
            normalized.append(int(round(value)))
        else:
            normalized.append(round(value, 12))
    return normalized


def parse_sweep_values(raw_value):
    if "," in raw_value:
        return [parse_scalar(v.strip()) for v in raw_value.split(",") if v.strip()]

    range_match = RANGE_PATTERN.match(raw_value)
    if range_match:
        start = float(range_match.group(1))
        end = float(range_match.group(2))
        step_raw = range_match.group(3)

        if step_raw is None:
            step = 1.0 if end >= start else -1.0
        else:
            step = float(step_raw)

        return numeric_range(start, end, step)

    return [parse_scalar(raw_value)]


def set_nested_key(config_dict, key_path, value):
    keys = key_path.split(".")
    cursor = config_dict
    for key in keys[:-1]:
        if key not in cursor or not isinstance(cursor[key], dict):
            cursor[key] = {}
        cursor = cursor[key]
    cursor[keys[-1]] = value


def get_nested_key(config_dict, key_path):
    keys = key_path.split(".")
    cursor = config_dict
    for key in keys:
        cursor = cursor[key]
    return cursor


def sanitize_for_filename(value):
    as_text = str(value)
    as_text = as_text.replace(" ", "")
    as_text = as_text.replace(".", "p")
    as_text = as_text.replace("/", "-")
    return re.sub(r"[^A-Za-z0-9_+=-]", "", as_text)


def build_filename(index, sweep_values):
    parts = [f"{key}={sanitize_for_filename(value)}" for key, value in sweep_values.items()]
    suffix = "__".join(parts) if parts else "base"
    return f"{index:03d}__{suffix}.yaml"


def generate_configs(base_config, fixed_overrides, sweep_spec):
    fixed_applied = copy.deepcopy(base_config)
    for key, value in fixed_overrides.items():
        set_nested_key(fixed_applied, key, value)

    if not sweep_spec:
        yield {}, fixed_applied
        return

    sweep_keys = list(sweep_spec.keys())
    sweep_values = [sweep_spec[key] for key in sweep_keys]

    for combination in itertools.product(*sweep_values):
        combo_dict = dict(zip(sweep_keys, combination))
        config_variant = copy.deepcopy(fixed_applied)
        for key, value in combo_dict.items():
            set_nested_key(config_variant, key, value)
        yield combo_dict, config_variant


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Generate hyperparameter sweep configs from a base YAML and optionally run training for each."
        )
    )
    parser.add_argument(
        "--base-config",
        default="configs/allen_vc/pVAE.yaml",
        help="Path to the base YAML config to copy and modify.",
    )
    parser.add_argument(
        "--output-dir",
        default="configs/allen_vc/beta_search",
        help="Directory where generated configs are saved.",
    )
    parser.add_argument(
        "--set",
        dest="fixed",
        action="append",
        default=[],
        help="Fixed override in key=value form. Supports dotted keys (ex: model.hidden=64).",
    )
    parser.add_argument(
        "--sweep",
        dest="sweeps",
        action="append",
        default=[],
        help=(
            "Sweep definition in key=values form. Values can be comma list (1,2,4) or range (1:10 or 0.1:0.5:0.1). "
            "Supports dotted keys. Repeat --sweep for multiple hyperparams."
        ),
    )
    parser.add_argument(
        "--run-train",
        action="store_true",
        help="If set, run training on each generated config using train script.",
    )
    parser.add_argument(
        "--train-script",
        default="scripts/train.py",
        help="Training entrypoint script.",
    )
    parser.add_argument(
        "--continue-on-error",
        action="store_true",
        help="Continue the sweep if one training run fails.",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    base_path = Path(args.base_config)
    if not base_path.exists():
        raise FileNotFoundError(f"Base config not found: {base_path}")

    with base_path.open("r", encoding="utf-8") as f:
        base_cfg = yaml.safe_load(f)

    if not isinstance(base_cfg, dict):
        raise ValueError("Base config must be a YAML mapping/object.")

    fixed_overrides = {}
    for raw_assignment in args.fixed:
        key, raw_value = parse_assignment(raw_assignment)
        fixed_overrides[key] = parse_scalar(raw_value)

    sweep_spec = {}
    for raw_sweep in args.sweeps:
        key, raw_values = parse_assignment(raw_sweep)
        values = parse_sweep_values(raw_values)
        if not values:
            raise ValueError(f"Sweep '{raw_sweep}' produced no values.")
        sweep_spec[key] = values

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    generated_paths = []
    for idx, (combo_dict, cfg_variant) in enumerate(
        generate_configs(base_cfg, fixed_overrides, sweep_spec),
        start=1,
    ):
        filename = build_filename(idx, combo_dict)
        output_path = output_dir / filename

        with output_path.open("w", encoding="utf-8") as f:
            yaml.safe_dump(cfg_variant, f, sort_keys=False)

        generated_paths.append(output_path)

    print(f"Generated {len(generated_paths)} config(s) in {output_dir}.")

    if generated_paths:
        print("Example generated values:")
        preview_path = generated_paths[0]
        with preview_path.open("r", encoding="utf-8") as f:
            preview_cfg = yaml.safe_load(f)
        for key in sweep_spec.keys():
            print(f"  {key} = {get_nested_key(preview_cfg, key)}")

    if not args.run_train:
        return

    failures = []
    for config_path in generated_paths:
        cmd = [sys.executable, args.train_script, str(config_path)]
        print("\nRunning:", " ".join(cmd))
        result = subprocess.run(cmd, check=False)

        if result.returncode != 0:
            failures.append((config_path, result.returncode))
            if not args.continue_on_error:
                raise RuntimeError(
                    f"Training failed for {config_path} with exit code {result.returncode}."
                )

    if failures:
        print("\nCompleted with failures:")
        for failed_path, code in failures:
            print(f"  {failed_path} (exit code {code})")
    else:
        print("\nTraining completed for all generated configs.")


if __name__ == "__main__":
    main()
