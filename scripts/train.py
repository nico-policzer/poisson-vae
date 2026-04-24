import sys
import os

# Import this in scripts to access self-made packages (ie. src.utils)
current_dir = os.getcwd()
sys.path.append(current_dir)

from pytorch_lightning.loggers import TensorBoardLogger
from pytorch_lightning import Trainer
from pytorch_lightning.callbacks import ModelCheckpoint

from src.utils import (
    load_config,
    load_module_from_config,
    get_log_dir,
    load_datamodule_from_config,
)


def train():
    config_filepath = str(sys.argv[1])
    cfg = load_config(filepath=config_filepath)

    log_dir_base = get_log_dir(cfg, config_filepath)

    num_folds = cfg.cv_folds if "cv_folds" in cfg else 1
    for fold_idx in range(num_folds):
      print(f"=== Fold {fold_idx + 1}/{num_folds} ===")
      
      fold_log_dir = f"{log_dir_base}/fold_{fold_idx}"
      
      if num_folds == 1:
        fold_log_dir = log_dir_base

      data_module = load_datamodule_from_config(cfg, fold_idx=fold_idx)
      model = load_module_from_config(cfg)
      
      tb_logger = TensorBoardLogger(
        save_dir=fold_log_dir,
        name="lightning_logs",
      )

      # define callback for selecting checkpoints during training
      checkpoint_callback = ModelCheckpoint(
          dirpath=fold_log_dir + "/checkpoints",
          filename="{epoch}_{val_loss}",
          verbose=True,
          monitor="val_loss",
          mode="min",
      )

      # define trainer
      trainer = Trainer(
          max_epochs=cfg.epochs,
          deterministic=True,
          default_root_dir=fold_log_dir,
          val_check_interval=1.0,
          callbacks=[checkpoint_callback],
      )

      trainer.fit(model, datamodule=data_module)


if __name__ == "__main__":
    train()
