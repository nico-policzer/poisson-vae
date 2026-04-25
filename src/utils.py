import glob
import os
from pathlib import Path
import pprint
import shutil

import numpy as np
from src.modules.PoissonVAEModule import PoissonVAEModule
import yaml
import torch
from munch import munchify
from src.modules.DataModule import (
    AllenDataModule,
)
from sklearn.model_selection import GridSearchCV
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score

def load_config(filepath):
    with open(filepath, "r") as stream:
        try:
            trainer_params = yaml.safe_load(stream)
            cfg = trainer_params
        except yaml.YAMLError as exc:
            print(exc)

    pprint.pprint(cfg)
    cfg = munchify(cfg)
    return cfg


def mkdir(folder, overwrite=False):
    if overwrite:
        if os.path.exists(folder):
            shutil.rmtree(folder)
        os.makedirs(folder)
    else:
        os.makedirs(folder, exist_ok=True)


def get_config_subpath(config_filepath):
    path = Path(config_filepath)
    # Get just the file name without extension
    return path.stem


def get_log_dir(cfg, config_filepath):
    log_dir = "logs/" + "_".join([cfg.dataset, get_config_subpath(config_filepath)])
    return log_dir


def load_datamodule_from_config(cfg, fold_idx=0):
    common_kwargs = dict(
        if_cuda=cfg.if_cuda,
        train_batch=cfg.train_batch,
        val_batch=cfg.val_batch,
        test_batch=cfg.test_batch,
        data_filepath=cfg.data_filepath,
        dataset=cfg.dataset,
        num_folds=cfg.cv_folds if "cv_folds" in cfg else 5,
        fold_idx=fold_idx,
        num_workers=cfg.num_workers,
    )
    return AllenDataModule(
        **common_kwargs,
        bin_width=cfg.bin_width if "bin_width" in cfg else 50,
        session_id=cfg.session_id,
    )
  


def load_module_from_config(cfg):
    module = PoissonVAEModule(
        lr=cfg.lr,
        if_cuda=cfg.if_cuda,
        gamma=cfg.gamma,
        num_workers=cfg.num_workers,
        lr_schedule=cfg.lr_schedule,
        latent_dim=cfg.latent_dim,
        weight_decay=cfg.weight_decay,
        beta=cfg.beta,
        num_neurons=cfg.num_neurons,  
        decoder_num_layers=cfg.decoder_num_layers,
        encoder_num_layers=cfg.encoder_num_layers,
        hidden_size=cfg.hidden_size,
        linear=cfg.linear if 'linear' in cfg else False,
        lambda_fb=cfg.free_bits if 'free_bits' in cfg else 0.0
    )
    return module


def load_model_from_ckpt(cfg, log_dir):
    # Loads the MOST RECENT training checkpoint for the model with given config
    filepath = log_dir + "/checkpoints/"
    ckpt_files = glob.glob(os.path.join(filepath, "*.ckpt"))
    checkpoint_filepath = max(ckpt_files, key=os.path.getmtime)
    module = load_module_from_config(cfg)
    import munch
    torch.serialization.add_safe_globals([munch.Munch])
    ckpt = torch.load(checkpoint_filepath, weights_only=False)
    module.load_state_dict(ckpt["state_dict"])
    module.eval()
    module.requires_grad_(False)
    return module.model
  
  
def load_cv_models(cfg, base_dir):
    return list(map(lambda subdir: load_model_from_ckpt(cfg, subdir), get_cv_subdirs(cfg, base_dir)))
  
def get_cv_subdirs(cfg, base_dir):
    num_folds = cfg.cv_folds
    subdirs = []
    for fold_idx in range(num_folds):
      subdirs.append(f"{base_dir}/fold_{fold_idx}")
    return subdirs


def get_visualization_filepath(log_dir, file_name):
    vis_dir = log_dir + "/visualizations"
    mkdir(vis_dir)
    return vis_dir + "/" + file_name


def get_result_filepath(log_dir, file_name):
    res_dir = log_dir + "/results"
    mkdir(res_dir)
    return res_dir + "/" + file_name

def get_cluster_main_filepath(log_dir, folder_name, sub_folder):
    vis_dir = log_dir + "/cluster_visualizations"
    mkdir(vis_dir)
    sub_dir = vis_dir + f"/{sub_folder}"
    mkdir(sub_dir)
    fldr_dir = sub_dir + "/" + folder_name + "/"
    mkdir(fldr_dir)
    return fldr_dir

def get_cluster_visualization_filepath(log_dir, folder_name):
    vis_dir = log_dir + "/cluster_visualizations"
    mkdir(vis_dir)
    fldr_dir = vis_dir + "/" + folder_name + "/"
    mkdir(fldr_dir)
    return fldr_dir

def get_cluster_results_filepath(log_dir, folder_name, name):
    fldr_dir = get_cluster_visualization_filepath(log_dir, folder_name)
    results_log_dir = os.path.join(fldr_dir, "results")
    mkdir(results_log_dir)
    return  results_log_dir + f"/{name}_assignments.npy"

def get_cluster_assignments_results_filepath(log_dir, folder_name, name, sub_folder):
    fldr_dir = get_cluster_main_filepath(log_dir, folder_name, sub_folder)
    results_log_dir = os.path.join(fldr_dir, "results")
    mkdir(results_log_dir)
    return  results_log_dir + f"/{name}_assignments.npy"
 
behaviour_dict = {
  'cursor_pos': 'Cursor Position',
  'eye_pos': 'Eye Position',
  'hand_pos': 'Hand Position',
  'hand_vel': 'Hand Velocity',
  'cursor_vel': 'Cursor Velocity',
  'cursor_pos': 'Cursor Position',
  'position': 'Position',
  'velocity': 'Velocity',
  'heading_sincos': 'Heading Sin Cos',
  'speed': 'Speed',
  'pos': 'Position',
  'vel': 'Velocity',
  'head_direction': 'Head Direction',
} 
def behaviours_to_full_labels(behaviours):
  return list(map(lambda b: behaviour_dict[b], behaviours))

def behaviour_to_full_label(behaviour):
  return behaviour_dict[behaviour]


def get_custom_filepath(log_dir, file_name, folder_name_1, folder_name_2=None, folder_name_3=None, folder_name_4=None, folder_name_5=None, folder_name_6=None):
    dir = os.path.join(log_dir, folder_name_1)
    mkdir(dir)
    if folder_name_2 is not None:
        dir = os.path.join(dir, folder_name_2)
        mkdir(dir)
        if folder_name_3 is not None:
            dir = os.path.join(dir, folder_name_3)
            mkdir(dir)
            if folder_name_4 is not None:
                dir = os.path.join(dir, folder_name_4)
                mkdir(dir)
                if folder_name_5 is not None:
                    dir = os.path.join(dir, folder_name_5)
                    mkdir(dir)
                    if folder_name_6 is not None:
                        dir = os.path.join(dir, folder_name_6)
                        mkdir(dir)
    dir = os.path.join(dir, file_name)
    return dir
  

def ridge_regression_r2(X_train, y_train, X_test, y_test):
  gscv = GridSearchCV(Ridge(), {"alpha": np.logspace(-4, 0, 5)})
  gscv.fit(X_train, y_train)
  y_pred = gscv.predict(X_test)
  test_R2 = r2_score(y_test, y_pred)
  return test_R2


def get_behaviour_color(behaviour):
  color_dict = {
                # MC Maze
                "eye_pos":"#278327", 
                "hand_pos":"#0028ad", 
                "cursor_pos":"#ff7f0e", 
                "hand_vel":"#ff0026",

                # Custom Rat in a Box
                "pos":"#278327", 
                "head_direction":"#0028ad", 
                "speed":"#ff0026", 
                
                # Rat in a Box xCEBRA
                "position":"#278327", 
                "velocity":"#0028ad", 
                "heading_sincos":"#ff7f0e", 
                "speed":"#ff0026", 
                }
  return color_dict[behaviour]
