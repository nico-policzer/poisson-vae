import numpy as np

import pytorch_lightning as pl
import torch
from torch.utils.data import Subset

from src.data.allen_dataset import AllenDataset

class DataModule(pl.LightningDataModule):
    def __init__(
        self,
        if_cuda: bool,
        train_batch: int,
        val_batch: int,
        test_batch: int,
        num_workers: int,
        num_folds: int,
        fold_idx: int,
    ) -> None:
        super().__init__()
        self.save_hyperparameters()
        self.num_samples = None
        self.kwargs = {"pin_memory": True} if self.hparams.if_cuda else {}
        
        full_dataset = self.dataset("train")
        
        n = len(full_dataset)
        indices = np.arange(n)
        fold_size = n // self.hparams.num_folds

        val_start = self.hparams.fold_idx * fold_size
        val_end = val_start + fold_size if self.hparams.fold_idx < self.hparams.num_folds - 1 else n

        val_indices = indices[val_start:val_end]
        train_indices = np.concatenate([indices[:val_start], indices[val_end:]])

        self.train_dataset = Subset(full_dataset, train_indices)
        self.val_dataset = Subset(full_dataset, val_indices)
        self.num_samples = len(self.train_dataset)
        
        self.test_dataset = self.dataset("test")
        
        # Each child only has to make self.dataset('test') and self.dataset('val') available.

    def get_num_samples(self):
        if self.num_samples is None:
            train_dataset = self.dataset("train")
            self.num_samples = (
                train_dataset.num_samples if hasattr(train_dataset, "num_samples") else len(train_dataset)
            )
        return self.num_samples

    def train_dataloader(self):
        return torch.utils.data.DataLoader(
            dataset=self.train_dataset,
            batch_size=self.hparams.train_batch,
            shuffle=True,
            num_workers=self.hparams.num_workers,
            **self.kwargs,
        )

    def val_dataloader(self):
        return torch.utils.data.DataLoader(
            dataset=self.val_dataset,
            batch_size=self.hparams.val_batch,
            shuffle=False,
            num_workers=self.hparams.num_workers,
            **self.kwargs,
        )

    def test_dataloader(self):
        return torch.utils.data.DataLoader(
            dataset=self.test_dataset,
            batch_size=self.hparams.test_batch,
            shuffle=False,
            num_workers=self.hparams.num_workers,
            **self.kwargs,
        )

class AllenDataModule(DataModule):
    def __init__(
        self,
        dataset: str,
        if_cuda: bool,
        train_batch: int,
        val_batch: int,
        test_batch: int,
        num_workers: int,
        data_filepath: str,
        num_folds: int, 
        fold_idx: int,
        bin_width: int,
        session_id: int,
    ) -> None:

        super().__init__(if_cuda, train_batch, val_batch, test_batch, num_workers, num_folds, fold_idx)
        self.save_hyperparameters()

    def dataset(self, flag, hold_out_visual_stimuli=True):
        dataset = AllenDataset(
            data_filepath=self.hparams.data_filepath,
            flag=flag,
            dataset_name=self.hparams.dataset,
            bin_width=self.hparams.bin_width,
            session_id=self.hparams.session_id,
        )
        return dataset
