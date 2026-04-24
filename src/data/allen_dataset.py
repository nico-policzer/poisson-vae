import torch
import h5py
import numpy as np
from torch.utils.data import Dataset
from nlb_tools.nwb_interface import NWBDataset
from nlb_tools.make_tensors import make_train_input_tensors
from pathlib import Path
import os
from .data_helpers import DataHelpers
from allensdk.brain_observatory.ecephys.ecephys_project_cache import EcephysProjectCache

import pandas as pd
class AllenDatasetLoader:
    def __init__(
        self,
        dataset_name,
        flag,
        data_filepath,
        bin_width,
        session_id,
    ):
        self.dataset_loaded = False
        self.dataset_name = dataset_name
        self.bin_width = bin_width
        self.flag = flag
        self.data_filepath = data_filepath
        self.session_id = session_id
        
        self.UNIT_METRICS = ['unit_ids', 'run_pval_dg', 'g_osi_dg', 'g_dsi_dg', 'run_mod_dg']

        loaded_dataset_dir = f"./loaded_datasets/{dataset_name}/sess{session_id}bin={bin_width}"
        os.makedirs(loaded_dataset_dir, exist_ok=True)
        self.dataset_fp = f"./loaded_datasets/{dataset_name}/sess{session_id}bin={bin_width}/{flag}.h5"
        
    def load_and_bin_dataset(self):
        print(f'Loading and binning {self.flag} session {self.session_id}, this may take a few minutes.')
        self.load_session_metadata()
        epochs = self.session.get_stimulus_epochs()
        target_epochs = epochs[epochs['stimulus_name'] == 'drifting_gratings']
        if self.flag == 'train':
          target_epochs = target_epochs[:2]
        else: 
          target_epochs = target_epochs[-1:]
        
        # Allen Defaults, replace with config params, but leave for now
        min_snr = 1
        max_isi = 0.5
        
        good_units_ids = self.session.units[
          (self.session.units.snr>min_snr)&(self.session.units.isi_violations<max_isi)
        ].index.values
        
        bin_width = self.bin_width / 1000 # ms -> seconds
        
        gaze_data = self.session.get_screen_gaze_data()
        
        full_dataset_dict = {
          'speed': [],
          'pupil_size': [],
          'condition' : [],
          'spikes': [],
          'orientation': [],
          'temporal_frequency': [],
          'unit_ids': [],
          'run_pval_dg': [],
          'g_osi_dg': [], 
          'g_dsi_dg': [],
          'run_mod_dg': [],
        }
        
        for epoch in target_epochs.itertuples(index=False):
          edges = np.arange(epoch.start_time,  epoch.stop_time + bin_width, bin_width)
          full_dataset_dict['speed'].append(self.bin_runnning_speed(edges))
          full_dataset_dict['pupil_size'].append(self.bin_pupil_size(edges, gaze_data))
          full_dataset_dict['spikes'].append(self.bin_spikes(good_units_ids, edges))
          binned_condition_ids = self.bin_stimulus_conditions(edges)
          full_dataset_dict['condition'].append(binned_condition_ids)
          full_dataset_dict['orientation'].append(self.get_condition_attr(binned_condition_ids, 'orientation'))
          full_dataset_dict['temporal_frequency'].append(self.get_condition_attr(binned_condition_ids, 'temporal_frequency'))
        
        
        # Workaround - we keep these as lists so np.concatenate below doesn't get angry
        
        full_dataset_dict['unit_ids'] = [good_units_ids]
        full_dataset_dict['run_pval_dg'] = [self.get_units_analysis_metric(good_units_ids, 'run_pval_dg')]
        full_dataset_dict['g_osi_dg'] = [self.get_units_analysis_metric(good_units_ids, 'g_osi_dg')]
        full_dataset_dict['g_dsi_dg'] = [self.get_units_analysis_metric(good_units_ids, 'g_dsi_dg')]
        full_dataset_dict['run_mod_dg'] = [self.get_units_analysis_metric(good_units_ids, 'run_mod_dg')]
        with h5py.File(self.dataset_fp, 'w') as hf:
          for key, val in full_dataset_dict.items():
              data = np.concatenate(val) # concat over epochs
              hf.create_dataset(key, data=data)
              
    def get_units_analysis_metric(self, unit_ids, metric):
      # requires session metadata saved previously (self.cache defined)
      good_unit_analysis_metrics = self.cache.get_unit_analysis_metrics_by_session_type('brain_observatory_1.1').loc[unit_ids]
      results = good_unit_analysis_metrics[metric].values
      return results
      
      
    def bin_stimulus_conditions(self, edges):
      # given bin edges and presentation times, assign the stimulus_condition_id corresponding to the stimulus presented in each bin.
      # No stimulus means gray/mean luminance activity (shown between stimuli), and we assign these a 0.
      presentations = self.session.stimulus_presentations
      first_bin_start = edges[0]
      last_bin_end = edges[-1]
      epoch_presentations = presentations[(presentations['stop_time'] > first_bin_start) & (presentations['start_time'] < last_bin_end)]
      
      n_bins = len(edges) - 1
      condition_ids = np.zeros(n_bins)
      # Empty bins remain 0 (spontaneous, mean luminence stimulus)
      for presentation in epoch_presentations.itertuples(index=False):
        condition_ids[(edges[:-1] > presentation.start_time) & (edges[:-1] <= presentation.stop_time)] = presentation.stimulus_condition_id
      return condition_ids
    
    def get_condition_attr(self, binned_condition_ids, attr_name):
      # Map from condition ids to the attribute name.
      
      conds = self.session.stimulus_conditions
      binned_attribute_values = conds.iloc[binned_condition_ids][attr_name].values
      # Above maps null to str 'null'. Return as NaN
      binned_attribute_values = pd.to_numeric(binned_attribute_values, errors='coerce')
      return binned_attribute_values
      
      
    def bin_spikes(self, unit_ids, edges):
      # For each unit in unit_ids, we bin the spikes in session.spike_times[unit_id] 
      # into bins given by edges
      first_bin_start = edges[0]
      last_bin_end = edges[-1]
      print("Binning spikes. May take time.")
      spikes = np.zeros((len(edges) - 1, len(unit_ids))) # (neurons, bins)
      
      for idx, unit_id in enumerate(unit_ids):
        print(f'binning {unit_id}')
        spike_times = self.session.spike_times[unit_id]
        spike_times = spike_times[(spike_times > first_bin_start) & (spike_times < last_bin_end)] 
        spikes[:, idx], _ = np.histogram(spike_times, bins=edges)
        
      return spikes
    
    def bin_runnning_speed(self, edges):
      # Bin speed given by self.session.runnning_speed into bin edges
      print("Binning running speed")
      first_bin_start = edges[0]
      last_bin_end = edges[-1]
      running_speed = self.session.running_speed
      epoch_running_speed = running_speed[(running_speed['start_time'] > first_bin_start)&(running_speed['start_time'] < last_bin_end)]
      speed = self.bin_behaviour(epoch_running_speed.start_time.values, epoch_running_speed.velocity.values, edges)
      return speed 
    
    def bin_pupil_size(self, edges, gaze_data):
      first_bin_start = edges[0]
      last_bin_end = edges[-1]
      print("Binning pupil size")
      
      epoch_pupil_size = gaze_data[(gaze_data.index < last_bin_end) & (gaze_data.index > first_bin_start)]['raw_eye_area']
      
      # remove Nan timesteps before binning (we just treat these as missing vals instead)
      pupil_size_times = epoch_pupil_size.index.values
      pupil_size_vals = epoch_pupil_size.values
      pupil_size_times = pupil_size_times[~np.isnan(pupil_size_vals)]
      pupil_size_vals = pupil_size_vals[~np.isnan(pupil_size_vals)]
      pupil_size = self.bin_behaviour(pupil_size_times, pupil_size_vals, edges)
      return pupil_size
    
    def bin_behaviour(self, timestamps, behaviour, bin_edges):
      # Given bin edges and timestamped behavioural signal, take the mean
      # signal over all recorded timesteps inside each bin. Empty bins are
      # linearly interpolated. 
      
      bin_indices = np.digitize(timestamps, bin_edges) - 1  # make 0-indexed
      n_bins = len(bin_edges) - 1

      # Sum velocities per bin and count entries per bin
      attr_sum = np.bincount(bin_indices, weights=behaviour, minlength=n_bins)
      counts  = np.bincount(bin_indices, minlength=n_bins)

      # Mean velocity per bin (avoid divide-by-zero for empty bins)
      
      mean_attr = np.where(counts > 0, attr_sum / counts, np.nan)
      
      nans = np.isnan(mean_attr)
      indices = np.arange(len(mean_attr))
      # Replace NaNs with interpolated values
      mean_attr[nans] = np.interp(indices[nans], indices[~nans], mean_attr[~nans])
      return mean_attr
    
    def load_session_metadata(self):
        manifest_path = os.path.join(self.data_filepath, "manifest.json")
        self.cache = EcephysProjectCache.from_warehouse(manifest=manifest_path)
        self.session = self.cache.get_session_data(self.session_id)
        
    def load_behaviour(self, name):
        if not Path(self.dataset_fp).is_file():
            self.load_and_bin_dataset()
        dataset = h5py.File(self.dataset_fp, "r")
        if name not in dataset.keys():
          raise UserWarning(f'No {name} key in dataset. Only {dataset.keys()}')
        return torch.from_numpy(dataset[name][:]).float()[:, None]

    def load_spikes(self):
        if not Path(self.dataset_fp).is_file():
            self.load_and_bin_dataset()
        dataset = h5py.File(self.dataset_fp, "r")
        return torch.from_numpy(dataset['spikes'][:]).float()[:, :]
    
    def load_unit_metrics(self):
      if not Path(self.dataset_fp).is_file():
            self.load_and_bin_dataset()
            
      dataset = h5py.File(self.dataset_fp, "r")
      return_dict = {}
      for metric in self.UNIT_METRICS:
        return_dict[metric] = torch.from_numpy(dataset[metric][:]).float()
      return return_dict
      
class AllenSpikes:
    def __init__(self, data):
        self.data = data

    def __getitem__(self, idx):
        return self.data[idx]

    def __len__(self):
        return self.data.shape[0]


class AllenTarget:
    def __init__(self, data, id, normalize):
        if normalize:
            data = DataHelpers.normalize(data)
        self.data = data
        self.id = id

    def get_id(self):
        return self.id

    def __getitem__(self, idx):
        return self.data[idx]

    def __len__(self):
        return self.data.shape[0]
      
    def is_eq(self, val):
      return self.data == val
      
    
    def not_nan(self):
      return ~torch.isnan(self.data)

class AllenDataset(Dataset):
    def __init__(
        self,
        data_filepath,
        flag,
        dataset_name,
        bin_width,
        session_id,
    ):
            
      target_names = ['speed', 'pupil_size', 'condition', 'orientation', 'temporal_frequency']
      
      self.targets = {}
      
      self.data_loader = AllenDatasetLoader(
          dataset_name,
          flag,
          data_filepath,
          bin_width,
          session_id
      ) 
      
      self.spikes = AllenSpikes(self.data_loader.load_spikes())
      
      for target in target_names:
          self.targets[target] = AllenTarget(self.data_loader.load_behaviour(target), target, normalize=False)
      # Keep only samples where orientation is available (not NaN).
      print("Note: Filtering for only samples where drifting grating was shown.")
      valid_targets = self.targets['orientation'].not_nan().squeeze(-1)
      
      
      for target_name in self.targets.keys():
        self.targets[target_name] = self.targets[target_name][valid_targets]
         
      self.spikes = self.spikes[valid_targets]

    def __len__(self):
        return len(self.spikes)

    def __getitem__(self, idx):
        item = {}
        item["spikes"] = self.spikes[idx]

        for target in self.targets.keys():
          item[target] = self.targets[target][idx]
            
        item['sample_index'] = idx
        return item
      
    def get_unit_metrics(self):
      return self.data_loader.load_unit_metrics()
