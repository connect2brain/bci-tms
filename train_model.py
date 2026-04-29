#%%
import matplotlib as mpl
import tensorflow as tf
tf.config.set_visible_devices([], 'GPU')
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'

import os
import numpy as np
import matplotlib.pyplot as plt
import mne
import mneflow
import pandas as pd

#%% align NeurOne triggers with csv events file

# load NeurOne data
data_folder = 'Y:\\bci_tms\\video\\'

# Load raw data (converted from NeurOne data format to .set in EEGlab)
data_raw_file = os.path.join(data_folder, 'raw_neurone_ME_training_data.set')
raw_eeg = mne.io.read_raw_eeglab(data_raw_file)

# load trigger events from raw EEG
events, event_id = mne.events_from_annotations(raw_eeg)
print(events)

# load trigger event list (from NeuroSimo, the following header added manually: TIMEPOINT,TYPE,TYPE_CODE,CONDITION,CONDITION_CODE)
data_raw_file_csv = os.path.join(data_folder, 'triggers_header.txt')
df = pd.read_csv(data_raw_file_csv)

#%% 
df_filtered = df[df['TYPE'] == 'TRIAL']

# remove the TRIAL event corresponding to resting state
df_fixed = df_filtered.drop([2543])

df_points = np.array(df_fixed['TIMEPOINT'])
df_codes = np.array(df_fixed['CONDITION_CODE'])
# Replace 4s with 1s (because we only have class types 2, 3, and 4 in this experiment)
df_codes[df_codes == 4] = 1
# Replace 3s with 0s
df_codes[df_codes == 3] = 0

#%% remove last event from events: this corresponds to the resting-state start
events = np.delete(events, -1, 0)

#%% check that time points align in df and triggers
for index, timepoint in enumerate(events[:-1,0]):
    difference = events[index+1,0] - events[index,0]    
    diff_df = int(1000*(df_points[index+1] - df_points[index]))

    if index > 1:
        if difference > diff_df + 2:
            print(f'problem with index: {index}')
            print(f'difference: {difference} and diff_df {diff_df}')

#%%
assert events.shape[0] == df_fixed.shape[0]

#%% edit event codes to align with event types

events[:,2] = df_codes
print(events)
# save corrected events
mne.write_events(os.path.join(data_folder, 'corrected-ME-training-eve.fif'), events)

#%%
data_folder = 'Y:\\bci_tms\\video\\'

events = mne.read_events(os.path.join(data_folder, 'corrected-ME-training-eve.fif'))
event_id = {'right_me': 0, 'left_me': 1, 'nothing': 2}

easycap_montage = mne.channels.make_standard_montage("easycap-M1")
raw_eeg.set_montage(easycap_montage)

# make 1000-Hz raw epochs
epochs = mne.Epochs(
    raw_eeg,
    events=events,
    event_id=event_id,
    tmin=0,
    tmax=2,
    reject=None,
    baseline=None,
    detrend = None,
    preload=True,
)
# check visually
fig = epochs.plot(scalings = dict(eeg=1.5e-4), n_channels = 20)
plt.show()
print(epochs.info)

#%% save
epochs.save(os.path.join(data_folder, 'ME_raw_1kHz-2s-training-epo.fif'))

#%% online preprocessing as offline version

original_data = epochs.get_data()  # shape: (n_epochs, n_channels, n_times)

# Determine new number of samples after downsampling
ds = 8
new_n_times = original_data.shape[2] // ds + 1  # Calculate new length of time axis

# Create a container for modified data with the new shape
processed_data = np.zeros((original_data.shape[0], original_data.shape[1], new_n_times))

for i_epoch in range(original_data.shape[0]):
    eeg_samples = original_data[i_epoch:i_epoch + 1, :, :]  # Select a single epoch

    eeg_samples = np.asarray(eeg_samples)
    if eeg_samples.ndim == 1:
        eeg_samples = eeg_samples[None, None, :]          # (1, 1, time)
    elif eeg_samples.ndim == 2:
        eeg_samples = eeg_samples[None, ...]              # (1, channels, time)
    elif eeg_samples.ndim != 3:
        raise ValueError("eeg_samples must be 1D, 2D, or 3D (epochs, channels, time)")

    # Bandpass filter (last axis is time)
    filtered_data = mne.filter.filter_data(
        eeg_samples, sfreq=epochs.info['sfreq'],
        l_freq=0.1, h_freq=70.0, method='iir', verbose=False
    )

    # Downsample by integer factor
    ds = 8
    downsampled_data = filtered_data[:, :, ::ds]
    
    # Average reference across channels (axis=1)
    average_ref_data = downsampled_data - np.mean(downsampled_data, axis=1, keepdims=True)

    # Normalize: subtract mean over time (per channel), divide by std over channels+time (per epoch)
    mean_over_time = average_ref_data.mean(axis=2, keepdims=True)
    std_over_chs_time = average_ref_data.std(axis=(1, 2), keepdims=True)
    normalized = (average_ref_data - mean_over_time) / (std_over_chs_time + 1e-12)

    # Update the processed_data array
    processed_data[i_epoch] = normalized

# Create a new Epochs object
info = epochs.info.copy()
events = epochs.events
event_id = epochs.event_id
processed_epochs = mne.EpochsArray(processed_data, info, events=events, event_id=event_id, verbose=False)

#%% plot epochs

fig = processed_epochs.plot(scalings = dict(eeg=9), n_channels = 20)
plt.show()

#%%
processed_epochs.save(os.path.join(data_folder, 'ME-online-prepr-training-epo.fif'))
# %%

training_epochs = mne.read_epochs(os.path.join(data_folder, 'ME-online-prepr-training-epo.fif'))

import_opt = dict(path=data_folder,  # path where TFR files will be saved
                  data_id='ME_sub6_online_2',  # name of TFRecords files
                  input_type='trials',
                  target_type='int',
                  scale=False,
                  crop_baseline=False,
                  n_folds=5, # validation set size set to 20% of all data
                  overwrite=True,
                  segment=False,
                  test_set='holdout')

# write TFRecord files and metadata file to disk
meta = mneflow.produce_tfrecords(training_epochs, **import_opt)

#%% train model
path = data_folder
data_id='ME_sub6_online_2'

meta = mneflow.utils.load_meta(path + data_id)
dataset = mneflow.Dataset(meta=meta)

lf_params = dict(n_latent=32, #number of latent factors
                 filter_length=32, #convolutional filter length in time samples
                 nonlin = tf.nn.relu,
                 pooling = 32,
                 stride = 32,
                 padding = 'SAME',
                 dropout = 0.4,
                 l1_lambda=1e-3,
                 l1_scope=['dmx', 'tconv', 'fc'],
                 l2_scope=[],
                 l2_lambda=0,
                 pool_type='max')
meta.update(model_specs=lf_params)
model = mneflow.models.VARCNN(meta=meta, dataset=dataset)
model.build(learn_rate=3e-4)
model.train(n_epochs=500, eval_step=50, early_stopping=10, collect_patterns=False)

test_loss, test_acc = model.evaluate(meta.data['test_paths'])
print("Test set: Loss = {:.4f} Accuracy = {:.4f}".format(test_loss, test_acc))

print(model.cm)
model.plot_hist()

#%%
model.save()