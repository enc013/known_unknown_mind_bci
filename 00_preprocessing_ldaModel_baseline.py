from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import os

from mne_rt import RTStream, OSCSender
from mne_rt.protocols import ZScoreProtocol
from mne_rt.tools import simulate_raw, save_as_bids

from mne_rt.tools import (
    simulate_nf_session,
    AdaptiveLMSFilter, ASRDenoiser, GEDAIDenoiser, ORICA,
)

from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from scipy.integrate import simpson
from scipy.signal import welch, sosfiltfilt, butter
from scipy.linalg import sqrtm, pinv
from scipy import linalg
from mne_features.univariate import compute_spect_entropy
import mne
import pyxdf
from datetime import datetime
import pickle
import pandas as pd

########### INSTRUCTIONS FOR PIPELINE #################

# 1. Record two conditions: baseline & altered states in xdf
# 2. Clean the data using bandpass filter (1-50Hz) & ASR using scripts 
# 3. Load in two files in this script to extract features from two 
#       conditions and fit an LDA model to save as pkl file
# 4. Run the Online pipeline and it will load the LDA pkl file
#       to classify data segments into unaltered and 
#       altered states


############ Helper Functions ############

def compute_bandpower_rev1(
    data, sfreq, band, method="fft", relative=True, window="hann", n_fft=None, **kwargs
):
    """
    Compute the bandpower of EEG/MEG channels using various PSD estimation methods.

    Parameters
    ----------
    data : ndarray, shape (n_channels, n_samples)
            Input time series data.
    sfreq : float
            Sampling frequency in Hz.
    band : tuple of float
            Frequency band of interest (low, high) in Hz.
    method : {'fft', 'periodogram', 'welch', 'multitaper'}, default='fft'
            PSD estimation method.
    relative : bool, default=True
            Normalize by total power if True.
    window : str, default='hann'
            Window type (used only for 'fft').
    n_fft : int | None
            Number of FFT points (used only for 'fft').
    **kwargs : additional keyword arguments
            Passed to the respective PSD functions.

    Returns
    -------
    bandpower : ndarray, shape (n_channels,)
            Bandpower of each channel in the requested frequency band.
    """
    assert data.ndim == 2, "Input must be 2D: (n_channels, n_samples)"
    assert len(band) == 2 and band[0] <= band[1], "Band must be (low, high)"

    n_channels, n_samples = data.shape
    n_fft = n_fft or int(2 ** np.ceil(np.log2(n_samples)))

    if method == "welch":
        freqs, psd = welch(data, sfreq, axis=1, **kwargs)

    else:
        raise ValueError(f"Unsupported method '{method}'.")   

    # Frequency band selection
    mask = (freqs >= band[0]) & (freqs <= band[1])
    freq_res = freqs[1] - freqs[0] if len(freqs) > 1 else 1.0
    bp = simpson(psd[:, mask], dx=freq_res, axis=1)
    if relative:
        bp /= simpson(psd, dx=freq_res, axis=1)

    return bp

def butter_bandpass_rev1(l_freq, h_freq, sfreq, order):
    """Design a Butterworth band-pass filter.

    Parameters
    ----------
    l_freq : float
            Low cut-off frequency in Hz.
    h_freq : float
            High cut-off frequency in Hz.
    sfreq : float
            Sampling frequency in Hz.
    order : int
            Order of the Butterworth filter.

    Returns
    -------
    sos : ndarray
            Second-order sections representation of the band-pass filter,
            suitable for use with :func:`scipy.signal.sosfiltfilt`.
    """
    nyq = 0.5 * sfreq
    (low, high) = (l_freq / nyq, h_freq / nyq)
    sos = butter(order, [low, high], analog=False, btype="band", output="sos")
    return sos

def compute_entropy_rev1(
        data, sfreq,band,psd_method='welch'
    ):
    
    sos = butter_bandpass_rev1(band[0],band[1],sfreq,order=5)

    data_filt = sosfiltfilt(sos, data)

    ents = compute_spect_entropy(sfreq=sfreq, data=data_filt, psd_method=psd_method)

    return ents

def load_xdf_mne(filepath):
    #Loading in XDF
    streams, header = pyxdf.load_xdf(filepath, select_streams=[{'type': 'EEG'}])

    #Channel names:
    chan_names = np.array([s['label'][0] for s in streams[0]['info']['desc'][0]['channels'][0]['channel']])

    if len(chan_names) == 73:
        chan_remove = np.array(['Trig1','EX1','EX2','EX3','EX4','EX5','EX6','EX7','EX8'])
        chan_ba = np.array([c not in chan_remove for c in chan_names]).astype(bool)
        chan_names = [str(ch) for ch in chan_names[chan_ba]]
        montage = mne.channels.make_standard_montage('biosemi64')
        
        #Channel renaming
        dict_chanRename = {}
        for ch,ch_new in zip(chan_names, montage.ch_names):
            dict_chanRename[ch] = ch_new
    else: 
        montage = mne.channels.make_standard_montage('standard_1020')
        chan_all = montage.ch_names
        chan_ba = np.array([c in chan_all for c in chan_names]).astype(bool)
        chan_names = [str(ch) for ch in chan_names[chan_ba]]

        # NO Channel renaming
        dict_chanRename = {}
        
    #EEG data and converting to volts
    data = streams[0]['time_series'][:,chan_ba]
    # data *= 1e6

    #Channel types
    chan_types = ['eeg']*len(chan_names)

    #Sampling rate and channel numbers
    sfreq = float(streams[0]['info']['nominal_srate'][0])
    n_channels = data.shape[1]

    #Creating raw data
    info = mne.create_info(ch_names=chan_names, sfreq=sfreq, ch_types=chan_types)
    raw = mne.io.RawArray(data.T, info)
    if len(dict_chanRename) != 0:
        raw.rename_channels(dict_chanRename)

    raw.set_montage(montage)

    return raw

def asr_calibrate(
    data, sfreq, 
    cutoff=5.0, max_dropout_fraction=0.1,
    window_overlap=0.5, window_len=1.0
):
    
    n_ch, n_samp = data.shape
    win_samp = int(window_len*sfreq)

    if win_samp < 2:
        raise ValueError(
            f"window_len={window_len} s at {sfreq} Hz → {win_samp} samples: "
            "too short for covariance estimation."
        )
    if n_samp < win_samp:
        raise ValueError(f"Data has {n_samp} samples but window_len needs {win_samp}.")
    
    hop = max(int(win_samp * (1.0 - window_overlap)), 1)
    X = data - data.mean(axis=1, keepdims=True)
    
    # Per-window sample covariance matrices
    covs = np.stack(
        [
            (X[:, s : s + win_samp] @ X[:, s : s + win_samp].T) / win_samp
            for s in range(0, n_samp - win_samp + 1, hop)
        ]
    )
    
    # Discard windows with highest total power (likely artifact)
    if max_dropout_fraction > 0.0 and len(covs) > 1:
        power = np.array([np.trace(c) for c in covs])
        keep = power <= np.quantile(power, 1.0 - max_dropout_fraction)
        clean_covs = covs[keep] if keep.any() else covs
    else:
        clean_covs = covs
    
    # Mean clean covariance + small diagonal regularisation
    C0 = clean_covs.mean(axis=0)
    C0 += np.eye(n_ch) * (1e-8 * np.trace(C0) / n_ch)
    
    d, U = linalg.eigh(C0)
    order = np.argsort(d)[::-1]  # descending eigenvalue order
    
    U = U[:, order]
    T = cutoff * np.sqrt(np.maximum(d[order],0.0))

    return U,T

def asr_fit(
    data,U,T
):
    mean = data.mean(axis=1, keepdims=True)
    Z = U.T @ (data-mean)
    rms = np.sqrt(np.mean(Z**2, axis=1))
    bad = rms > T
    
    if not bad.any():
        return data
        
    Z[bad] = 0.0
    return U @ Z + mean


############ Important Variables ############
# Subject path to save data locally
data_dir = Path('data')
data_dir.mkdir(exist_ok=True)

model_dir = Path('lda_model')
model_dir.mkdir(exist_ok=True)

train_dir = Path('data_training')
train_dir.mkdir(exist_ok=True)

asr_dir = Path('data_asr')
asr_dir.mkdir(exist_ok=True)

#Number of 1 second epochs for training (3 minutes)
nb = 120
 
#Finding latest baseline
latest_file = max(train_dir.glob("*_baseline.xdf"), key=lambda p: p.stat().st_mtime if p.is_file() else 0)
path_xdf = latest_file
filepath_unaltered = train_dir / path_xdf

#Finding latest baseline
latest_file = max(train_dir.glob("*_altered.xdf"), key=lambda p: p.stat().st_mtime if p.is_file() else 0)
path_xdf = latest_file
filepath_altered = train_dir / path_xdf

#Loading training data for participant
eeg_unaltered = load_xdf_mne(filepath_unaltered)
eeg_altered = load_xdf_mne(filepath_altered)
# eeg_unaltered = mne.io.read_raw_eeglab(filepath_unaltered)
# eeg_altered = mne.io.read_raw_eeglab(filepath_altered)

#Sampling Rate
srate = eeg_unaltered.info['sfreq']

#Preprocessing
# bandpass filter 
eeg_unaltered.filter(l_freq=1.0, h_freq=50)
eeg_altered.filter(l_freq=1.0, h_freq=50)

#Calibrating With ASR with unaltered Data
cutoff = 10
data = eeg_unaltered.get_data().copy()
sfreq = eeg_unaltered.info['sfreq']
U,T = asr_calibrate(data, sfreq, cutoff=cutoff)

#Cleaning data
data_unaltered = eeg_unaltered.get_data().copy()
data_altered = eeg_altered.get_data().copy()

data_unaltered_clean = asr_fit(data_unaltered,U,T)
data_altered_clean = asr_fit(data_altered,U,T)

eeg_unaltered = mne.io.RawArray(data_unaltered_clean, eeg_unaltered.info)
eeg_altered = mne.io.RawArray(data_altered_clean, eeg_altered.info)

#Re-referencing
ref_channels = 'average'
eeg_unaltered = eeg_unaltered.copy().set_eeg_reference(ref_channels='average')
eeg_altered = eeg_altered.copy().set_eeg_reference(ref_channels='average')

#Channel Labels
channel_labels = eeg_unaltered.ch_names

#Epoching data
epochs_unaltered = mne.make_fixed_length_epochs(eeg_unaltered)
epochs_altered = mne.make_fixed_length_epochs(eeg_altered)

# Extracting epochs to train (see LINE 138 for number of epochs)
data_unaltered = epochs_unaltered.get_data()[5:5+nb]
data_altered = epochs_altered.get_data()[5:5+nb]
# data_altered = epochs_altered.get_data()[5:6+nb]

#Calculating Features
freq_bands = [(4,8), (8,13)]
channels_interest = [['F3','Fz','F4'],['C3','Cz','C4'],['P3','Pz','P4']]

# Bandpower features for Unaltered states
bp_features_unalt = np.zeros((data_unaltered.shape[0],6))
for i in np.arange(data_unaltered.shape[0]):
    d = data_unaltered[i,:,:]
    temp_array = []
    for fb in freq_bands:

        bp = compute_bandpower_rev1(
            d,srate,fb,method='welch'
        )

        for chans in channels_interest:
            ba = np.isin(np.array(channel_labels), np.array(chans))
            temp_array.append(bp[ba].mean())

    bp_features_unalt[i,:] = np.array(temp_array)

# Bandpower features for Altered states
bp_features_alt = np.zeros((data_altered.shape[0],6))
for i in np.arange(data_altered.shape[0]):
    d = data_altered[i,:,:]
    temp_array = []
    for fb in freq_bands:

        bp = compute_bandpower_rev1(
            d,srate,fb,method='welch'
        )

        for chans in channels_interest:
            ba = np.isin(np.array(channel_labels), np.array(chans))
            temp_array.append(bp[ba].mean())

    bp_features_alt[i,:] = np.array(temp_array)

# Entropy Featurers for Unaltered states
ent_features_unalt = np.zeros((data_unaltered.shape[0],6))
for i in np.arange(data_unaltered.shape[0]):
    d = data_unaltered[i,:,:]
    temp_array = []
    for fb in freq_bands:

        ents = compute_entropy_rev1(d,srate,fb)

        for chan in channels_interest:
            ba = np.isin(np.array(channel_labels), np.array(chans))
            temp_array.append(ents[ba].mean())
    
    ent_features_unalt[i,:] = np.array(temp_array)

# Entropy Features for Altered states
ent_features_alt = np.zeros((data_altered.shape[0],6))
for i in np.arange(data_altered.shape[0]):
    d = data_altered[i,:,:]
    temp_array = []
    for fb in freq_bands:

        ents = compute_entropy_rev1(d,srate,fb)

        for chan in channels_interest:
            ba = np.isin(np.array(channel_labels), np.array(chans))
            temp_array.append(ents[ba].mean())
    
    ent_features_alt[i,:] = np.array(temp_array)

#Concatenating EEG features
eeg_features_unalt = np.hstack([bp_features_unalt, ent_features_unalt])
eeg_features_alt = np.hstack([bp_features_alt, ent_features_alt])

df_unalt = pd.DataFrame(eeg_features_unalt)
df_alt = pd.DataFrame(eeg_features_alt)

df_unalt.to_csv('eeg_features_unalt.csv',index=False)
df_alt.to_csv('eeg_features_alt.csv', index=False)

classes_train = np.array(['unaltered']* eeg_features_unalt.shape[0] + ['altered']*eeg_features_alt.shape[0]).reshape(-1,1)
eeg_features_train = np.vstack([eeg_features_unalt, eeg_features_alt])

#Training Linear Discriminant Analysis Model
lda = LinearDiscriminantAnalysis()
lda.fit(eeg_features_train, classes_train)

timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
filename_model = f'lda_{timestamp}.pkl'
filepath_model = model_dir / filename_model

filename_asr = f'asrCalibrate_{timestamp}.pkl'
filepath_asr = asr_dir / filename_asr

with open(filepath_model, 'wb') as file:
    pickle.dump(lda, file)

with open(filepath_asr, 'wb') as file:
    dict_asr = {'U':U, 'T':T, 'cutoff':cutoff}
    pickle.dump(dict_asr,file)

print("LDA saved successfully at %s"%filepath_model)
print("ASR Calibration saved successfully at %s"%filepath_asr)