from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import os
import pickle
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

from mne_rt import RTStream, OSCSender
from mne_rt.protocols import ZScoreProtocol
from mne_rt.tools import simulate_raw, save_as_bids

from mne_rt.tools import (
    simulate_nf_session,
    AdaptiveLMSFilter, ASRDenoiser, GEDAIDenoiser, ORICA,
)
import mne
import pyxdf
from datetime import datetime
import pickle

############ Helper Function ############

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

############ Important Variables ############

#LSL Recording Name
myStream = 'WS-default'

#Recording Duration
recording_duration = 180

# Directories
data_dir = Path('data')
train_dir = Path('data_training')
model_dir = Path('lda_model')
asr_dir = Path('data_asr')

#Finding latest LDA model path
latest_file = max(train_dir.glob("*_baseline.xdf"), key=lambda p: p.stat().st_mtime if p.is_file() else 0)
path_xdf = latest_file

#Finding latest LDA model path
latest_file = max(model_dir.glob("*"), key=lambda p: p.stat().st_mtime if p.is_file() else 0)
path_lda = latest_file

# Loading LDA model 
with open(path_lda, 'rb') as file:
    # Load the object from the file
    lda_model = pickle.load(file)

#Finding latest LDA model path
latest_file = max(asr_dir.glob("*"), key=lambda p: p.stat().st_mtime if p.is_file() else 0)
path_asr = latest_file

# Loading ASR Calibrations
with open(path_asr, 'rb') as file:
    # Load the object from the file
    asr_parameters = pickle.load(file)



# print(asr._U.shape)
# print(asr._T.shape)

# Loading XDF to get Channel information
eeg = load_xdf_mne(path_xdf)
channels_all = eeg.info['ch_names']
eeg.filter(l_freq=1.0, h_freq=50)

#ASR variable with calibration
asr = ASRDenoiser(
    cutoff=5.0
)
asr.fit(
    data=eeg.get_data().copy(),
    sfreq=eeg.info['sfreq'])

#OSC parameters to send to
sender = OSCSender(host='127.0.0.1', port=5005)

sub_id = str(input('\nInput Subject Id (e.g. 001) and then press enter: '))
sess_id = str(input('\nInput Session Number (e.g. 01) and then press enter: '))

# Setting up Experiment with session number and subject identifier
nf = RTStream(
    subject_id=sub_id,
    session=sess_id,
    subjects_dir=str(data_dir), 
    montage='spherical_1020', # biosemi64 'spherical_1005', spherical_1020
    data_type='eeg',
    bandpass_freq=(1,50), 
    artifact_correction='asr',
    verbose=True
)
nf.asr = asr

#Getting Channel Names
# channels_all = nf.get_montage().ch_names
channels_interest = [['F3','Fz','F4'],['C3','Cz','C4'],['P3','Pz','P4']]
ba_chanInt = [[np.isin(channels_all,ci)] for ci in channels_interest]
osc_headers = []
for fr in ['theta','alpha']:
    for roi in ['frontal','central','parietal']:
        osc_headers.append('power_%s_%s'%(fr,roi))

for fr in ['theta','alpha']:
    for roi in ['frontal','central','parietal']:
        osc_headers.append('entropy_%s_%s'%(fr,roi))

# # Disconnect from LSL Stream 
# nf._teardown_existing_stream()

# # print('\nStream acquisition has temporarily halted.')
input('\nPress Enter to start LSL stream acquisition and record data for %i seconds.'%recording_duration)

#Connect to LSL stream
nf.connect_to_lsl(
    stream_name=myStream, 
    verbose=True
)

modality_params = {
    'sensor_power_roi':{'chans_ba':ba_chanInt, 'relative':True},
    'entropy_roi':{'chans_ba':ba_chanInt}
}

#Recording data
nf.record_main(
    duration=recording_duration,
    picks=channels_all,
    header_osc=osc_headers,
    modality=['sensor_power_roi', 'entropy_roi'],
    modality_params=modality_params,
    winsize=2,
    show_nf_signal=False,
    lda_model=lda_model,
    osc_sender=sender,
    verbose=True
)

print('\nFinish Recording and Saving Data to Local directory')
nf.save()
