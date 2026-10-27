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



############ Important Variables ############
# Subject path to save data locally
data_dir = Path('data')
data_dir.mkdir(exist_ok=True)

#Baseline/recording duration in seconds
baseline_duration = 20
recording_duration = 30
myStream = 'EEG'

#OSC parameters to send to
sender = OSCSender(host='127.0.0.1', port=5005)

sub_id = str(input('\nInput Subject Id (e.g. sub001) and then press enter: '))
sess_id = str(input('\nInput Session Number (e.g. 01) and then press enter: '))

# Setting up Experiment with session number and subject identifier
nf = RTStream(
    subject_id=sub_id,
    session=sess_id,
    subjects_dir=str(data_dir), 
    montage='spherical_1005', 
    data_type='eeg',
    bandpass_freq=(1,50), 
    artifact_correction='asr',
    verbose=True
)

input('\nWe will begin a %i second baseline soon. Press Enter to start BASELINE ACQUISITION'%baseline_duration)

#Baseline acquisition and ASR 
nf.connect_to_lsl(
    stream_name=myStream, 
    verbose=True
)
nf.record_baseline(baseline_duration=baseline_duration, verbose=True)
nf.fit_asr(cutoff=5)


#Getting Channel Names
channels_all = nf.get_montage().ch_names
channels_interest = [['F3','Fz','F4'],['C3','Cz','C4'],['P3','Pz','P4']]
ba_chanInt = [[np.isin(channels_all,ci)] for ci in channels_interest]
osc_headers = []
for fr in ['theta','alpha']:
    for roi in ['frontal','central','parietal']:
        osc_headers.append('power_%s_%s'%(fr,roi))

for fr in ['theta','alpha']:
    for roi in ['frontal','central','parietal']:
        osc_headers.append('entropy_%s_%s'%(fr,roi))

# Disconnect from LSL Stream 
nf._teardown_existing_stream()

print('\nStream acquisition has temporarily halted.')
input('\nPress Enter to resume LSL stream acquisition and record data for %i seconds.'%recording_duration)

#Connect to LSL stream
nf.connect_to_lsl(
    stream_name=myStream, 
    verbose=True
)

modality_params = {
    'sensor_power_roi':{'chans_ba':ba_chanInt},
    'entropy_roi':{'chans_ba':ba_chanInt}
}

#Recording data
nf.record_main(
    duration=recording_duration,
    header_osc=osc_headers,
    modality=['sensor_power_roi', 'entropy_roi'],
    modality_params=modality_params,
    winsize=2,
    show_nf_signal=False,
    ref_channel='average',
    osc_sender=sender,
    verbose=True
)

print('\nFinish Recording and Saving Data to Local directory')
nf.save()
