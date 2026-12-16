import numpy as np
import scipy.io.wavfile as sci
from scipy import signal

def estimate_mic_gains(X1, X2, S1=(0,1,2,3), S2=(2,3,4,5)):
    l1, l2 = X1.std(axis=1), X2.std(axis=1)
    overlap = sorted(set(S1) & set(S2))

    ratios = l1[overlap]/l2[overlap]

    print("alpha/beta per overlapping mic [dB]:", 20 * np.log10(ratios))

    ab = np.exp(np.mean(np.log(ratios)))
    g = np.zeros(X1.shape[0])
    g[list(S1)] = l1[list(S1)]
    for m in set(S2) - set(S1):
        g[m] = l2[m] * ab

    return g/g[0]



Fs, x1 = sci.read("Calibration/Recordings/1234still/home/ip3/audio_web_server/recordings/recording_2026-11-04_18-38-03_channel_1.wav")
Fs, x2 = sci.read("Calibration/Recordings/1234still/home/ip3/audio_web_server/recordings/recording_2026-11-04_18-38-03_channel_2.wav")
Fs, x3 = sci.read("Calibration/Recordings/1234still/home/ip3/audio_web_server/recordings/recording_2026-11-04_18-38-03_channel_3.wav")
Fs, x4 = sci.read("Calibration/Recordings/1234still/home/ip3/audio_web_server/recordings/recording_2026-11-04_18-38-03_channel_4.wav")
Fs, x5 = sci.read("Calibration/Recordings/1234still/home/ip3/audio_web_server/recordings/recording_2026-11-04_18-38-03_channel_5.wav")
Fs, x6 = sci.read("Calibration/Recordings/1234still/home/ip3/audio_web_server/recordings/recording_2026-11-04_18-38-03_channel_6.wav")

Fs, x7 = sci.read("Calibration/Recordings/3456still/home/ip3/audio_web_server/recordings/recording_2026-11-04_18-36-48_channel_1.wav")
Fs, x8 = sci.read("Calibration/Recordings/3456still/home/ip3/audio_web_server/recordings/recording_2026-11-04_18-36-48_channel_2.wav")
Fs, x9 = sci.read("Calibration/Recordings/3456still/home/ip3/audio_web_server/recordings/recording_2026-11-04_18-36-48_channel_3.wav")
Fs, x10 = sci.read("Calibration/Recordings/3456still/home/ip3/audio_web_server/recordings/recording_2026-11-04_18-36-48_channel_4.wav")
Fs, x11 = sci.read("Calibration/Recordings/3456still/home/ip3/audio_web_server/recordings/recording_2026-11-04_18-36-48_channel_5.wav")
Fs, x12 = sci.read("Calibration/Recordings/3456still/home/ip3/audio_web_server/recordings/recording_2026-11-04_18-36-48_channel_6.wav")

X1 = np.vstack((x1, x2, x3, x4,x5,x6))
X2 = np.vstack((x7, x8, x9, x10,x11,x12))

Fs = 48000
f_low = 20
f_high = 800

sos = signal.butter(4, [f_low, f_high],btype='bandpass', fs=Fs,output='sos')
X1_filtered = signal.sosfiltfilt(sos, X1, axis=1)
X2_filtered = signal.sosfiltfilt(sos, X2, axis=1)

ghat = estimate_mic_gains(X1, X2)
ghatfilt = estimate_mic_gains(X1_filtered, X2_filtered)

print("Relative gains:", ghat)
print("Relative gains (filtered):", ghatfilt)
# Filtered gains differ from non filtered gain which means a constant frequency model is insufficient


print("Relative gains [dB]:", 20 * np.log10(ghat))
D = np.diag(1/ghat)
