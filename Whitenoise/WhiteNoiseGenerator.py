import numpy as np
import matplotlib.pyplot as plt
import scipy.io.wavfile as sci

Fs = 48000
N = Fs * 10

uwn = np.random.randn(int(N))
uwn /= np.sqrt(np.mean(uwn**2))
uwn *= 0.1

# uwn1 = np.zeros(N) * 0.1

uwn1 = np.random.randn(int(N))
uwn1 /= np.sqrt(np.mean(uwn1**2))
uwn1 *= 0.1


scaleduwn = np.int16(uwn / np.max(np.abs(uwn)) * 32767)
scaleduwn1 = np.int16(uwn1 / np.max(np.abs(uwn1)) * 32767)

result = np.column_stack((scaleduwn1, scaleduwn))
sci.write('Whitenoise/Calibration/StereoRec.wav', Fs, result)
# samplerate, data = sci.read('Module_1/Recordings/UwnMono.wav')

# print(data.shape)

# gwn = np.random.normal(0, 1, N)
# scaledgwn = np.int16(gwn / np.max(np.abs(gwn)) * 32767)
# sci.write('Module_1/Recordings/Gwn2.wav', Fs, scaledgwn)

# plt.figure(figsize=(12, 6))

# plt.subplot(2, 1, 1)
# plt.plot(gwn)
# plt.title('White Noise (Uniformly Distributed)')
# plt.xlabel('Sample')
# plt.ylabel('Amplitude')

# plt.show()