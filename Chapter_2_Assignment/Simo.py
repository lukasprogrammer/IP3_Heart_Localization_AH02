import numpy as np
import matplotlib.pyplot as plt
import scipy
from scipy import signal
from scipy.signal import find_peaks
from scipy.fft import fft, rfftfreq, rfft
from scipy.io import wavfile
import math
from scipy.signal import ShortTimeFFT
from pathlib import Path
import soundfile as sf 



v = 343; # m/s
F0 = 500 # Hz
M = 6 
snr = 10 
Q = 1 # how many sources we have
lam = v/F0
delta = 0.5; 
#d = lam * delta; # m

d = 0.10
Nw = 2048

theta = np.deg2rad(np.linspace(-90, 90, 721))


def alin(theta, M, d, v, F0):

    th = np.atleast_1d(theta)       
    tau = (d / v) * np.sin(th) 
    m = np.arange(M)

    Am =  np.exp(-1j*2 *np.pi *F0 * m[:, None] * tau[None, :])

    if np.ndim(theta) == 0:                   
        Am = Am[:, 0]    
    
    return Am

def spatialSpectrum(P, A0, theta, M, d, v, F0):
    
    for i, angle in enumerate(theta):
        A = alin(angle,M, d, v, F0)
        P[i] = np.abs(A.conj().T @ A0).item() ** 2

    return P


A0 = alin(0, M, d, v, F0)
P = np.zeros(len(theta))
Spectrum = spatialSpectrum(P, A0, theta, M, d, v, F0)

#plt.plot(theta, P)
#plt.xlabel("angle [deg]")
#plt.ylabel("spatial spectrum")
#plt.show()

#        --part 2 two sources --

def giveRx(SNR, theta0, M, d, v, F0):
    
    sigma_n = 10**(-SNR/20)
    
    A = alin(theta0, M, d, v, F0)
    A_H = A.conj().T
    R = A @ A_H                            
    Rn = np.eye(M,M)*sigma_n**2 
    Rx = R + Rn  

    return Rx

def matchedBeamFormer(pmbf, Rx, theta, M, d, v, F0):

    for i, angle in enumerate(theta):
        a = alin(angle, M, d, v, F0)
        pmbf[i] = np.real(a.conj().T @ Rx @ a)

    return pmbf


def MVDR(pmvdr, Rx, theta, M, d, v, F0):
    Rxinv = np.linalg.solve(Rx,np.eye(M))
    for i, angle in enumerate(theta):
        a = alin(angle, M, d, v, F0)
        
        pmvdr[i] = np.real(1/(a.conj().T @ Rxinv @ a))
    
    return pmvdr

def sourceDirection(Pmbf, theta, Q):
    peaks, _ = find_peaks(Pmbf)

    sourceIndices = peaks[np.argsort(Pmbf[peaks])[-Q:]] 
    return  sourceIndices


# calculating Rx

theta0 = np.deg2rad([0,15]) 
Rxx = giveRx(snr, theta0, M, d, v, F0)

# calculating pmbf

pmbf = np.zeros(len(theta))
#Pmbf  = matchedBeamFormer(pmbf, Rxx, theta, M, d, v, F0)

# calculating pmvdr

pmvdr = np.zeros(len(theta))
#Pmvdr = MVDR(pmvdr, Rxx, theta, M, d, v, F0)

# finding argument theta

'''
sourcePointsMbf = sourceDirection(Pmbf, theta, Q)
thetaDirMbf = np.sort(np.rad2deg(theta[sourcePointsMbf]))
print( thetaDirMbf)

# finding argument theta

sourcePointsMvdr = sourceDirection(Pmvdr, theta, Q)
thetaDirMvdr = np.sort(np.rad2deg(theta[sourcePointsMvdr]))
print( thetaDirMvdr)

plt.figure(figsize=(14, 4))

# bmf plot

plt.subplot(1, 2, 1)
plt.plot(np.rad2deg(theta), Pmbf)
plt.title("(a) matched beamformer")
plt.xlabel("angle [deg]")
plt.ylabel("spatial spectrum")
plt.grid()

# mvdr plot
plt.subplot(1, 2, 2)
plt.plot(np.rad2deg(theta), Pmvdr)
plt.title("mvdr")
plt.xlabel("angle [deg]")
plt.ylabel("spatial spectrum")
plt.grid()

plt.tight_layout()
plt.show()
'''


'''
folder = base / "recordings" / "2026-11-24_17-43-45_single_source"

files = [
    folder / f"recording_2026-11-24_17-43-45_channel_{i}.wav"
    for i in range(1, 7)
]


X = []

for f in files:
    Fs, x = wavfile.read(f)
    X.append(x)

X = np.array(X, dtype=float)
'''

base = Path(__file__).resolve().parent

folder = base / "recordings" / "2026-11-24_17-43-45_single_source"

files = [
    folder / f"recording_2026-11-24_17-43-45_channel_{i}.wav"
    for i in range(1, 7)
]

X = []

for f in files:
    x, Fs = sf.read(f) 
    if x.ndim > 1:   
        x = x[:, 0]          
    X.append(x)

X = np.array(X, dtype=float)

def narrowband_Rx(X, Fs, nperseg):

    SFT = ShortTimeFFT.from_window('hann', Fs, nperseg, noverlap=nperseg//2)
    Sx_all = SFT.stft(X)
    f_bins = SFT.f 
    M = Sx_all.shape[0]
    K = Sx_all.shape[1]                 
    L = Sx_all.shape[2]
      
    print(Sx_all.shape)  
    print(M,K,L)     
    
            
    Rx_all = np.zeros((K, M, M), dtype=complex)
    for k in range(K):
        Xk = Sx_all[:,k,:]    
        Rx_all[k] = Xk @ Xk.conj().T/L

    return f_bins, Rx_all

f_bins, Rx_all = narrowband_Rx(X, Fs, Nw)
# Figure 2: spatial spectrum versus frequency

Pmbf_freq = []
Pmvdr_freq = []
frequencies = []

for k in range(len(f_bins)):
    if 300 <= f_bins[k] <= 5000:

        pmbf_k = matchedBeamFormer(
            np.zeros(len(theta)), Rx_all[k],
            theta, M, d, v, f_bins[k]
        )

        pmvdr_k = MVDR(
            np.zeros(len(theta)), Rx_all[k],
            theta, M, d, v, f_bins[k]
        )

        Pmbf_freq.append(pmbf_k / np.max(pmbf_k))
        Pmvdr_freq.append(pmvdr_k / np.max(pmvdr_k))
        frequencies.append(f_bins[k])

Pmbf_freq = np.array(Pmbf_freq)
Pmvdr_freq = np.array(Pmvdr_freq)

plt.figure(figsize=(14, 5))

plt.subplot(1, 2, 1)
plt.pcolormesh(
    np.rad2deg(theta), frequencies,
    10*np.log10(np.maximum(Pmbf_freq, 1e-12)),
    shading="auto", vmin=-30, vmax=0
)
plt.axhline(v/(2*d), color="white", linestyle="--")
plt.axvline(60, color="red", linestyle="--")
plt.xlabel("Angle [deg]")
plt.ylabel("Frequency [Hz]")
plt.title("Matched beamformer")
plt.colorbar(label="Normalized spectrum [dB]")

plt.subplot(1, 2, 2)
plt.pcolormesh(
    np.rad2deg(theta), frequencies,
    10*np.log10(np.maximum(Pmvdr_freq, 1e-12)),
    shading="auto", vmin=-30, vmax=0
)
plt.axhline(v/(2*d), color="white", linestyle="--")
plt.axvline(60, color="red", linestyle="--")
plt.xlabel("Angle [deg]")
plt.ylabel("Frequency [Hz]")
plt.title("MVDR")
plt.colorbar(label="Normalized spectrum [dB]")

plt.tight_layout()
plt.show()

k = np.argmin(np.abs(f_bins - 2000))
Fk = f_bins[k]


Pmbf  = matchedBeamFormer(pmbf, Rx_all[k], theta, M, d, v, Fk)
Pmvdr = MVDR(pmvdr, Rx_all[k], theta, M, d, v, Fk)

print("bin", round(Fk), "Hz -> mbf:", np.rad2deg(theta[np.argmax(Pmbf)]),
      " mvdr:", np.rad2deg(theta[np.argmax(Pmvdr)]))

plt.figure(figsize=(14, 4))
plt.subplot(1, 2, 1)
plt.plot(np.rad2deg(theta), Pmbf)
plt.title("matched beamformer, " + str(round(Fk)) + " Hz")
plt.xlabel("angle [deg]")
plt.ylabel("spatial spectrum")
plt.grid()

plt.subplot(1, 2, 2)
plt.plot(np.rad2deg(theta), Pmvdr)
plt.title("mvdr, " + str(round(Fk)) + " Hz")
plt.xlabel("angle [deg]")
plt.ylabel("spatial spectrum")
plt.grid()
plt.tight_layout()
plt.show()


def bandAverage(Rx_all, f_bins, F1, F2, method):

    P = np.zeros(len(theta))
    count = 0

    for k in range(len(f_bins)):
        if f_bins[k] >= F1 and f_bins[k] <= F2:
            p = np.zeros(len(theta))
            if method == "mbf":
                p = matchedBeamFormer(p, Rx_all[k], theta, M, d, v, f_bins[k])
            else:
                p = MVDR(p, Rx_all[k], theta, M, d, v, f_bins[k])
            P = P + p
            count = count + 1

    return P / count

# Single-source band-averaged spatial spectra

plt.figure(figsize=(14, 4))

for i, F2_single in enumerate([1600, 5000]):

    Pmbf_single = bandAverage(
        Rx_all, f_bins, 300, F2_single, "mbf"
    )

    Pmvdr_single = bandAverage(
        Rx_all, f_bins, 300, F2_single, "mvdr"
    )

    plt.subplot(1, 2, i + 1)

    plt.plot(np.rad2deg(theta),
             10*np.log10(Pmbf_single / np.max(Pmbf_single)),
             label="MBF")

    plt.plot(np.rad2deg(theta),
             10*np.log10(Pmvdr_single / np.max(Pmvdr_single)),
             label="MVDR")

    plt.axvline(60, color="k", linestyle="--",
                label="True source direction")

    plt.title("Band averaging 300-" + str(F2_single) + " Hz")
    plt.xlabel("Angle [deg]")
    plt.ylabel("Normalized spatial spectrum [dB]")
    plt.legend()
    plt.grid()

plt.tight_layout()
plt.show()

F1 = 300
F2 = 5000      # below v/(2d) = 1715 Hz, so no spatial aliasing
# Figure 3: band averaging for all angles

recordings = {
    -60: "mono60deg",
    -40: "mono40deg",
    -20: "mono20deg",
      0: "mono0deg",
     20: "mono20degleft",
     40: "mono40degleft",
     60: "mono60degleft"
}
 

true_angles = []
mbf_angles = []
mvdr_angles = []

for angle, folder_name in recordings.items():

    folder = base / "recordings all degrees" / folder_name
    files = sorted(folder.glob("*.wav"))

    if len(files) != M:
        raise ValueError(f"{folder_name}: expected {M} WAV files, found {len(files)}")

    X_angle = []

    for f in files:
        x, Fs_angle = sf.read(f)

        if x.ndim > 1:
            x = x[:, 0]

        X_angle.append(x)

    X_angle = np.array(X_angle, dtype=float)

    f_angle, Rx_angle = narrowband_Rx(X_angle, Fs_angle, Nw)

    Pmbf_angle = bandAverage(Rx_angle, f_angle, F1, F2, "mbf")
    Pmvdr_angle = bandAverage(Rx_angle, f_angle, F1, F2, "mvdr")

    mbf_est = np.rad2deg(theta[np.argmax(Pmbf_angle)])
    mvdr_est = np.rad2deg(theta[np.argmax(Pmvdr_angle)])

    true_angles.append(angle)
    mbf_angles.append(mbf_est)
    mvdr_angles.append(mvdr_est)

    print("True angle:", angle,
          "MBF:", round(mbf_est, 2),
          "MVDR:", round(mvdr_est, 2))

plt.figure(figsize=(8, 6))

plt.plot(true_angles, true_angles, "k--", label="Ideal")
plt.plot(true_angles, mbf_angles, "o-", label="MBF")
plt.plot(true_angles, mvdr_angles, "s-", label="MVDR")

plt.xlabel("True angle [deg]")
plt.ylabel("Estimated angle [deg]")
plt.title("Band averaging 300-5000 Hz")
plt.xticks(true_angles)
plt.legend()
plt.grid()
plt.tight_layout()
plt.show()

# Figure 5: two-source band averaging

folder = base / "stereo0degree"

files = [
    folder / f"recording_2026-11-26_06-25-33_channel_{i}.wav"
    for i in range(1, 7)
]

X_stereo = []

for f in files:
    x, Fs_stereo = sf.read(f)

    if x.ndim > 1:
        x = x[:, 0]

    X_stereo.append(x)

X_stereo = np.array(X_stereo, dtype=float)

f_stereo, Rx_stereo = narrowband_Rx(X_stereo, Fs_stereo, Nw)

plt.figure(figsize=(14, 4))

for i, F2_stereo in enumerate([1600, 5000]):

    Pmbf_stereo = bandAverage(
        Rx_stereo, f_stereo, 300, F2_stereo, "mbf"
    )

    Pmvdr_stereo = bandAverage(
        Rx_stereo, f_stereo, 300, F2_stereo, "mvdr"
    )

    plt.subplot(1, 2, i + 1)

    plt.plot(np.rad2deg(theta),
             10*np.log10(Pmbf_stereo / np.max(Pmbf_stereo)),
             label="MBF")

    plt.plot(np.rad2deg(theta),
             10*np.log10(Pmvdr_stereo / np.max(Pmvdr_stereo)),
             label="MVDR")

    plt.axvline(0, color="k", linestyle="--",
                label="True source directions")

    plt.axvline(7.13, color="k", linestyle="--")

    plt.title("Band averaging 300-" + str(F2_stereo) + " Hz")
    plt.xlabel("Angle [deg]")
    plt.ylabel("Normalized spatial spectrum [dB]")
    plt.legend()
    plt.grid()

plt.tight_layout()
plt.show()

Pmbf_band = bandAverage(Rx_all, f_bins, F1, F2, "mbf")
Pmvdr_band = bandAverage(Rx_all, f_bins, F1, F2, "mvdr")

print("band", F1, "-", F2, "Hz -> mbf:", np.rad2deg(theta[np.argmax(Pmbf_band)]),
      " mvdr:", np.rad2deg(theta[np.argmax(Pmvdr_band)]))
'''
plt.figure(figsize=(14, 4))
plt.subplot(1, 2, 1)
plt.plot(np.rad2deg(theta), Pmbf_band)
plt.title("matched beamformer, band " + str(F1) + "-" + str(F2) + " Hz")
plt.xlabel("angle [deg]")
plt.ylabel("spatial spectrum")
plt.grid()

plt.subplot(1, 2, 2)
plt.plot(np.rad2deg(theta), Pmvdr_band)
plt.title("mvdr, band " + str(F1) + "-" + str(F2) + " Hz")
plt.xlabel("angle [deg]")
plt.ylabel("spatial spectrum")
plt.grid()
plt.tight_layout()
plt.show()
'''

def generate_source(N):
   return (np.random.randn(N) + 1j*np.random.randn(N))/ np.sqrt(2)


#Calculating The Data Model X = AS
def datamodel(M, N, theta0):
    A = alin(theta0, M, d, v, F0)
    S = generate_source(3)
    return A @ S


#plotting singular values
theta0 = np.deg2rad([0,15,30])
#X = datamodel(6, Fs*10)
U, sigma, Vh = np.linalg.svd(X, full_matrices=False)
V = Vh.conj().T

rank = np.sum(sigma > 1e-10)
'''
print("Singular values:", sigma)
print("Rank:", rank)

plt.figure(figsize=(14, 4))
plt.plot()

plt.stem(np.arange(len(sigma)), sigma)
plt.xlabel("Singular value index")
plt.ylabel("Singular value")
plt.title("Singular values of X")
plt.grid()
plt.show()
'''


def music(pmusic, Q, Rx, theta, M, d, v, F0):

    U = np.linalg.svd(Rx, full_matrices=False)[0]
    Us = U[:, :Q]   
    Un = U[:, Q:] 

    for i, angle in enumerate(theta):
        a = alin(angle, M, d, v, F0)
        pmusic[i] = np.real(1/(a.conj().T @ Un @ Un.conj().T @ a))
    
    return pmusic


def musicBand(Rx_all, f_bins, F1, F2, Q):

    P = np.zeros(len(theta))
    count = 0

    for k in range(len(f_bins)):
        if f_bins[k] >= F1 and f_bins[k] <= F2:
            p = np.zeros(len(theta))
            p = music(p, Q, Rx_all[k], theta, M, d, v, f_bins[k])
            P = P + p / np.max(p)      # MUSIC peak height varies a lot per bin
            count = count + 1

    return P / count

pmusic = np.zeros((len(theta)))
Pmusic = music(pmusic, Q, Rx_all[k], theta, M, d, v, Fk)

Pmusic_band = musicBand(Rx_all, f_bins, F1, F2, Q)

print("bin", round(Fk), "Hz -> music:", np.rad2deg(theta[np.argmax(Pmusic)]))
print("band", F1, "-", F2, "Hz -> music:", np.rad2deg(theta[np.argmax(Pmusic_band)]))

plt.figure(figsize=(14, 4))

plt.subplot(1, 2, 1)
plt.plot(np.rad2deg(theta), 10*np.log10(Pmusic / np.max(Pmusic)))
plt.axvline(60, color="k", linestyle="--")
plt.title("MUSIC, " + str(round(Fk)) + " Hz")
plt.xlabel("angle [deg]")
plt.ylabel("spatial spectrum [dB]")
plt.grid()

plt.subplot(1, 2, 2)
plt.plot(np.rad2deg(theta), 10*np.log10(Pmbf_band / np.max(Pmbf_band)), label="matched BF")
plt.plot(np.rad2deg(theta), 10*np.log10(Pmvdr_band / np.max(Pmvdr_band)), label="MVDR")
plt.plot(np.rad2deg(theta), 10*np.log10(Pmusic_band / np.max(Pmusic_band)), label="MUSIC")
plt.axvline(60, color="k", linestyle="--", label="true angle")
plt.title("band " + str(F1) + "-" + str(F2) + " Hz")
plt.xlabel("angle [deg]")
plt.ylabel("spatial spectrum [dB]")
plt.legend()
plt.grid()

plt.tight_layout()
plt.show()