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
    if x.ndim == 2:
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

F1 = 300
F2 = 1600       # below v/(2d) = 1715 Hz, so no spatial aliasing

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
    Q = len(theta0)
    A = alin(theta0, M, d, v, F0)
    S = np.array([generate_source(N) for _ in range(Q)])
    return A @ S


#plotting singular values
theta0 = np.deg2rad([0,15,30])
X = datamodel(6, Fs*10, theta0)
U, sigma, Vh = np.linalg.svd(X, full_matrices=False)
V = Vh.conj().T

rank = np.sum(sigma > 1e-10)

print("Singular values:", sigma)
print("Rank:", rank)

plt.figure(figsize=(14, 4))
plt.plot()

plt.stem(np.arange(len(sigma)), sigma)
plt.xlabel("Singular value index")
plt.ylabel("Singular value")
plt.title("Singular values of X for three sources")
plt.grid()
plt.show()



def music(pmusic, Q, Rx, theta, M, d, v, F0):

    U = np.linalg.svd(Rx, full_matrices=False)[0]
    Us = U[:, :Q]   
    Un = U[:, Q:] 

    for i, angle in enumerate(theta):
        a = alin(angle, M, d, v, F0)
        pmusic[i] = np.real(1/(a.conj().T @ Un @ Un.conj().T @ a))
    
    return pmusic
# Figure 7.2 MUSIC simulation

M_sim = 7
Q_sim = 2
theta0_sim = np.deg2rad([0, 15])
d_sim = lam * delta
N_sim = 10

# Ideal covariance matrix (infinite samples)

Rx_sim = giveRx(snr, theta0_sim, M_sim, d_sim, v, F0)

pmusic_sim = np.zeros(len(theta))

Pmusic_sim = music(pmusic_sim, Q_sim, Rx_sim,
                   theta, M_sim, d_sim, v, F0)


# Estimated covariance matrix (N = 10)

A_sim = alin(theta0_sim, M_sim, d_sim, v, F0)

S_sim = np.array([generate_source(N_sim)
                  for _ in range(Q_sim)])

sigma_n = 10**(-snr/20)

noise = sigma_n * np.array([generate_source(N_sim)
                           for _ in range(M_sim)])

X_sim = A_sim @ S_sim + noise

Rx_sim_N = X_sim @ X_sim.conj().T / N_sim

pmusic_sim_N = np.zeros(len(theta))

Pmusic_sim_N = music(pmusic_sim_N, Q_sim, Rx_sim_N,
                     theta, M_sim, d_sim, v, F0)


# Plotting Figure 7.2

plt.figure(figsize=(14, 4))

plt.subplot(1, 2, 1)
plt.plot(np.rad2deg(theta), Pmusic_sim)
plt.title("MUSIC spectrum, infinite samples")
plt.xlabel("angle [deg]")
plt.ylabel("MUSIC pseudo-spectrum")
plt.grid()

plt.subplot(1, 2, 2)
plt.plot(np.rad2deg(theta), 20*np.log10(Pmusic_sim_N))
plt.title("MUSIC spectrum, N = 10")
plt.xlabel("angle [deg]")
plt.ylabel("MUSIC pseudo-spectrum [dB]")
plt.grid()

plt.tight_layout()
plt.show()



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

# Figure 9 - MUSIC single-source measurements

folders = {
    -60: "mono60deg",
    -40: "mono40deg",
    -20: "mono20deg",
      0: "mono0deg",
     20: "mono20degleft",
     40: "mono40degleft",
     60: "mono60degleft"
}

true_angles = list(folders.keys())

plt.figure(figsize=(14, 5))

for j, F2_test in enumerate([1600, 5000]):

    angles_mbf = []
    angles_mvdr = []
    angles_music = []

    for true_angle, folder_name in folders.items():

        folder = base / "recordings all degrees" / folder_name

        files = sorted(folder.glob("*.wav"))

        X = []

        for f in files:
            x, Fs = sf.read(f)

            if x.ndim == 2:
                x = x[:, 0]

            X.append(x)

        X = np.array(X, dtype=float)

        if X.shape[0] != M:
            raise ValueError(f"Expected {M} channels in {folder}")

        f_bins, Rx_all = narrowband_Rx(X, Fs, Nw)

        Pmbf_test = bandAverage(Rx_all, f_bins, 300, F2_test, "mbf")

        Pmvdr_test = bandAverage(Rx_all, f_bins, 300, F2_test, "mvdr")

        Pmusic_test = musicBand(Rx_all, f_bins, 300, F2_test, 1)

        angle_mbf = np.rad2deg(theta[np.argmax(Pmbf_test)])
        angle_mvdr = np.rad2deg(theta[np.argmax(Pmvdr_test)])
        angle_music = np.rad2deg(theta[np.argmax(Pmusic_test)])

        angles_mbf.append(angle_mbf)
        angles_mvdr.append(angle_mvdr)
        angles_music.append(angle_music)

        print("Band:", 300, "-", F2_test, "Hz",
              "True:", true_angle,
              "MBF:", angle_mbf,
              "MVDR:", angle_mvdr,
              "MUSIC:", angle_music)

    plt.subplot(1, 2, j+1)

    plt.plot(true_angles, true_angles, "k--", label="Ideal")
    plt.plot(true_angles, angles_mbf, "o-", label="MBF")
    plt.plot(true_angles, angles_mvdr, "s-", label="MVDR")
    plt.plot(true_angles, angles_music, "^-", label="MUSIC")

    plt.title("Single source, 300-" + str(F2_test) + " Hz")
    plt.xlabel("True angle [deg]")
    plt.ylabel("Estimated angle [deg]")
    plt.xticks(true_angles)
    plt.legend()
    plt.grid()

plt.tight_layout()
plt.show()

# Figure 10 - MUSIC two-source measurements

folder = base / "stereo0degree"

files = [
    folder / f"recording_2026-11-26_06-25-33_channel_{i}.wav"
    for i in range(1, 7)
]

X = []

for f in files:
    x, Fs = sf.read(f)

    if x.ndim == 2:
        x = x[:, 0]

    X.append(x)

X = np.array(X, dtype=float)

f_bins, Rx_all = narrowband_Rx(X, Fs, Nw)

Q_two = 2

plt.figure(figsize=(14, 5))

for j, F2_test in enumerate([1600, 5000]):

    Pmbf_two = bandAverage(Rx_all, f_bins, 300, F2_test, "mbf")

    Pmvdr_two = bandAverage(Rx_all, f_bins, 300, F2_test, "mvdr")

    Pmusic_two = musicBand(Rx_all, f_bins, 300, F2_test, Q_two)

    # Estimated source directions

    peaks_mbf = sourceDirection(Pmbf_two, theta, Q_two)
    peaks_mvdr = sourceDirection(Pmvdr_two, theta, Q_two)
    peaks_music = sourceDirection(Pmusic_two, theta, Q_two)

    print("Band 300-", F2_test, "Hz")

    print("MBF:", np.sort(np.rad2deg(theta[peaks_mbf])))
    print("MVDR:", np.sort(np.rad2deg(theta[peaks_mvdr])))
    print("MUSIC:", np.sort(np.rad2deg(theta[peaks_music])))

    # Plotting

    plt.subplot(1, 2, j+1)

    plt.plot(np.rad2deg(theta),
             10*np.log10(Pmbf_two / np.max(Pmbf_two)),
             label="MBF")

    plt.plot(np.rad2deg(theta),
             10*np.log10(Pmvdr_two / np.max(Pmvdr_two)),
             label="MVDR")

    plt.plot(np.rad2deg(theta),
             10*np.log10(Pmusic_two / np.max(Pmusic_two)),
             label="MUSIC")

    plt.axvline(0, color="k", linestyle="--",
                label="True source angles")

    plt.axvline(np.rad2deg(np.arctan(1/8)),
                color="k", linestyle="--")

    plt.title("Two sources, 300-" + str(F2_test) + " Hz")
    plt.xlabel("Angle [deg]")
    plt.ylabel("Normalized spectrum [dB]")
    plt.legend()
    plt.grid()

plt.tight_layout()
plt.show()


# Figure 11 - Two-source frequency-angle heatmaps

selected_bins = np.where((f_bins >= 300) &
                         (f_bins <= 5000))[0]

H_mbf = np.zeros((len(selected_bins), len(theta)))
H_mvdr = np.zeros((len(selected_bins), len(theta)))
H_music = np.zeros((len(selected_bins), len(theta)))

for i, k in enumerate(selected_bins):

    Fk = f_bins[k]

    pmbf = matchedBeamFormer(np.zeros(len(theta)),
                            Rx_all[k], theta, M, d, v, Fk)

    pmvdr = MVDR(np.zeros(len(theta)),
                 Rx_all[k], theta, M, d, v, Fk)

    pmusic = music(np.zeros(len(theta)), 2,
                   Rx_all[k], theta, M, d, v, Fk)

    H_mbf[i] = 10*np.log10(pmbf / np.max(pmbf))

    H_mvdr[i] = 10*np.log10(pmvdr / np.max(pmvdr))

    H_music[i] = 10*np.log10(pmusic / np.max(pmusic))


# Plotting heatmaps

plt.figure(figsize=(18, 5))

for j, (H, name) in enumerate([
    (H_mbf, "MBF"),
    (H_mvdr, "MVDR"),
    (H_music, "MUSIC")
]):

    plt.subplot(1, 3, j+1)

    plt.imshow(
        H,
        extent=[-90, 90,
                f_bins[selected_bins[0]],
                f_bins[selected_bins[-1]]],
        origin="lower",
        aspect="auto",
        cmap="viridis",
        vmin=-15,
        vmax=0
    )

    plt.axhline(v/(2*d), color="white",
                linestyle="--", label="Aliasing limit")

    plt.axvline(0, color="red", linestyle="--")

    plt.axvline(np.rad2deg(np.arctan(1/8)),
                color="red", linestyle="--")

    plt.title(name + " - Two sources")
    plt.xlabel("Angle [deg]")
    plt.ylabel("Frequency [Hz]")
    plt.colorbar(label="Normalized spectrum [dB]")

plt.tight_layout()
plt.show()