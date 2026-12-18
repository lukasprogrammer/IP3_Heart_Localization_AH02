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
from matplotlib.widgets import Slider, CheckButtons


# TEST VALUES
mic_positions = np.array([
    [-0.05,  0.05, 0],
    [ 0.00,  0.05, 0],
    [ 0.05,  0.05, 0],
    [-0.05,  0.00, 0],
    [ 0.00,  0.00, 0],
    [ 0.05,  0.00, 0],
    [-0.05, -0.05, 0],
    [ 0.00, -0.05, 0],
    [ 0.05, -0.05, 0]
])

M = len(mic_positions)

source_positions = np.array([[0, 0.02, 0.15]])

Q = len(source_positions)

f0 = 200
v = 100
N = 10000

S = np.random.randn(Q, N)

x_values = np.linspace(-0.10, 0.10, 41)
y_values = np.linspace(-0.10, 0.10, 41)
z_values = np.linspace(0.02, 0.18, 33)

xx, yy, zz = np.meshgrid(
    x_values,
    y_values,
    z_values,
    indexing="ij"
)

xyz_points = np.column_stack((
    xx.ravel(),
    yy.ravel(),
    zz.ravel()
))

# END TEST VALUES

def a_z(s_position, mic_positions, M, v, F0):

    r = np.linalg.norm(s_position - mic_positions, axis=1)
    tau = r/v
    a = (1 / r) * np.exp(-1j * 2 * np.pi * F0 * tau)
    a /= np.linalg.norm(a)

    return a

def data_model(source_positions, mic_positions, M, v, f0):
    A = np.zeros((M,Q), dtype=complex)
    for q in range(Q):
        A[:, q] = a_z(source_positions[q],mic_positions,M, v, f0)

    noise = 0.01 * (np.random.randn(M, N)+ 1j * np.random.randn(M, N)) / np.sqrt(2)
    X = A @ S + noise
    Rx = (X @ X.conj().T) / N
    return Rx

# Algorithm functions
def matchedBeamFormer(Rx, mic_positions, xyz_points, M, v, F0):
    P = np.zeros(len(xyz_points))
    for i, position in enumerate(xyz_points):
        a = a_z(position, mic_positions, M,v, F0)
        P[i] = np.real(a.conj().T @ Rx @ a)

    return P

def MVDR(xyz_points, mic_positions, Rx, M, v, F0):
    Rxinv = np.linalg.inv(Rx)
    P = np.zeros(len(xyz_points))
    for i, position in enumerate(xyz_points):
        a = a_z( position, mic_positions, M, v, F0)
        
        P[i] = 1/np.real((a.conj().T @ Rxinv @ a))
    
    return P

def music(xyz_points, mic_positions, Q, Rx, M, v, F0):

    P = np.zeros(len(xyz_points))
    eigenvalues, eigenvectors = np.linalg.eigh(Rx)

    Un = eigenvectors[:, :M-Q]


    for i, position in enumerate(xyz_points):
        a = a_z(position, mic_positions, M, v, F0)
        P[i] = np.real(1/(a.conj().T @ Un @ Un.conj().T @ a))
    
    return P

# TESTING FUNCTIONS

Rx = data_model(source_positions, mic_positions, M, v, f0)

P_mf = matchedBeamFormer(Rx, mic_positions, xyz_points, M, v, f0)

P_mvdr = MVDR(xyz_points, mic_positions, Rx, M, v, f0)

P_music = music(xyz_points, mic_positions, Q, Rx, M, v, f0)

est_mf = xyz_points[np.argmax(P_mf)]
est_mvdr = xyz_points[np.argmax(P_mvdr)]
est_music = xyz_points[np.argmax(P_music)]

# RESULTS

print("True position:", source_positions[0])
print("Matched Filter:", est_mf)
print("MVDR:", est_mvdr)
print("MUSIC:", est_music)

# PLOTS

P_3D = P_music.reshape(len(x_values), len(y_values), len(z_values))



# Reshape spectra into 3D matrices
P_music_3D = P_music.reshape(xx.shape)
P_mvdr_3D = P_mvdr.reshape(xx.shape)

spectra = {
    "MUSIC": P_music_3D,
    "MVDR": P_mvdr_3D
}

current_algorithm = "MUSIC"

# Starting depth index (10 cm)
initial_depth = np.argmin(
    np.abs(z_values - 0.10)
)

# Create figure
fig, ax = plt.subplots(figsize=(10, 8))

plt.subplots_adjust(
    left=0.15,
    right=0.80,
    bottom=0.22
)


# Convert spectrum to dB
def get_slice(algorithm, depth_index):

    P = spectra[algorithm][:, :, depth_index]

    P = np.maximum(P, 1e-15)

    # Normalize each individual slice
    P_dB = 10 * np.log10(P / P.max())

    return P_dB.T


# Initial heatmap
im = ax.imshow(
    get_slice(current_algorithm, initial_depth),
    extent=[
        x_values[0] * 100,
        x_values[-1] * 100,
        y_values[0] * 100,
        y_values[-1] * 100
    ],
    origin="lower",
    cmap="turbo",
    vmin=-40,
    vmax=0,
    aspect="equal",
    interpolation="bilinear"
)

# Colorbar
cbar = fig.colorbar(im, ax=ax)
cbar.set_label("Normalized spectrum (dB)")

# Axis labels
ax.set_xlabel("X (cm)")
ax.set_ylabel("Y (cm)")
ax.set_title("MUSIC - Depth: 10 cm")

ax.grid(alpha=0.2)


# Microphone positions
ax.scatter(
    mic_positions[:, 0] * 100,
    mic_positions[:, 1] * 100,
    facecolors="none",
    edgecolors="white",
    s=50,
    label="Microphones"
)


# True source position
ax.scatter(
    source_positions[:, 0] * 100,
    source_positions[:, 1] * 100,
    color="red",
    marker="x",
    s=120,
    label="True source (XY projection)"
)


# Estimated peak marker
peak_marker, = ax.plot(
    [], [],
    marker="o",
    markerfacecolor="none",
    markeredgecolor="lime",
    markersize=12,
    markeredgewidth=2,
    linestyle="none",
    label="Estimated peak"
)

ax.legend(loc="upper right")


# Depth slider
slider_ax = fig.add_axes(
    [0.20, 0.10, 0.55, 0.035]
)

depth_slider = Slider(
    ax=slider_ax,
    label="Depth (cm)",
    valmin=z_values[0] * 100,
    valmax=z_values[-1] * 100,
    valinit=z_values[initial_depth] * 100,
    valstep=z_values * 100
)


# Algorithm checkboxes
checkbox_ax = fig.add_axes(
    [0.83, 0.65, 0.15, 0.13]
)

algorithm_check = CheckButtons(
    checkbox_ax,
    ["MUSIC", "MVDR"],
    [True, False]
)


# Update heatmap
def update(val=None):

    depth = depth_slider.val / 100

    k = np.argmin(
        np.abs(z_values - depth)
    )

    P = spectra[current_algorithm][:, :, k]

    # Update heatmap
    im.set_data(
        get_slice(current_algorithm, k)
    )

    # Find strongest point in current slice
    ix, iy = np.unravel_index(
        np.argmax(P),
        P.shape
    )

    peak_x = x_values[ix] * 100
    peak_y = y_values[iy] * 100

    peak_marker.set_data(
        [peak_x], [peak_y]
    )

    # Update title
    ax.set_title(
        f"{current_algorithm} | "
        f"Depth: {z_values[k]*100:.1f} cm\n"
        f"Peak: ({peak_x:.1f}, {peak_y:.1f}) cm"
    )

    fig.canvas.draw_idle()


# Switch algorithm
def change_algorithm(label):

    global current_algorithm

    current_algorithm = label

    labels = ["MUSIC", "MVDR"]
    states = algorithm_check.get_status()

    # Temporarily disable callbacks
    algorithm_check.eventson = False

    # Ensure only one algorithm is selected
    for i, name in enumerate(labels):

        desired_state = name == label

        if states[i] != desired_state:
            algorithm_check.set_active(i)

    algorithm_check.eventson = True

    update()


# Connect widgets
depth_slider.on_changed(update)
algorithm_check.on_clicked(change_algorithm)

# Initialize peak marker
update()

plt.show()










