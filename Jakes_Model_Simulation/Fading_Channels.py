import numpy as np

def generate_jakes_channel(S, Nr, Nt, L, fd_Tsym, M=16, pdp=None):
    #time-varying frequency-selective MIMO channel of shape (S, Nr, Nt, L)
    #using Jakes' Sum of sinusoids model.

    if pdp is None: #by default Uniform PDP
        pdp = np.full(L, 1.0 / L)  #shape (L)

    #symbol indices: (S, 1, 1, 1, 1)
    s = np.arange(S)[:, None, None, None, None]

    #  Random angles and initial phases per (r, t, l, m): shape (1, Nr, Nt, L, M)
    theta = np.random.uniform(0, 2 * np.pi, size=(1, Nr, Nt, L, M))
    phi = np.random.uniform(0, 2 * np.pi, size=(1, Nr, Nt, L, M))

    # Phase term: shape (S, Nr, Nt, L, M)
    phase = 2 * np.pi * fd_Tsym * s * np.cos(theta) + phi

    # Sum over M sinusoids (axis=-1) and normalize by sqrt(M)
    h_unscaled = np.sum(np.exp(1j * phase), axis=-1) / np.sqrt(M) #shape: (S, Nr, Nt, L)

    # Scale each channel tap by sqrt(P_l)
    sqrt_pdp = np.sqrt(pdp)[None, None, None, :]  # shape (1, 1, 1, L)
    h = sqrt_pdp * h_unscaled
    return h

def get_fd_Tsym(v_kmh,fc,sym_len,Ts=1):
    #by default single symbol duration=1 (symbol level simulation)
    c = 3e8
    v_ms = v_kmh / 3.6
    fd = (v_ms * fc) / c          # Maximum Doppler frequency (Hz)
    T_sym = sym_len * Ts
    return fd*T_sym

def time_varying_frequency_selective_fading(ofdm_tx_samples_2d,Nr,L,N,Lc,Ts=1,No,v_kmh,fc,M=16,pdp=None):
    #Applies a symbol-level time-varying, frequency-selective MIMO channel
    #using Jakes sum of complex exp.
    Nt, total_samples = ofdm_tx_samples_2d.shape
    sym_len = N + Lc    #ofdm symbol length
    assert total_samples % sym_len == 0, "Total samples must be divisible by (N + L_cp)"
    S = total_samples // sym_len  # Number of OFDM symbols

    #1 Reshape TX stream: (Nt, S * (N + L_cp)) -> (S, Nt, N + L_cp)
    X = ofdm_tx_samples_2d.reshape(Nt, S, sym_len).transpose(1, 0, 2)

    #2 Generate time-varying channel h of shape (S, Nr, Nt, L) via Jakes' model
    if pdp is None:
        pdp = np.full(L, 1.0 / L)  # Uniform PDP, total power = 1

    
    fd_Tsym=get_fd_Tsym(v_kmh,fc,sym_len, Ts)
    h=generate_jakes_channel(S, Nr, Nt, L, fd_Tsym, M)   #shape S,Nr,Nt,L

    #For Convolution over last axis we shift to fft domain
    #3 Vectorized linear convolution per (s, r, t) via FFT
    # Pad to (sym_len + L - 1) to avoid circular wrap-around
    N_fft = sym_len + L - 1
    X_f = np.fft.fft(X, n=N_fft, axis=-1)      # (S, Nt, N_fft)
    H_f = np.fft.fft(h, n=N_fft, axis=-1)      # (S, Nr, Nt, N_fft)

    # Multiply and sum over transmit antennas Nt (axis=2) -> (S, Nr, N_fft)
    Y_f = np.sum(H_f * X_f[:, None, :, :], axis=2)
    y_full = np.fft.ifft(Y_f, n=N_fft, axis=-1)  # (S, Nr, sym_len + L - 1)

    #Slice (N + Lc) samples per OFDM symbol -> (S, Nr, N + Lc)
    y_sliced = y_full[:, :, :sym_len]

    #reshape back (Nr, S * (N + Lc))
    y_clean = y_sliced.transpose(1, 0, 2).reshape(Nr, total_samples)

    #complex AWGN
    noise_std = np.sqrt(No/2)
    noise = noise_std * (np.random.randn(Nr, total_samples) + 1j * np.random.randn(Nr, total_samples))
    y = y_clean + noise
    return y, h   #shape (Nr, S * (N + Lc)) and S,Nr,Nt,L