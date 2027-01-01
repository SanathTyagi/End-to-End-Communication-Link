import numpy as np
from OFDM_modules import tx_symbol_generation,OFDM_Tx,frequency_selective_fading
from QAM import QAM_map, Nearest_Neighbour, QAM_table
from MIMO_Receivers import ZF_Receiver_MIMO, MMSE_Receiver_MIMO
from scipy.integrate import quad
from scipy.special import erfc
import math
from scipy.linalg import hadamard
from Fading_Channels import get_fd_Tsym

def LS_estimator(tx_pilot, y_pilot):
    #Args:
    #tx_pilot = num_blocks x Nt x Np
    #y_pilot  = num_blocks x Nr x Np
    #Output: H_hat = num_blocks x Nr x Nt
    Y_p=y_pilot
    X_p = tx_pilot
    X_p_hermitian = np.swapaxes(X_p.conj(), 1, 2)  # (num_blocks, Np, Nt)
    H_hat = (Y_p @ X_p_hermitian) @ (np.linalg.inv(X_p @ X_p_hermitian))
    return H_hat

def DFT_channel_estimator(H_ls, L_cp):
     #shape H_ls B,N,Nr,Nt FFT/IFFT is performed over N that is axis=1
     N = H_ls.shape[1]
     #perform idft over default scaling and axis=1
     h_ls = np.fft.ifft(H_ls, axis=1)
     # Truncate L_cp taps , by default ideal case L_cp=L exactly (best case scene)
     h_DFT = h_ls[:, :L_cp, :, :]
     # Zero-pad back to length N and fft with same scaling and axis=1.
     H_DFT = np.fft.fft(h_DFT, n=N, axis=1)
     return H_DFT  #shape B,N,Nr,Nt






#Stage 1 Symbol Mapping and No computation
def data_tx_symbol_generation(total_bits,N,Nt,Es, SNR_dB, M=None, modulation_type = "BPSK" ):
    if modulation_type == "QAM":
        # bits per symbol
        k=int(np.log2(M))
        # bits per I/Q phase
        m=k//2
        # reshaping tx bits
        tx_bits_1d = np.random.choice([0,1],size=total_bits)
        tx_bits_2d=np.reshape(tx_bits_1d,(-1,k))

        # amplitude level
        A=np.sqrt(3*Es/(2*(M-1)))
        # transmitted symbols
        tx_symbols = QAM_map(tx_bits_2d, M,A)
        data_tx_symbol = tx_symbols.reshape(-1,N,Nt)
        #No computation
        Eb = Es/k
        SNR_linear=10**(SNR_dB/10)
        No=Eb/SNR_linear

    elif modulation_type == "BPSK":
        tx_symbols = np.sqrt(Es) * (1 - (2 * tx_bits_1d))   #doesnt require M.
        tx_bits_1d = np.random.choice([0,1],size=total_bits)
        data_tx_symbol = tx_symbols.reshape(N,Nt)
        #No computation
        SNR_linear=10**(SNR_dB/10)
        No=Es/SNR_linear

    return data_tx_symbol, No


def build_jakes_tx_frame(S, N, Nt, pilot_idx, data_idx, X_p, X_data):
    """
    Part 2: Place pilot matrix X_p_single (N, Nt) and data tensor X_data (num_data, N, Nt)
    into the 3D frame (S, N, Nt) and collapse it to 2D (S * N, Nt).
    """
    X_grid = np.zeros((S, N, Nt), dtype=complex)

    X_grid[pilot_idx, :, :] = X_p[np.newaxis, :, :]
    X_grid[data_idx, :, :] = X_data

    X_tx_2d = X_grid.reshape(-1, Nt)
    return X_tx_2d


def total_tx_symbols(S, N, Nt, Dt, SNR_dB, Es, M=None, modulation_type="BPSK"):
    # Compute pilot and data index.
    pilot_idx = np.arange(0, S, Dt)
    if pilot_idx[-1] != S - 1:
        pilot_idx = np.append(pilot_idx, S - 1)

    data_mask = np.ones(S, dtype=bool)
    data_mask[pilot_idx] = False
    # Example Dt=4 then data_mask=[F,T,T,T,F,T,T,T,F....]
    data_idx = np.where(data_mask)[0]
    num_data = len(data_idx)

    total_bits = num_data * N * Nt

    # generate data ofdm symbols shape num_data,N,Nt
    if modulation_type == "QAM":
        k = int(np.log2(M))
        total_bits = total_bits * k
        X_data, No = data_tx_symbol_generation(total_bits, N, Nt, Es, SNR_dB, M, "QAM")
    elif modulation_type == "BPSK":
        X_data, No = data_tx_symbol_generation(total_bits, N, Nt, Es, SNR_dB)  # M is None , by default BPSK.

    # generate pilot ofdm symbols shape N,Nt (single only).
    X_p_single = np.sqrt(Es) * hadamard(N)[:, :Nt].astype(complex)  # shape: (N, Nt)
    # pilot symbols have same symbol energy as that of data that is Es.

    X_tx_2d = build_jakes_tx_frame(S, N, Nt, pilot_idx, data_idx, X_p_single, X_data)
    return X_tx_2d, No  # shape S*N,Nt


# Stage 2 OFDM Tx for each Nt
def mimo_ofdm_tx(X_tx_2d, Nt, L, N):
    #
    # Es = P (since in simulation Ts=1)
    # each symbol will now have power Es/Nt (we consider equal power on all the MIMO streams)
    tx_symbols_2d = X_tx_2d / np.sqrt(Nt)

    # for each transmit antenna call OFDM_Tx
    tx_list = []
    for t in range(Nt):
        # OFDM_Tx returns 1D array of shape (S * (Lc + N))
        antenna_t_out = OFDM_Tx(tx_symbols_2d[:, t], L, N)
        tx_list.append(antenna_t_out)

    # Stack along axis=0,
    # ofdm_tx_samples_2d = np.stack(tx_list, axis=0)

    ofdm_tx_samples_2d = np.array(tx_list)  # shape Nt, S*(Lc+N)
    return ofdm_tx_samples_2d



# Stage 3: Time Varying Fading
#y, h = time_varying_frequency_selective_fading(ofdm_tx_samples_2d,Nr,L,N,Lc,Ts,No,v_kmh,fc,M=16,pdp=None)
#shape y  (Nr, S * (N + Lc)) and  h  (S,Nr,Nt,L)


# Stage 4: Modular Rx
def mimo_ofdm_rx(y_all, Nr, N, Lc):
    # S/P Conversion
    ofdm_rx_samples_3d = np.reshape(y_all, (Nr, -1, N + Lc))  # shape = Nr,S, N+Lc

    # CP Removal
    ofdm_rx_samples = ofdm_rx_samples_3d[:, :, -N:]  # for each row tail slice the last N columns. shape Nr, num_OFDM_syms, N

    # FFT
    ofdm_rx_symbols_3d = np.fft.fft(ofdm_rx_samples, axis=-1, norm="ortho")  # axis=-1 means last axis.
    # ortho norm at fft ensures 1/sqrtN scaling of IFFT gets cancelled and we get clean Y0,Y1...YN-1.

    return ofdm_rx_symbols_3d   #before fft zeros are padded so that length (which was L) becomes N.
    #Shape Nr,S,N


def mimo_ofdm_rx_frame_division(ofdm_rx_symbols_3d, B, Tc, Np):
    #reshape ofdm_rx_symbols_3d
    Nr = ofdm_rx_symbols_3d.shape[0]
    N = ofdm_rx_symbols_3d.shape[2]
    ofdm_rx_symbols_3d = ofdm_rx_symbols_3d .reshape(Nr,B,Tc,N)
    Y_p = ofdm_rx_symbols_3d[:,:,:Np,:]  #0 to Np-1 ofdm symbols of each block Tc belongs to pilot ofdm symbols.
    Y_data = ofdm_rx_symbols_3d[:,:,Np:,:]      #Np to Tc-1 index ofdm symbols of each block are data ofdm symbols
    return Y_p, Y_data     #shape:Y_p = Nr,B,Np,N  and Y_data = Nr,B,(Tc-Np),N

def LS_Estimator_MIMO_OFDM(Y_p,X_p):
    B,N,Nt,Np=X_p.shape
    Nr = Y_p.shape[0]
    #shape Y_p = Nr,B,Np,N  and shape X_p = (B, N, Nt, Np)
    #reshaping keep the axis where matrix multiplication in last.
    Y_p = np.transpose(Y_p,(1,3,0,2))  #updated shape B,N,Nr,Np.

    #energy normalization, received Y_p is actually have power Es/Nt bcoz Tx divided Es by Nt.
    #but X_p had Es power so for correct CSI X_p is scaled by sqrtNt.
    X_p = X_p/np.sqrt(Nt)

    #flatten to 3d for LS estimator function
    Y_p_3d = Y_p.reshape(B*N,Nr, Np)
    X_p_3d = X_p.reshape(B*N, Nt, Np)
    #MIMO Rx Eq. Yr_p(k) = Hr,t(k) Xt_p(k)   r from 0 to Nr-1, t from 0 to Nt-1, k from 0 to N-1.
    #for each B(coherance block) and N(each value of k) find  H_LS   which will have shape of B,N,Nr,Nt
    H_hat = LS_estimator(X_p_3d, Y_p_3d)
    H_hat = H_hat.reshape(B,N,Nr,Nt)
    return H_hat  #shape = B,N,Nr,Nt

def mimo_ofdm_csi_estimation(Y_p, X_p, h_all, N, csi_type="LS", L_cp=None):
    """
    Returns H_hat of shape (B, N, Nr, Nt) in the frequency domain.
    """
    if csi_type == "LS":
        return LS_Estimator_MIMO_OFDM(Y_p, X_p)

    elif csi_type == "DFT":
        H_ls = LS_Estimator_MIMO_OFDM(Y_p, X_p)
        if L_cp is None:
            L_cp = h_all.shape[-1]
        return DFT_channel_estimator(H_ls, L_cp=L_cp)

    elif csi_type == "ideal":
        # h_all shape: (B, Nr, Nt, L) -> FFT with n=N zero-pads automatically to length N
        H_freq = np.fft.fft(h_all, n=N, axis=-1)   # shape: (B, Nr, Nt, N)
        H_hat = np.transpose(H_freq, (0, 3, 1, 2)) # shape: (B, N, Nr, Nt)
        return H_hat

    else:
        raise ValueError("Invalid csi_type. Use 'LS', 'DFT', or 'ideal' only.")



#Stage 5 Equalization
# Detection actually becomes a MIMO System Detection
# Y0,Y1...YNr-1(k) is detected using MIMO pipeline
# ZF and MMSE Receivers are reused from MIMO modules
def mimo_ofdm_equalization(Y_data, H_hat, Es, No, type="ZF"):  #original Es to be passed, Es/Nt scaling done inside MMSE.
    B, N, Nr, Nt = H_hat.shape
    Nd = Y_data.shape[2]
    #Reshaping
    #Y_data from (Nr, B, Nd, N) -> (B, N, Nr, Nd), Nd=Tc-Np.
    Y_data = np.transpose(Y_data, (1, 3, 0, 2))


    #3d flatten
    Y_data_3d = Y_data.reshape(B * N, Nr, Nd)
    H_hat_3d   = H_hat.reshape(B * N, Nr, Nt)


    # Equalization
    if type == "ZF":
        X_hat_3d = ZF_Receiver_MIMO(Y_data_3d, H_hat_3d)  # shape (B*N, Nt,Nd)
    elif type == "MMSE":
        # If MMSE
        X_hat_3d = MMSE_Receiver_MIMO(Y_data_3d, H_hat_3d, Nr, Nt, Es, No)
    else:
        raise ValueError("Invalid equalizer type. Use 'ZF' or 'MMSE'.")


    X_hat = X_hat_3d.reshape(B, N, Nt, Nd)
    return X_hat



# Stage 6 Detection
def mimo_ofdm_detection(X_hat, Es, Nt, M, modulation_type="BPSK"):
    estimated_symbols_1d = X_hat.ravel()  #flatten to 1d.
    if modulation_type == "BPSK":
        estimated_bits_1d = np.where(np.real(estimated_symbols_1d) >= 0, 0, 1)
    elif modulation_type == "QAM":
        # bits per symbol
        k = int(np.log2(M))
        # bits per I/Q phase
        m = k // 2
        # amplitude level
        # each symbol is having energy Es/Nt due to MIMO energy division, so replace Es with Es/Nt
        A = np.sqrt(3 * Es / (2 * (M - 1) * Nt))
        # |r-(I_org+Q_org)|
        # finally pick the value by argmin.
        # qam dict:dict with key='0000', value=-A-jA.
        qam_dict = QAM_table(m, A)
        received_keys = []
        for r in estimated_symbols_1d:
            key = Nearest_Neighbour(qam_dict, r)
            received_keys.append(key)
        # received_keys=['0000', '0001'......]
        rows = []
        for s in received_keys:
            rows.append(list(s))
        # rows a list: [['0','0','0','0'], ['0','0','0','1'].....]
        # then convert this rows into a 1d for error comparison
        estimated_bits_1d = np.array(rows, dtype=int).ravel()
    return estimated_bits_1d

#Stage 7 Theory BER
#theory BER for QAM MRC
def BER_QAM_MRC_theory(SNR_dB, L, M, Nt):
    SNR_prof=(2/Nt)*(10**(SNR_dB/10))   #SNR per MIMO stream so Nt division
    k=np.log2(M)
    def integrand(g):
        #high SNR approximation ber_qam
        ber_qam = (4 / k) * (1 - (1 / np.sqrt(M))) * 0.5 * erfc(np.sqrt(3 * k * g * SNR_prof / (2* 2 * (M - 1))))
        pdf_g=(1/(math.factorial(L-1))) * (g**(L-1)) * np.exp(-g)
        return ber_qam*pdf_g

    #Integrating the product from 0 to inf.
    avg_ber,_= quad(integrand, 0, np.inf)
    return avg_ber

def BER_BPSK_MRC_theory(SNR_dB, L,Nt):
    SNR_prof=(2/Nt)*(10**(SNR_dB/10))    #SNR per MIMO stream so Nt division

    #derived avg BER from:
    #Q(np.sqrt(g.SNR_prof))
    #where g=chi-square distribution with degree of freedom=2L.
    #SNR_prof=2*Eb/No.
    #avg BER= taking expectation of Q() over dg from 0 to infinity.
    def integrand(g):
        q_function=0.5*erfc(np.sqrt(g*SNR_prof)/np.sqrt(2))
        pdf_g=(1/(math.factorial(L-1))) * (g**(L-1)) * np.exp(-g)
        return q_function*pdf_g

    #quad function takes input as integrand, lower limit, upper limit  and returns two things
    #numerical integration value, abs_error_estimate
    ber,_ = quad(integrand, 0, np.inf)
    return ber
