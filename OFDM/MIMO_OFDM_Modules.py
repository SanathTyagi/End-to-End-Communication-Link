import numpy as np
from OFDM_modules import tx_symbol_generation,OFDM_Tx,frequency_selective_fading
from QAM import QAM_map, Nearest_Neighbour, QAM_table
from MIMO_Receivers import ZF_Receiver_MIMO, MMSE_Receiver_MIMO
from scipy.integrate import quad
from scipy.special import erfc
import math




#Stage 1 Symbol Mapping and No computation
#tx_symbols, No = tx_symbol_generation(tx_bits_1d, Es, SNR_dB, modulation_type = "BPSK")


# Stage 2 OFDM Tx for each Nt
def mimo_ofdm_tx(tx_symbols, Nt, L, N):
    # S/P Conversion : the 1D tx_symbols across Nt antennas
    # Shape (num_OFDM_syms * N, Nt)
    tx_symbols_2d = np.reshape(tx_symbols, (-1, Nt))
    # Es = P (since in simulation Ts=1)
    # each symbol will now have power Es/Nt (we consider equal power on all the MIMO streams)
    tx_symbols_2d = np.reshape(tx_symbols, (-1, Nt)) / np.sqrt(Nt)

    # for each transmit antenna call OFDM_Tx
    tx_list = []
    for t in range(Nt):
        # OFDM_Tx returns 1D array of shape (num_OFDM_syms * (Lc + N))
        antenna_t_out = OFDM_Tx(tx_symbols_2d[:, t], L, N)
        tx_list.append(antenna_t_out)

    # Stack along axis=0, shape = (Nt, num_OFDM_syms, Lc + N)
    # ofdm_tx_samples_3d = np.stack(tx_list, axis=0)

    ofdm_tx_samples_2d = np.array(tx_list)  # shape Nt, num_OFDM_syms*(Lc+N)
    return ofdm_tx_samples_2d



# Stage 3: Modular fading and noise
def mimo_fading_channel(ofdm_tx_samples_2d, Nt, Nr, L, No):
    total_len = ofdm_tx_samples_2d.shape[1]   # shape Nt, num_OFDM_syms*(Lc+N)
    y_all = np.zeros((Nr, total_len), dtype=complex)
    h_all = np.zeros((Nr, Nt, L), dtype=complex)  # fading is exists btw each possible t and r pair.

    for i in range(Nr):
        y_r = np.zeros(total_len, dtype=complex)
        for j in range(Nt):
            # generate h
            # consider uniform power division among channel taps
            pdp_individual = 1 / L  # total power is normalized to 1 so no channel active gain.
            pdp = np.full(L, pdp_individual)
            h = np.random.normal(0, np.sqrt(pdp / 2), size=L) + 1j * (
                np.random.normal(0, np.sqrt(pdp / 2), size=L)
            )
            # store h in h_all
            h_all[i, j, :] = h
            y_full = np.convolve(ofdm_tx_samples_2d[j, :], h, mode="full")
            y = y_full[:total_len]
            # store the y of each t antenna in r antenna
            y_r += y
        # complex noise at i_th antenna, further storing in y_all
        w_r = np.random.normal(0, np.sqrt(No / 2), size=total_len) + 1j * (
            np.random.normal(0, np.sqrt(No / 2), size=total_len)
        )
        y_all[i, :] = y_r + w_r

    return y_all, h_all

# Stage 4: Modular Rx
def mimo_ofdm_rx(y_all, Nr, N, Lc):
    # S/P Conversion
    ofdm_rx_samples_3d = np.reshape(y_all, (Nr, -1, N + Lc))  # shape = Nr,num_OFDM_syms, N+Lc

    # CP Removal
    ofdm_rx_samples = ofdm_rx_samples_3d[:, :, -N:]  # for each row tail slice the last N columns. shape Nr, num_OFDM_syms, N

    # FFT
    ofdm_rx_symbols_3d = np.fft.fft(ofdm_rx_samples, axis=-1, norm="ortho")  # axis=-1 means last axis.
    # ortho norm at fft ensures 1/sqrtN scaling of IFFT gets cancelled and we get clean Y0,Y1...YN-1.

    return ofdm_rx_symbols_3d   #before fft zeros are padded so that length (which was L) becomes N.

#Stage 5 Equalization
# Detection actually becomes a MIMO System Detection
# Y0,Y1...YNr-1(k) is detected using MIMO pipeline
# ZF and MMSE Receivers are reused from MIMO modules
def mimo_ofdm_equalization(ofdm_rx_symbols_3d, H_freq, Nr, Nt, Es, No, type="ZF"):
    # Reshaping
    # (Nr, num_OFDM_syms, N) -> (N, Nr, num_OFDM_syms)
    y_data = np.transpose(ofdm_rx_symbols_3d, (2, 0, 1))

    # (Nr, Nt, N) -> (N, Nr, Nt)
    H_hat = np.transpose(H_freq, (2, 0, 1))

    # Equalization
    if type == "ZF":
        estimated_symbols_3d = ZF_Receiver_MIMO(y_data, H_hat)  # shape (N, Nt, num_OFDM_syms)
    elif type == "MMSE":
        # If MMSE
        estimated_symbols_3d = MMSE_Receiver_MIMO(y_data, H_hat, Nr, Nt, Es, No)
    else:
        raise ValueError("Invalid equalizer type. Use 'ZF' or 'MMSE'.")


    #Reshaping
    # (N, Nt, num_OFDM_syms) -> (Nt, num_OFDM_syms, N)
    x_hat_3d = np.transpose(estimated_symbols_3d, (1, 2, 0))
    #P/S of subcarriers (undo each OFDM unit's S/P)
    #(Nt, num_OFDM_syms, N) -> (Nt, num_OFDM_syms * N)
    x_hat_2d = np.reshape(x_hat_3d, (Nt, -1))
    #P/S of MIMO antennas (undo tx_symbols.reshape(-1, Nt))
    # Transpose to (num_OFDM_syms * N, Nt) so each column is antenna t, then flatten, simialr to Tx side
    estimated_symbols_1d = np.reshape(x_hat_2d.T, -1)
    return estimated_symbols_1d



# Stage 6 Detection
def mimo_ofdm_detection(estimated_symbols_1d, Es, Nt, M, modulation_type="BPSK"):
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
