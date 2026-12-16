import numpy as np
from rayleigh_block_fading import rayleigh_block_fading_MIMO
from SIMO_MIMO import ZF_Receiver_MIMO, MMSE_Receiver_MIMO, thoery_bpsk_mrc_ber
import matplotlib.pyplot as plt
from scipy.linalg import hadamard


def energy_division(Eb, Nt,Nr,Np,Tc,alpha):
    #Note: Eb is original energy per bit (no division with Nt).
    E_block = Tc * Eb
    E_pilot_block = alpha * E_block
    E_data_block = (1-alpha) * E_block
    E_pilot_symbol = E_pilot_block /(Np * Nt)
    E_data_symbol = E_data_block /((Tc - Np)*Nt)
    return E_pilot_symbol, E_data_symbol
def theory_ls_zf_ber(SNR_dB, Nr, Nt, Np):
    # 1. Per-stream SNR in dB (accounting for Eb / Nt power split)
    SNR_per_stream_dB = SNR_dB - 10 * np.log10(Nt)
    
    # 2. Convert to linear per-stream SNR (gamma_s)
    gamma_s = 10 ** (SNR_per_stream_dB / 10)
    
    # 3. Effective SNR degraded by LS channel estimation noise
    gamma_eff = (gamma_s + (1 / Np)) / (1 + (Nt / Np))
    
    # 4. Convert back to dB and reuse your exact MRC integral
    SNR_eff_dB = 10 * np.log10(gamma_eff)
    return thoery_bpsk_mrc_ber(SNR_eff_dB, Nr - Nt + 1)


def LS_estimator(tx_pilot, y_pilot):
    #Args:
    #tx_pilot = num_blocks x Nt x Np
    #y_pilot  = num_blocks x Nr x Np
    #Output: H_hat = num_blocks, num_blocks x Nr x Nt
    Y_p=y_pilot
    X_p = tx_pilot
    X_p_hermitian = np.swapaxes(X_p.conj(), 1, 2)  # (num_blocks, Np, Nt)
    
    H_hat = (Y_p @ X_p_hermitian) @ (np.linalg.inv(X_p @ X_p_hermitian))
    return H_hat

def frame_division(tx_symbols_3d, y_matrix, Np):
    Nr = np.shape(y_matrix)[1]
    Nt = np.shape(tx_symbols_3d)[1]
    num_blocks = np.shape(y_matrix)[0]
    Tc = np.shape(y_matrix)[2]

    tx_pilot = np.zeros((num_blocks, Nt, Np), dtype=complex)
    tx_data = np.zeros((num_blocks, Nt, Tc - Np), dtype=complex)
    y_pilot = np.zeros((num_blocks, Nr, Np), dtype=complex)
    y_data = np.zeros((num_blocks, Nr, Tc - Np), dtype=complex)

    for i in range(num_blocks):
        tx_sub_matrix = tx_symbols_3d[i, :, :]      # shape = Nt x Tc
        y_sub_matrix = y_matrix[i, :, :]            # shape = Nr x Tc

        # frame division
        tx_pilot[i, :, :] = tx_sub_matrix[:, :Np]       # shape = Nt x Np
        tx_data[i, :, :] = tx_sub_matrix[:, Np:Tc]      # shape = Nt x (Tc - Np)
        y_pilot[i, :, :] = y_sub_matrix[:, :Np]         # shape = Nr x Np
        y_data[i, :, :] = y_sub_matrix[:, Np:Tc]        # shape = Nr x (Tc - Np)

    return tx_pilot, y_pilot, tx_data, y_data



def MIMO_CSI(tx_symbols, Nr, Nt, SNR_dB,Eb, Tc, Np, alpha, estimator_type="LS", receiver_type="ZF"):
    #define No
    SNR_linear=10**(SNR_dB/10)
    No=Eb/SNR_linear
    #LAYER-1  tx_symbols generation
    #power discussion
    #transmitted power = P
    #transmitted symbols power per Tx antenna = P/Nt
    #energy E/np.sqrt(Nt).
    #Eb = Eb/Nt

    E_pilot_symbol, E_data_symbol = energy_division(Eb, Nt,Nr,Np,Tc,alpha)

    #tx_symbols were having energy Eb, and ampltidue sqrt(Eb) now they are updated with E_data_symbol
    tx_symbols = (tx_symbols / np.sqrt(Eb)) * np.sqrt(E_data_symbol)
    #Aranging transmitted symbols in 2d matrix such that number of rows=Nt
    #power of symbol P_d
    P_d = np.mean(np.abs(tx_symbols) ** 2)
    # 1. Reshape payload directly into (num_blocks, Nt, Tc - Np)
    num_blocks = tx_symbols.size // (Nt * (Tc - Np))
    tx_data_3d = tx_symbols.reshape(num_blocks, Nt, Tc - Np)
    # 2. Construct orthogonal pilot block of shape (num_blocks, Nt, Np)

    #pilot using E_pilot_symbol
    pilot_block = np.sqrt(E_pilot_symbol) * hadamard(Np)[:Nt, :]
    tx_pilot_3d = np.broadcast_to(pilot_block, (num_blocks, Nt, Np))
    # 3. pilots + data along the time axis -> shape: (num_blocks, Nt, Tc)
    tx_symbols_3d = np.concatenate([tx_pilot_3d, tx_data_3d], axis=2)

    #Layer-2 Rayleigh Block Fading with Ts=1(symbol level) and Tc blocks.
    y_matrix, H_all =  rayleigh_block_fading_MIMO(tx_symbols_3d,Nr ,No, Tc)
    #y_matrix shape = (num_blocks,Nr,Tc)and H_all = (num_blocks,Nr,Nt).


    #Layer-3 Frame Division for Struct Type Channel Estimation
    #frame division
    tx_pilot, y_pilot, tx_data, y_data = frame_division(tx_symbols_3d, y_matrix, Np)
    #shapes:
    #tx_pilot = num_blocks x Nt x Np
    #y_pilot  = num_blocks x Nr x Np
    #y_data   = num_blocks x Nr x (Tc - Np)
    #tx_data  = num_blocks x Nt x (Tc - Np)

    # Layer-4 Channel_Estimator
    if estimator_type == "ideal":
        H_hat = H_all                            # shape = num_blocks x Nr x Nt
    elif estimator_type == "LS":
        H_hat = LS_estimator(tx_pilot, y_pilot)  # shape = num_blocks x Nr x Nt
    else:
        raise ValueError(f"Unknown estimator_type: {estimator_type}")
    #Layer-5 Estimated_symbols compared with tx_data for BER.
    if receiver_type =="ZF":
        estimated_symbols = ZF_Receiver_MIMO(y_data, H_hat)   #shape = (num_blocks, Nt, Tc - Np)
    elif receiver_type == "MMSE":
        estimated_symbols = MMSE_Receiver_MIMO(y_data, H_hat, Nr, Nt, E_data_symbol,SNR_dB) #shape = (num_blocks, Nt, Tc - Np)  #original Eb is given as input
    else:
        raise ValueError(f'unknown receiver type: {receiver_type}')


    return estimated_symbols, tx_data 

def monte_carlo_ZF(SNR_dB_values, Nr, Nt, Np, alpha = 0.04, Eb = 1):
    num_points = len(SNR_dB_values)
    Tc=50
    BER_Practical = np.zeros(num_points)
    BER_theory = np.zeros(num_points)
    #Monte Carlo Parameters
    batch_size = 100 * Nt * (Tc - Np)
    max_bits = 10_000_000
    threshold_errors = 5000
    


    #For Each SNR point
    for j, SNR_dB in enumerate(SNR_dB_values):
        errors = 0
        i = 1
        while i > 0:
            tx_bits = np.random.choice([0, 1], size=batch_size)
            #BPSK Modulation
            tx_symbols = np.sqrt(Eb) * (1 - (2 * tx_bits))
            estimated_symbols, tx_data = MIMO_CSI(tx_symbols, Nr, Nt, SNR_dB,Eb, Tc, Np,alpha, "LS","ZF")
            #print("est:", estimated_symbols.flat[:4], estimated_symbols.dtype)
            #print("tx :", tx_data.flat[:4], tx_data.dtype)
            errors += np.sum((np.real(estimated_symbols) >= 0) != (np.real(tx_data) >= 0))
            length = i * tx_data.size
            #Break condition for loop
            if errors >= threshold_errors or length >= max_bits:
                break
            i += 1
        #Although we have computed Symbol errors but since we are using BPSK Modulation, Symbol errors = Bit errors.
        BER = errors / length
        BER_Practical[j] = BER
        # Theoretical BER for BPSK + Nr-Nt+1 Multiple Receiving Antenna System
        #SNR_per_stream_dB = SNR_dB - 10 * np.log10(Nt)
        #BER_theory[j] =thoery_bpsk_mrc_ber(SNR_per_stream_dB, Nr-Nt+1)
        BER_theory[j] = theory_ls_zf_ber(SNR_dB, Nr, Nt, Np)
        print(f'SNR {SNR_dB} done! BER_Prac = {BER_Practical[j]}, BER_Theory = {BER_theory[j]}')
    return BER_Practical, BER_theory


def monte_carlo_MMSE(SNR_dB_values, Nr, Nt, Np, Eb = 1):
    num_points = len(SNR_dB_values)
    Tc=50
    BER_Practical = np.zeros(num_points)
    BER_theory = np.zeros(num_points)
    #Monte Carlo Parameters
    batch_size = 100 * Nt * (Tc - Np)
    max_bits = 10_000_000
    threshold_errors = 5000


    #For Each SNR point
    for j, SNR_dB in enumerate(SNR_dB_values):
        errors = 0
        i = 1
        while i > 0:
            tx_bits = np.random.choice([0, 1], size=batch_size)
            #BPSK Modulation
            tx_symbols = np.sqrt(Eb) * (1 - (2 * tx_bits))
            estimated_symbols, tx_data= MIMO_CSI(tx_symbols, Nr, Nt, SNR_dB,Eb, Tc, Np, "LS","MMSE")
            #print("est:", estimated_symbols.flat[:4], estimated_symbols.dtype)
            #print("tx :", tx_data.flat[:4], tx_data.dtype)
            errors += np.sum((np.real(estimated_symbols) >= 0) != (np.real(tx_data) >= 0))
            length = i * tx_data.size
            #Break condition for loop
            if errors >= threshold_errors or length >= max_bits:
                break
            i += 1
        #Although we have computed Symbol errors but since we are using BPSK Modulation, Symbol errors = Bit errors.
        BER = errors / length
        BER_Practical[j] = BER
        #SNR_per_stream_dB = SNR_dB - 10 * np.log10(Nt)
        #BER_theory[j] = theory_ls_zf_ber(SNR_dB, Nr, Nt, Np)
        print(f'SNR {SNR_dB} done! BER_Prac = {BER_Practical[j]}')
    return BER_Practical


SNR_dB_values = np.arange(0,21,1)
Nr = 2
Nt = 2
#simulated_Np8, theory_Np8 =  monte_carlo_ZF(SNR_dB_values, Nr, Nt,8)
#simulated_Np8_MMSE =  monte_carlo_MMSE(SNR_dB_values, Nr, Nt, 8)
simulated_alpha1, theory_alpha1 =  monte_carlo_ZF(SNR_dB_values, Nr, Nt,2, 0.04)
simulated_alpha2, theory_alpha2 =  monte_carlo_ZF(SNR_dB_values, Nr, Nt,2,0.17)
#simulated_Np2_MMSE =  monte_carlo_MMSE(SNR_dB_values, Nr, Nt, 2)
simulated_alpha3, theory_alpha3 =  monte_carlo_ZF(SNR_dB_values, Nr, Nt,2,0.70)
plt.semilogy(SNR_dB_values, simulated_alpha1, 'o-', color='green', label=(f'Simulated LS CSI with ZF Receiver with alpha=0.04'))
plt.semilogy(SNR_dB_values, theory_alpha1, '--', color='green', label=(f'Theory LS CSI with ZF Receiver with alpha=0.04'))
plt.semilogy(SNR_dB_values, simulated_alpha2, 'o-', color='orange', label=(f'Simulated LS CSI with ZF Receiver with alpha =0.17'))
plt.semilogy(SNR_dB_values, simulated_alpha3, 'o-', color='red', label=(f'Simulated LS CSI with ZF Receiver with alpha =0.70'))
plt.title(f'Bit Error Rate  {Nr} x {Nt} MIMO LS CSI ZF Receiver with different alpha', fontsize=14, fontweight='bold')
plt.xlabel('SNR ($E_b/N_0$) [dB]', fontsize=12)
plt.ylabel('Bit Error Rate (BER)', fontsize=12)
plt.grid(True, which="both", linestyle='--', alpha=0.6)
plt.legend(fontsize=11, loc='best')
plt.savefig('2x2_MIMO_LS_CSI_ZF_Np=2_alpha=0.04_0.17_0.70.png', dpi=150, bbox_inches='tight')
plt.show()



