import numpy as np
from OFDM_modules import tx_symbol_generation
from MIMO_OFDM_Modules import mimo_ofdm_tx, mimo_fading_channel, mimo_ofdm_rx, mimo_ofdm_equalization, mimo_ofdm_detection, BER_BPSK_MRC_theory,BER_QAM_MRC_theory
import os
import matplotlib.pyplot as plt
def Monte_Carlo_MIMO_OFDM(
    SNR_dB_values,
    Es,
    L,
    N,
    Lc,
    Nt,
    Nr,
    modulation_type="BPSK",
    equalizer_type="ZF",
    M=None,
):
    num_points = len(SNR_dB_values)
    BER_Simulated = np.zeros(num_points)
    BER_Theory = np.zeros(num_points)

    if modulation_type == "QAM":
        k = int(np.log2(M))
        batch_size = N * k * Nt
    else: #BPSK
        batch_size = N * Nt

    threshold_errors = 5000
    max_bits = 10_000_000

    for j, SNR_dB in enumerate(SNR_dB_values):
        errors = 0
        i = 1
        while i > 0:
            tx_bits_1d = np.random.choice([0, 1], size=batch_size)

            # Stage 1: Symbol Mapping and No computation
            if modulation_type == "BPSK":
                tx_symbols, No = tx_symbol_generation(tx_bits_1d, Es, SNR_dB, modulation_type="BPSK")
                Eb=Es
            elif modulation_type == "QAM":
                tx_symbols, No = tx_symbol_generation(tx_bits_1d, Es, SNR_dB, M, modulation_type="QAM", )
                Eb = Es/k

            # Stage 2: OFDM Tx for each Nt
            ofdm_tx_samples_2d = mimo_ofdm_tx(tx_symbols, Nt, L, N)

            # Stage 3: Fading and noise
            y_all, h_all = mimo_fading_channel(ofdm_tx_samples_2d, Nt, Nr, L, No)

            # Stage 4: Rx
            ofdm_rx_symbols_3d = mimo_ofdm_rx(y_all, Nr, N, Lc)

            # Ideal CSI Assumption and take its fft by padding to make sure its length is N.
            H_freq = np.fft.fft(h_all, n=N, axis=-1)

            # Stage 5: Equalization
            if equalizer_type == "ZF":
                estimated_symbols_1d = mimo_ofdm_equalization(ofdm_rx_symbols_3d, H_freq, Nr, Nt, Eb, No, type="ZF")
            elif equalizer_type == "MMSE":
                estimated_symbols_1d = mimo_ofdm_equalization(ofdm_rx_symbols_3d, H_freq, Nr, Nt, Es, No, type="MMSE")

            # Stage 6: Detection
            if modulation_type == "BPSK":
                estimated_bits_1d = mimo_ofdm_detection(estimated_symbols_1d, Es, Nt, M, modulation_type="BPSK")
            elif modulation_type == "QAM":
                estimated_bits_1d = mimo_ofdm_detection(estimated_symbols_1d, Es, Nt, M, modulation_type="QAM")

            length = i * batch_size
            errors += np.sum(tx_bits_1d != estimated_bits_1d)
            # Break condition for loop
            if errors >= threshold_errors or length >= max_bits:
                break
            i += 1

        BER_Simulated[j] = errors / length

        if equalizer_type == "ZF":
            # Effective diversity order for ZF MIMO
            L_eff = Nr - Nt + 1
            if modulation_type == "BPSK":
                BER_Theory[j] = BER_BPSK_MRC_theory(SNR_dB, L_eff,Nt)
            elif modulation_type == "QAM":
                BER_Theory[j] = BER_QAM_MRC_theory(SNR_dB, L_eff, M,Nt)
            print(f"SNR:{SNR_dB} completed. BER Simulation:{BER_Simulated[j]} and BER Theory:{BER_Theory[j]}, length:{length}")
        else:
            print(f"SNR:{SNR_dB} completed. BER Simulation:{BER_Simulated[j]}")

    if equalizer_type == "ZF":
        return BER_Simulated, BER_Theory
    else:
        return BER_Simulated



#testing time
SNR_dB_values = np.arange(0,11,1)
Es=1
L=5
Lc=4
N=64
Nt=2
Nr=4

# (modulation_name, M) use None for non-QAM
configs = [
    ("QAM", 64),
    ("QAM", 16),
    ("QAM", 256)
    
]
equalizers = ["ZF"]
colors = ['brown', 'blue', 'green', 'purple', 'orange', 'black', 'red', 'cyan']

i = 0
for mod, M in configs:
    for eq in equalizers:
        if mod == "QAM":
            name = f'{M}-QAM {eq}'
        else:
            name = f'{mod} {eq}'

        if eq == "ZF":
            BER_sim, BER_th = Monte_Carlo_MIMO_OFDM(SNR_dB_values, Es, L, N, Lc, Nt, Nr, mod, eq, M)
            plt.semilogy(SNR_dB_values, BER_sim, 'o-', color=colors[i], label=f'{name} Sim')
            plt.semilogy(SNR_dB_values, BER_th, '--', color=colors[i], label=f'{name} Theory')
        else:
            BER_sim = Monte_Carlo_MIMO_OFDM(SNR_dB_values, Es, L, N, Lc, Nt, Nr, mod, eq, M)
            plt.semilogy(SNR_dB_values, BER_sim, 'o-', color=colors[i], label=f'{name} Sim')

        i += 1

plt.title(f'BER MIMO-OFDM (Nt={Nt}, Nr={Nr}, N={N}, L={L})')
plt.xlabel('SNR ($E_b/N_0$) [dB]')
plt.ylabel('Bit Error Rate')
plt.grid(True, which="both", linestyle='--', alpha=0.6)
plt.legend()

save_dir = r"C:\Users\anshu\Digital_Communication\Final\OFDM\22-12"
os.makedirs(save_dir, exist_ok=True)
plt.savefig(os.path.join(save_dir, "MIMO-OFDM_test6.png"), dpi=300, bbox_inches="tight")
plt.show()