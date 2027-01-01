import numpy as np
from OFDM_modules import tx_symbol_generation
from MIMO_OFDM_Jakes_Modules import mimo_ofdm_tx, mimo_fading_channel, mimo_ofdm_rx
from MIMO_OFDM_Jakes_Modules import mimo_ofdm_equalization, mimo_ofdm_detection, BER_BPSK_MRC_theory,BER_QAM_MRC_theory,data_tx_symbol_generation,generate_mimo_ofdm_pilots,total_tx_symbols,mimo_ofdm_rx_frame_division,mimo_ofdm_csi_estimation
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
    B,
    Tc,
    Np,
    modulation_type="BPSK",
    equalizer_type="ZF",
    csi_type="LS",
    M=None,
):
    num_points = len(SNR_dB_values)
    BER_Simulated = np.zeros(num_points)
    BER_Theory = np.zeros(num_points)

    Nd = Tc - Np

    if modulation_type == "QAM":
        k = int(np.log2(M))
        batch_size = B * N * Nt * Nd * k
    else:  # BPSK
        batch_size = B * N * Nt * Nd

    threshold_errors = 5000
    max_bits = 10_000_000

    for j, SNR_dB in enumerate(SNR_dB_values):
        errors = 0
        i = 1
        while i > 0:
            tx_bits_1d = np.random.choice([0, 1], size=batch_size)

            # Stage 1: Symbol Mapping, Pilot Generation & Concatenation
            if modulation_type == "BPSK":
                data_tx_symbol, No = data_tx_symbol_generation(
                    tx_bits_1d, B, N, Nt, Nd, Es, SNR_dB, modulation_type="BPSK"
                )
            elif modulation_type == "QAM":
                data_tx_symbol, No = data_tx_symbol_generation(
                    tx_bits_1d, B, N, Nt, Nd, Es, SNR_dB, M=M, modulation_type="QAM"
                )

            X_p = generate_mimo_ofdm_pilots(Nt, Np, N, B, Es)
            total_tx_symbols_2d = total_tx_symbols(X_p, data_tx_symbol)

            # Stage 2: OFDM Tx for each Nt
            ofdm_tx_samples_2d = mimo_ofdm_tx(total_tx_symbols_2d, Nt, L, N)

            # Stage 3: Block Fading and Noise
            y_all, h_all = mimo_fading_channel(ofdm_tx_samples_2d, Nt, Nr, L, B, No)

            # Stage 4: OFDM Rx
            ofdm_rx_symbols_3d = mimo_ofdm_rx(y_all, Nr, N, Lc)

            # Stage 5: Frame Division (Pilots vs Data)
            Y_p, Y_data = mimo_ofdm_rx_frame_division(ofdm_rx_symbols_3d, B, Tc, Np)

            # Stage 6: CSI Estimation (LS or ideal)
            H_hat = mimo_ofdm_csi_estimation(Y_p, X_p, h_all, N, csi_type=csi_type,L_cp=L)

            # Stage 7: Equalization (ZF or MMSE)
            X_hat = mimo_ofdm_equalization(Y_data, H_hat, Es, No, type=equalizer_type)

            # Stage 8: Detection
            estimated_bits_1d = mimo_ofdm_detection(
                X_hat, Es, Nt, M, modulation_type=modulation_type
            )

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
                BER_Theory[j] = BER_BPSK_MRC_theory(SNR_dB, L_eff, Nt)
            elif modulation_type == "QAM":
                BER_Theory[j] = BER_QAM_MRC_theory(SNR_dB, L_eff, M, Nt)
            print(
                f"SNR:{SNR_dB} completed | CSI:{csi_type} | BER Simulation:{BER_Simulated[j]} and BER Theory:{BER_Theory[j]}, length:{length}"
            )
        else:
            print(f"SNR:{SNR_dB} completed | CSI:{csi_type} | BER Simulation:{BER_Simulated[j]}")

    if equalizer_type == "ZF":
        return BER_Simulated, BER_Theory
    else:
        return BER_Simulated



#testing time
SNR_dB_values = np.arange(0,11,1)
# --- Setup parameters (adjust as needed) ---
B = 20          # number of coherence blocks
N = 64         # number of subcarriers
Nt = 2          # transmit antennas
Nr = 4          # receive antennas
Tc = 50         # OFDM symbols per coherence block
Np = 2          # pilot OFDM symbols per block (power of 2, >= Nt)
Nd = Tc - Np    # data OFDM symbols per block
L = 6           # channel impulse response length
Lc = L - 1      # cyclic prefix length
Es = 1.0        # symbol energy
configs = [
    ("QAM", 16),

]
equalizers = ["ZF"]
csi_types = ["LS", "ideal","DFT"]
colors = ['brown', 'blue', 'green', 'purple', 'orange', 'black', 'red', 'cyan']

i = 0
for mod, M in configs:
    for eq in equalizers:
        for csi in csi_types:
            if mod == "QAM":
                name = f'{M}-QAM {eq} ({csi})'
            else:
                name = f'{mod} {eq} ({csi})'

            if eq == "ZF":
                BER_sim, BER_th = Monte_Carlo_MIMO_OFDM(
                    SNR_dB_values, Es, L, N, Lc, Nt, Nr, B, Tc, Np, mod, eq, csi, M
                )
                plt.semilogy(SNR_dB_values, BER_sim, 'o-', color=colors[i], label=f'{name} Sim')
                # Plot theory curve only once (for "ideal")
                if csi == "ideal":
                    plt.semilogy(SNR_dB_values, BER_th, '--', color=colors[i], label=f'{mod} ZF Theory')
            else:
                BER_sim = Monte_Carlo_MIMO_OFDM(
                    SNR_dB_values, Es, L, N, Lc, Nt, Nr, B, Tc, Np, mod, eq, csi, M
                )
                plt.semilogy(SNR_dB_values, BER_sim, 'o-', color=colors[i], label=f'{name} Sim')

            i += 1



plt.title(f'BER MIMO-OFDM LS and DFT CSI comparison(Nt={Nt}, Nr={Nr}, N={N}, L={L})')
plt.xlabel('SNR ($E_b/N_0$) [dB]')
plt.ylabel('Bit Error Rate')
plt.grid(True, which="both", linestyle='--', alpha=0.6)
plt.legend()

save_dir = r"C:\Users\anshu\Digital_Communication\Final\OFDM\LS_Estimator_Plots"
os.makedirs(save_dir, exist_ok=True)
plt.savefig(os.path.join(save_dir, "LS_vs_DFT_csi_test2.png"), dpi=300, bbox_inches="tight")
plt.show()