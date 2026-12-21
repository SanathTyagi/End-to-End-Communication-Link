from OFDM_modules import OFDM_Tx,frequency_selective_fading,OFDM_Rx,thoery_OFDM_BER
import numpy as np
import matplotlib.pyplot as plt
import os



def Monte_Carlo_OFDM(SNR_dB_values, Es, L,N, modulation_type="BPSK", equalizer_type="ZF", M=None):
  num_points = len(SNR_dB_values)
  BER_Simulated = np.zeros(num_points)
  BER_Theory = np.zeros(num_points)
  if modulation_type == "QAM":
     k =int(np.log2(M))
     batch_size = N*k
  else:
     batch_size = N
  threshold_errors = 5000
  max_bits = 10_000_000
  for j, SNR_dB in enumerate(SNR_dB_values):
    errors = 0
    i = 1
    while i > 0:
      tx_bits_1d = np.random.choice([0,1], size =batch_size)
      if modulation_type == "BPSK":
        ofdm_tx_samples_1d, No = OFDM_Tx(tx_bits_1d, Es,L ,SNR_dB, N,"BPSK")
      elif modulation_type == "QAM":
        ofdm_tx_samples_1d, No = OFDM_Tx(tx_bits_1d, Es,L ,SNR_dB, N,"QAM",M)

      ofdm_rx_samples_1d, h = frequency_selective_fading(ofdm_tx_samples_1d, L, No)

      if modulation_type == "BPSK" and equalizer_type=="ZF":
        estimated_bits_1d = OFDM_Rx(ofdm_rx_samples_1d, h, N, Es, No,"BPSK","ZF")
      elif modulation_type == "BPSK" and equalizer_type=="MMSE":
        estimated_bits_1d = OFDM_Rx(ofdm_rx_samples_1d, h, N, Es, No,"BPSK","MMSE")
      elif modulation_type == "QAM" and equalizer_type=="ZF":
        estimated_bits_1d = OFDM_Rx(ofdm_rx_samples_1d, h, N, Es, No,"QAM","ZF", M)
      elif modulation_type == "QAM" and equalizer_type == "MMSE":
        estimated_bits_1d = OFDM_Rx(ofdm_rx_samples_1d, h, N, Es, No,"QAM","MMSE",M)


      
      length = i * batch_size
      errors += np.sum(tx_bits_1d != estimated_bits_1d)
      #Break condition for loop
      if errors >= threshold_errors or length >= max_bits:
        break
      i += 1
    BER_Simulated[j] = errors / length
    if modulation_type == "BPSK":
      BER_Theory[j] = thoery_OFDM_BER(SNR_dB, "BPSK")
    elif modulation_type == "QAM":
      BER_Theory[j] = thoery_OFDM_BER(SNR_dB, "QAM", M)
    print(f'SNR:{SNR_dB} completed. BER Simulation:{BER_Simulated[j]} and BER Theory:{BER_Theory[j]}')


  return BER_Simulated, BER_Theory


#Plotting
SNR_dB_values = np.arange(0,16,1)
Es=1
L=5
N=64

#(modulation_name, M) use None for non-QAM
configs = [
    ("BPSK", None),
    ("QAM", 16),
]
equalizers = ["ZF"]
colors = ['red', 'blue', 'green', 'purple', 'orange', 'black', 'brown', 'cyan']

i = 0
for mod, M in configs:
    for eq in equalizers:
        if mod == "QAM":
            BER_sim, BER_th = Monte_Carlo_OFDM(SNR_dB_values, Es, L, N, mod, eq, M)
            name = f'{M}-QAM {eq}'
        else:
            BER_sim, BER_th = Monte_Carlo_OFDM(SNR_dB_values, Es, L, N, mod, eq)
            name = f'{mod} {eq}'
        
        plt.semilogy(SNR_dB_values, BER_sim, 'o-', color=colors[i], label=f'{name} Sim')
        plt.semilogy(SNR_dB_values, BER_th, '--', color=colors[i], label=f'{name} Theory')
        
        i += 1

plt.title(f'BER OFDM (N={N}, L={L})')
plt.xlabel('SNR ($E_b/N_0$) [dB]')
plt.ylabel('Bit Error Rate')
plt.grid(True, which="both", linestyle='--', alpha=0.6)
plt.legend()

save_dir = r"C:\Users\anshu\Digital_Communication\Final\OFDM\OFDM_Plots"
os.makedirs(save_dir, exist_ok=True)
plt.savefig(os.path.join(save_dir, "BPSK_QAM_ZF_MMSE.png"), dpi=300, bbox_inches="tight")
plt.show()