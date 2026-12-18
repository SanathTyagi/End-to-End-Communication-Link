import numpy as np
from rayleigh_block_fading import rayleigh_block_fading_MIMO
from CSI_Estimator import LS_estimator
from utils import energy_division, MIMO_Capacity_Power_Allocation
from scipy.linalg import hadamard
import matplotlib.pyplot as plt
import os
from MIMO_CSI import monte_carlo_ZF

from SIMO_MIMO import thoery_bpsk_mrc_ber
#works for Nr >= Nt only.
def SVD_MIMO(tx_data_1d, Eb, Nr, Nt, SNR_dB, Tc, Np, alpha, type = "water_filling", CSI = "LS"):
    #define No
    SNR_linear=10**(SNR_dB/10)
    No=Eb/SNR_linear
    E_pilot_symbol, E_data_symbol, E_data_block = energy_division(Eb, Nt,Nr,Np,Tc,alpha)
    #BPSK Modulation and tx_symbols_3d
    tx_symbols = 1 - (2 * tx_data_1d)   #Power allocation is done later.
    num_blocks = tx_symbols.size // (Nt * (Tc - Np))
    tx_symbols_3d = tx_symbols.reshape(num_blocks, Nt, Tc - Np)

    #phase 1 sending pilot
    #orthogonal pilot symbols with Energy = E_pilot_symbol
    pilot_block = np.sqrt(E_pilot_symbol) * hadamard(Np)[:Nt, :]
    #pilot_3d
    tx_pilot_3d = np.broadcast_to(pilot_block, (num_blocks, Nt, Np))

    #pilot using E_pilot_symbol
    pilot_block = np.sqrt(E_pilot_symbol) * hadamard(Np)[:Nt, :]
    tx_pilot_3d = np.broadcast_to(pilot_block, (num_blocks, Nt, Np))
    y_pilot, h_all = rayleigh_block_fading_MIMO(tx_pilot_3d,Nr ,No)
    #shape of y_pilot = num_blocks, Nr, Np  and h_hat = num_blocks, Nr, Nt

    #SVD of H_hat channel matrix
    if CSI == "ideal":
        U, S, Vh = np.linalg.svd(h_all, full_matrices=False)
    elif CSI == "LS":
        H_hat = LS_estimator(tx_pilot_3d, y_pilot)  #shape num_blocks, Nr, Nt
        U, S, Vh = np.linalg.svd(H_hat, full_matrices=False)  #identical for 3d tensor also.


    #Evaluating P_i and Channel Capacity

    #Transmit Power P = Power of Nt symbols  (power is energy since we are in symbol level simulation Ts=1)
    #E_data_block = power of data block
    #power of data symbols  = E_data_symbol
    #power of Nt symbols = Nt * E_data_symbol
    P = Nt * E_data_symbol
    if type == "water_filling":
       P_i_all, capacity_all = MIMO_Capacity_Power_Allocation(S ,P, No, Nt, "water_filling")
    elif type == "uniform":   # Equal power per stream: P / Nt = E_data_symbol
        P_i_all, capacity_all = MIMO_Capacity_Power_Allocation(S ,P, No, Nt, "uniform")

    #optimal power P_i_all has shape of num_blocks, Nt
    #Energy allocotion
    new_A = np.sqrt(P_i_all)  #shape = num_blocks, Nt
    #tx_symbols_3d    shape = num_blocks, Nt, Tc-Np

    #for each num_block, pick vector new_A dot product(multiply)  it with each column of tx_symbols Nt,Tc-Np.
    #power allocated
    x_tilda = tx_symbols_3d * new_A[:,:,np.newaxis]  #new axis add 1  shape = num_blocks, Nt, Tc-Np.


    #transmit precoding
    V = np.swapaxes(Vh.conj(), 1, 2)  # (Vh)h = V itself with shape (num_blocks, Nt, Nt)
    #perform V @ tx_symbols for each num_block
    x = V @ x_tilda   #shape num_blocks, Nt, Tc-Np.

    # passing x through rayleigh fading and reuse the H_all given collected in initial fading
    # shape num_blocks, Nr, Tc-Np
    y, _ = rayleigh_block_fading_MIMO(x, Nr, No, h_all_given=h_all)

    #Receive Processing
    Uh = np.swapaxes(U.conj(), 1, 2)
    y_tilda = Uh @ y   #shape: (num_blocks, Nt, Tc - Np)
    #S       shape: (num_blocks, Nt)

    #Equalization of signular value
    #for each num_block , for each Nt perform y_tilda_equalized[i] = y_tilda[i](ith row)/sigma[i]
    y_tilda_equalised = y_tilda / S[:, :, np.newaxis]


    #ML Detection for BPSK only so we didnt normalized by sqrt(Pi).
    estimated_tx_data_3d = np.where(np.real(y_tilda_equalised) >= 0, 0, 1) #(num_blocks, Nt, Tc - Np)

    #for BER comparison with tx_data_bits
    estimated_bits_1d = estimated_tx_data_3d.reshape(-1)
    return estimated_bits_1d, capacity_all



#monte carlo
def monte_carlo(SNR_dB_values, type ,CSI):
  num_points = len(SNR_dB_values)
  BER_Practical = np.zeros(num_points)
  BER_SIMO_MRC = np.zeros(num_points)
  #Testing Parameters
  Eb=1
  Nr=4
  Nt=2
  Tc=50
  Np=2
  alpha=0.04
  #Monte Carlo Parameters
  batch_size = 100 * Nt * (Tc - Np)
  max_bits = 10_000_000
  threshold_errors = 5000

  #For Each SNR point
  #SVD_MIMO(tx_data_1d, Eb, Nr, Nt, SNR_dB, Tc, Np, alpha, type = "water_filling")
  for j, SNR_dB in enumerate(SNR_dB_values):
      errors = 0
      i = 1
      while i > 0:
          tx_data_1d = np.random.choice([0,1], size = batch_size)
          if type == "water_filling" and CSI =="ideal":
              estimated_bits_1d,_ = SVD_MIMO(tx_data_1d, Eb, Nr, Nt, SNR_dB, Tc, Np, alpha, type = "water_filling", CSI="ideal")
          elif type == "water_filling" and CSI == "LS":
              estimated_bits_1d,_ = SVD_MIMO(tx_data_1d, Eb, Nr, Nt, SNR_dB, Tc, Np, alpha, type = "water_filling", CSI = "LS")
          elif type == "uniform" and CSI == "ideal":
              estimated_bits_1d,_ = SVD_MIMO(tx_data_1d, Eb, Nr, Nt, SNR_dB, Tc, Np, alpha, type = "uniform", CSI = "ideal")
          elif type == "uniform" and CSI == "LS":
              estimated_bits_1d,_ = SVD_MIMO(tx_data_1d, Eb, Nr, Nt, SNR_dB, Tc, Np, alpha, type = "uniform", CSI = "LS")
          length = i * tx_data_1d.size
          errors += np.sum(estimated_bits_1d != tx_data_1d)
          #Break condition for loop
          if errors >= threshold_errors or length >= max_bits:
              break
          i += 1
      BER = errors / length
      BER_Practical[j] = BER
      SNR_per_stream_dB = SNR_dB - 10 * np.log10(Nt)
      BER_SIMO_MRC[j] =  thoery_bpsk_mrc_ber(SNR_per_stream_dB , Nr)
      #print(f'BER obtained :{BER_Practical[j]} and SNR:{SNR_dB} dB')
      print(f"SNR={SNR_dB} | errors={errors} | total_bits={length} | BER={BER}")
  return BER_Practical, BER_SIMO_MRC

def monte_carlo_capacity(SNR_dB_values, type="water_filling"):
    #Testing Parameters
      Eb=1
      Nr=2
      Nt=2
      Tc=50
      Np=2
      alpha=0.04
      length = 2000 * (Tc-Np) *Nt
      num_points = len(SNR_dB_values)
      erg_capacity = np.zeros(num_points)
      for j, SNR_dB in enumerate(SNR_dB_values):
          tx_data_1d = tx_data_1d = np.random.choice([0,1], size = length)
          if type == "water_filling":
              _ , capacity_all = SVD_MIMO(tx_data_1d, Eb, Nr, Nt, SNR_dB, Tc, Np, alpha, type = "water_filling", CSI="LS")
              erg_capacity[j] = np.mean(capacity_all)
          elif type == "uniform":
              _ , capacity_all = SVD_MIMO(tx_data_1d, Eb, Nr, Nt, SNR_dB, Tc, Np, alpha, type = "uniform", CSI="LS")
              erg_capacity[j] = np.mean(capacity_all)
          print(f'ergodic capacity obtained for SNR:{SNR_dB} dB is {erg_capacity[j]} bits/s/Hz.')
      return erg_capacity

SNR_dB_values = np.arange(1,20,1)
BER_SVD_MIMO, BER_SIMO_MRC = monte_carlo(SNR_dB_values, "water_filling", "ideal")
Nr=2
Nt=2
Np=2
alpha=0.04
BER_MIMO,_= monte_carlo_ZF(SNR_dB_values, Nr, Nt, Np, alpha, Eb = 1)
#BER_uniform_ideal = monte_carlo(SNR_dB_values, "uniform", "ideal")
plt.semilogy(SNR_dB_values, BER_MIMO, 'o-', color='red', label=('Open MIMO with ideal CSI'))
plt.semilogy(SNR_dB_values, BER_SVD_MIMO, 'o-', color='green', label=('SVD MIMO with water filling and ideal CSI'))
plt.semilogy(SNR_dB_values, BER_SIMO_MRC, 'o-', color='orange', label=('SIMO MRC thoreitical BER'))
#BER_water_filling_LS = monte_carlo(SNR_dB_values, "water_filling", "LS")
#BER_uniform_LS = monte_carlo(SNR_dB_values, "uniform", "LS")
#plt.semilogy(SNR_dB_values, BER_water_filling_LS, '--', color='green', label=(f'BER vs SNR for water filling power allocation with LS CSI'))
#plt.semilogy(SNR_dB_values, BER_uniform_LS, '--', color='red', label=(f'BER vs SNR for uniform power allocation with LS CSI'))

#plt.figure()
#erg_capacity_water_filling = monte_carlo_capacity(SNR_dB_values, "water_filling")
#erg_capacity_uniform = monte_carlo_capacity(SNR_dB_values, "uniform")
#plt.plot(SNR_dB_values, erg_capacity_water_filling, 'o-', color='red',label=('Ergodic Capacity for water filling'))
#plt.plot(SNR_dB_values, erg_capacity_uniform, 'o-', color='orange',label=('Ergodic Capacity for uniform'))
plt.title(f'Bit Error Rate 2 x 2 SVD vs Open MIMO in ideal CSI', fontsize=14, fontweight='bold')
plt.xlabel('SNR ($E_b/N_0$) [dB]', fontsize=12)
plt.ylabel('Bit Error Rate', fontsize=12)
plt.grid(True, which="both", linestyle='--', alpha=0.6)
plt.legend(fontsize=11, loc='best')
save_dir = r"C:\Users\anshu\Digital_Communication\Final\Pilot Estimation\to be pushed\plots"   # or a full path like r"C:\Users\anshu\Desktop\plots"
os.makedirs(save_dir, exist_ok=True)
save_path = os.path.join(save_dir, "svd_mimo_capacity_test7.png")
plt.savefig(save_path, dpi=300, bbox_inches="tight")
plt.show()
