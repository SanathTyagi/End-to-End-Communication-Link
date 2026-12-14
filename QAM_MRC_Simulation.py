import numpy as np
from Rayleigh import Rayleigh_Channel
import math
import matplotlib.pyplot as plt
from scipy.integrate import quad
from scipy.special import erfc
from QAM import PAM_table, QAM_table, QAM_map, Nearest_Neighbour
from BPSK_MRC_Simulation import MRC


def QAM_MRC(coded_bits, M, Es,SNR_dB, L):
    '''Args:
    coded_bits: either after channel coding (convolutional coding) or directly after source coding.
    M: modulation order. Limited to even QAMs in this simulation.
    Es: energy per symbol, Es is set to 1 during the SNR estimation.
    SNR_dB: signal-to-noise ratio in dB.
    Working:
    1. Reshape coded_bits into 2-D.
    2. Decide the amplitude level A.
    3. Make symbols with QAM_map (Gray coding).
    4. Add MRC Combining.
    5. Nearest-neighbour estimation for each received complex value r.
    Returns:
    received_coded_bits_2d.
    '''
    # bits per symbol
    k=int(np.log2(M))
    # bits per I/Q phase
    m=k//2
    
    # relation between Eb and Es
    Eb=Es/k
    # reshaping coded bits
    k=int(np.log2(M))
    coded_bits_2d=np.reshape(coded_bits,(-1,k))

    # amplitude level
    A=np.sqrt(3*Es/(2*(M-1)))

    # transmitted symbols
    transmitted_symbols = QAM_map(coded_bits_2d, M,A)
    No_transmitted_symbols=len(transmitted_symbols)

    #MRC Combining
    y_tilda = MRC(transmitted_symbols, L, No_transmitted_symbols, SNR_dB,M,Eb)

    # receiver
    # Output of MRC: y_tilda: 1d array that contains complex values I+jQ.
    # thinking of making a dict whose key will contain the constellation bits, and whose value would contain
    # |r-(I_org+Q_org)|
    # finally pick the value by argmin.
    #qam dict:dict with key='0000', value=-A-jA.
    qam_dict=QAM_table(m, A)
    received_keys = []                      
    for r in y_tilda:               
        key = Nearest_Neighbour(qam_dict, r)
        received_keys.append(key)

    #received_keys=['0000', '0001'......]
    rows=[]
    for s in received_keys:
        rows.append(list(s))
    #rows a list: [['0','0','0','0'], ['0','0','0','1'].....]
    #then convert this rows into a 2d array
    #received_coded_bits_2d=[[0,0,0,0], [0,0,0,1].....]
    received_coded_bits_2d = np.array(rows, dtype=int)
    return received_coded_bits_2d


#theory BER for QAM MRC
def BER_QAM_MRC_theory(SNR_dB, L, M):
    SNR_prof=2*(10**(SNR_dB/10))
    k=np.log2(M)
    def integrand(g):
        #high SNR approximation ber_qam
        ber_qam = (4 / k) * (1 - (1 / np.sqrt(M))) * 0.5 * erfc(np.sqrt(3 * k * g * SNR_prof / (2* 2 * (M - 1))))
        pdf_g=(1/(math.factorial(L-1))) * (g**(L-1)) * np.exp(-g)
        return ber_qam*pdf_g

    #Integrating the product from 0 to inf.
    avg_ber,_= quad(integrand, 0, np.inf)
    return avg_ber

def monte_carlo_qam_mrc(L,SNR_dB_values,M,threshold_errors=300, batch_size=2400, max_bits=10_000_000):
    k = int(np.log2(M))
    Es=1
    Eb = 1/k                                   # Es = k*Eb = 1
    num_points = len(SNR_dB_values)
    BER_Simulated = np.zeros(num_points)
    BER_theory = np.zeros(num_points)

    for j, SNR_dB in enumerate(SNR_dB_values):
        errors = 0
        i = 1
        while (i > 0):
            coded_bits = np.random.choice([0, 1], size=batch_size)
            assert len(coded_bits) % k == 0, f"coded_bits length must be a multiple of k={k}"
            coded_bits_2d = coded_bits.reshape(-1, k)
            length = i*batch_size
            received_coded_bits_2d = QAM_MRC(coded_bits, M, Es,SNR_dB, L)
            errors += np.sum(coded_bits_2d != received_coded_bits_2d)
            if errors >= threshold_errors or length >= max_bits:
                break
            i += 1
        BER = errors/length
        BER_Simulated[j] = BER
        BER_theory[j]=BER_QAM_MRC_theory(SNR_dB, L, M)
        print(f'SNR dB: {SNR_dB} for L: {L} {BER_Simulated[j]}, {BER_theory[j]}')

    return BER_Simulated, BER_theory

np.random.seed(0)
SNR_dB_values = np.arange(0, 10, 1)
L=4
M=64 
plt.figure(figsize=(10, 6), dpi=150)
for M,L,color in [(64,3,'tab:blue'),(64,5,'tab:green'), (64,7,'tab:red')]:
    sim, theory = monte_carlo_qam_mrc(L,SNR_dB_values,M)
    plt.semilogy(SNR_dB_values, sim, 'o-', color=color, label=f'{M}-QAM MRC with L={L}')
    plt.semilogy(SNR_dB_values, theory, '--', color=color, label=f'theory with L={L}')

plt.title(f'BER for differnt QAM with {L} MRC Branch', fontsize=14, fontweight='bold')
plt.xlabel('SNR ($E_b/N_0$) [dB]', fontsize=12)
plt.ylabel('Bit Error Rate (BER)', fontsize=12)
plt.grid(True, which="both", linestyle='--', alpha=0.6)
plt.legend(fontsize=11, loc='best')
plt.savefig('64_QAM_MRC_357_BER_.png', dpi=150, bbox_inches='tight')
plt.show()