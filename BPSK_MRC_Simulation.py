import numpy as np
from Rayleigh import Rayleigh_Channel
import math
import matplotlib.pyplot as plt
from scipy.integrate import quad
from scipy.special import erfc


def MRC(transmitted_symbols, L, N, SNR_dB,M,Eb):
    #Args:
    #Transmitted_symbols: scaler 1d array
    #L Number of receiving antenna at receiver.
    #N Number of transmitted symbols, currently now at each symbol we generate a new h,(Ts=Tc, fast+flat fading).
    #Eb Avg energy per bit


    #1. Made two 2d matrix such that  y_matrix stores y in the form rows=L(number of receiving antenna) and columns stores symbols (N).
    #h_matrix stores h in the form rows=L and columns=N, basically for every symbol there is a new h and for every antenna there is a new h.
    y_matrix=np.zeros((L,N),dtype=complex)
    h_matrix=np.zeros((L,N),dtype=complex)
    for i in range(L):
        y_matrix[i,:], h_matrix[i,:] = Rayleigh_Channel(transmitted_symbols,1, M, SNR_dB, Eb, 1)

    #2. We pick each column and perform w_H@y_col and store it in y_tilda[j] repeated for all column and stored it in y_tilda
    y_tilda=np.zeros(N, dtype=complex)
    for j in range(N):
        #pick j_th column h and y.
        h_col = h_matrix[:,j]
        y_col = y_matrix[:,j]

        #Maximal Ratio Combining w vector
        w=h_col/np.linalg.norm(h_col)    #w=h/|h|   np.linalg.norm(h)   gives norm of h vector 
        #if w is a 1d array  w_hermitian=np.conj(w)
        #in this case w is a 2d matrix (L,1)-column vector
        #computing w_hermitian 
        w_H=w.conj().T
        

        #performing y_tilda=w_H.y
        #w_H shape=(1,L)  and y_col shape=(L,1) result y_tilda=(1,1) 2d matrix
        #but y_tilda is a 1d array , so we use .item() to equate 2d matrix result into 1d array.
        # Expanding y = h*s + n:
        #   y_tilda = (1 / ||h||) * (h^H @ h)*s + (1 / ||h||) * (h^H @ n)
        #   Since h^H @ h = ||h||^2, this simplifies to:
        #   y_tilda = ||h|| * s + n_tilda  
        y_tilda[j] = (w_H @ y_col).item()
        # Gain Normalization / SIMO Zero-Forcing (ZF) Equalization:
        # Multi-level constellations (e.g., 16-QAM) have fixed amplitude thresholds (+/-A, +/-3A).
        # Leaving s scaled by ||h|| shifts inner/outer symbols across decision boundaries,
        # causing an irreducible error floor in Nearest-Neighbor detection.
        # Dividing by ||h|| restores unit channel gain: y_eq = s + (n_tilda / ||h||)
        y_tilda[j]=y_tilda[j]/np.linalg.norm(h_col)

        #return y_tilda 1d array which is further used as received voltage level.
    return y_tilda


def thoery_bpsk_mrc_ber(SNR_dB, L):
    SNR_prof=2*(10**(SNR_dB/10))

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


def monte_carlo_mrc(L, SNR_dB_values, M=2, Eb=1):
    num_points = len(SNR_dB_values)
    BER_Practical = np.zeros(num_points)
    BER_theory = np.zeros(num_points)

    #Monte Carlo Parameters
    batch_size = 2400
    max_bits = 10_000_000
    threshold_errors = 300

    #For Each SNR point
    for j, SNR_dB in enumerate(SNR_dB_values):
        errors = 0
        i = 1
        while i > 0:
            transmitted_bits = np.random.choice([0, 1], size=batch_size)
            length = i * batch_size
            #BPSK Modulation
            transmitted_symbols = np.sqrt(Eb) * (1 - (2 * transmitted_bits))
            #MRC Combining
            y_tilda = MRC(transmitted_symbols, L, batch_size, SNR_dB, M, Eb)

            #ML Detection
            # Symbol detection
            estimated_symbols = np.where(np.real(y_tilda) >= 0, 1 * np.sqrt(Eb), (-1) * np.sqrt(Eb))
            errors += np.sum(transmitted_symbols != estimated_symbols)
            #Break condition for loop
            if errors >= threshold_errors or length >= max_bits:
                break
            i += 1
        #Although we have computed Symbol errors but since we are using BPSK Modulation, Symbol errors = Bit errors.
        BER = errors / length
        BER_Practical[j] = BER
        
        # Theoretical BER for BPSK + L Multiple Receiving Antenna System
        BER_theory[j] = thoery_bpsk_mrc_ber(SNR_dB, L)
        print(f'SNR {SNR_dB} done! for L={L}')
        
    return BER_Practical, BER_theory



# run & plot L= 1, 3, 5 for SNR_dB 0 to 9dB.
if __name__ == "__main__":
    SNR_dB_values=np.arange(0, 10, 1)
    plt.figure(figsize=(10, 6), dpi=150)
    for L, color in [(1, 'tab:red'), (3, 'tab:blue'),(5, 'tab:green')]:
        Simulated, Theory = monte_carlo_mrc(L, SNR_dB_values)
        plt.semilogy(SNR_dB_values, Simulated, 'o-', color=color, label=(f'Simulated for L={L}'))
        plt.semilogy(SNR_dB_values, Theory, '--', color=color, label=(f'Theory for L={L}'))

    plt.title(f'Bit Error Rate Comparison MRC Practical vs Theory for different L', fontsize=14, fontweight='bold')
    plt.xlabel('SNR ($E_b/N_0$) [dB]', fontsize=12)
    plt.ylabel('Bit Error Rate (BER)', fontsize=12)
    plt.grid(True, which="both", linestyle='--', alpha=0.6)
    plt.legend(fontsize=11, loc='best')
    plt.savefig('BPSK_MRC_L.png', dpi=150, bbox_inches='tight')
    plt.show()