import numpy as np
import math
import matplotlib.pyplot as plt
from scipy.integrate import quad
from scipy.special import erfc
from BPSK_MRC_Simulation import monte_carlo_mrc, thoery_bpsk_mrc_ber, MRC


#Nt = number of Tx Antenna
#Nr = number of Rx Antenna
def MIMO(transmitted_symbols, Nr, Nt, SNR_dB,Eb, dt):
    Eb = Eb/Nt
    No = Eb/(10**(SNR_dB/10))
    
    #power discussion
    #transmitted power = P
    #transmitted symbols power per Tx antenna = P/Nt
    #energy E/np.sqrt(Nt).
    transmitted_symbols=transmitted_symbols/np.sqrt(Nt)
    #1. Aranging transmitted symbols in 2d matrix such that number of rows=Nt
    #and each column is picked during operation.
    transmitted_symbols = np.reshape(transmitted_symbols, (Nt, -1))
    # let N be columns of transmitted_symbols
    N = np.shape(transmitted_symbols)[1]   #1 gives number of col and 0 gives number of rows
    #2. For each column pass the transmitted_symbols_col through multiplication with H and addition with n.
    #y_matrix stores the each column result
    y_matrix = np.zeros((Nr,N), dtype=complex)
    #storing H for channel estimation
    H_all = np.zeros((N,Nr,Nt), dtype=complex)
    for i in range(N):
        #each x column
        x=transmitted_symbols[:,i]
        #generating H channel matrix for each column.
        rayleigh_coeff_amplitude=np.random.rayleigh(scale=1/np.sqrt(2),size=Nr*Nt)   #variance=1/2  so scale=1/np.sqrt(2)
        rayleigh_coeff_phase=np.random.uniform(low=-np.pi,high=np.pi,size=Nr*Nt)
        rayleigh_coeff=rayleigh_coeff_amplitude*np.exp(rayleigh_coeff_phase*1j)
        H_matrix=np.reshape(rayleigh_coeff, (Nr,Nt))
        
        #generating noise vector at Rx Antenna only.
        sigma=np.sqrt(No/(2*dt)) #will be set further
        n=np.random.normal(0,sigma,size=Nr)+(1j*(np.random.normal(0,sigma,size=Nr)))
        
        #making of y_column
        #x = Nt x 1 
        #H = Nr x Nt
        #n = Nr x 1
        #y = Nr x 1
        y = (H_matrix@x) + n
        y_matrix[:,i] = y
        H_all[i]=H_matrix
    return y_matrix, H_all

def ZF_Receiver_MIMO(y_data, H_hat):
    # y_data shape: (num_blocks, Nr, Tc - Np)
    # H_hat  shape: (num_blocks, Nr, Nt)

    
    #Conjugate Transpose of 3D tensor num_block, Nr, Nt.
    #take conj then keep axis 0 and swap axis 1 and 2.
    H_matrix_hermitian = np.swapaxes(H_hat.conj(), 1, 2)    #shape num_blocks, Nt, Nr

    # Matrix operation in 3D tensor (num_blocks, Nt, Nr) @ (num_blocks, Nr, Nt) -> (num_blocks, Nt, Nt)
    #inside a loop from 0 to num_blocks-1 runs with A[b] @ B[b] stored in C[b].
    #if num_blocks of A and B are not same = ValueError
    H_matrix_hermitian_H = H_matrix_hermitian @ H_hat   #shape (num_blocks, Nt, Nt)

    H_matrix_hermitian_H_inv = np.linalg.inv(H_matrix_hermitian_H) #shape (num_blocks, Nt, Nt)

    # 4. 3d tensor @  (num_blocks, Nt, Nt) @ (num_blocks, Nt, Nr) -> (num_blocks, Nt, Nr)
    F_ZF = H_matrix_hermitian_H_inv @ H_matrix_hermitian

    
    # 3d tensor @ operation (num_blocks, Nt, Nr) @ (num_blocks, Nr, Tc - Np) -> (num_blocks, Nt, Tc - Np)
    estimated_symbols = F_ZF @ y_data

    return estimated_symbols

def MMSE_Receiver_MIMO(y_data, H_hat, Nr, Nt, Eb,SNR_dB):
    # y_data shape: (num_blocks, Nr, Tc - Np)
    # H_hat  shape: (num_blocks, Nr, Nt)
    
    #Making of No
    No = Eb/(10**(SNR_dB/10))
    #BPSK Modulation: Eb is avg energy per symbol/bit so P=Eb
    P_d=Eb

    H_matrix_hermitian = np.swapaxes(H_hat.conj(), 1, 2)  # (num_blocks, Nt, Nr)
    # 3d tensor + 2d matrix , 2d matrix is treated as (1,Nr,Nr) during each block operation.
    #np.linalg.inv also acts block wise
    inverse_matrix = np.linalg.inv((P_d * (H_hat @ H_matrix_hermitian)) + No*np.identity(Nr))
    C_H = P_d * (H_matrix_hermitian @ inverse_matrix)     # (num_blocks, Nt, Nr)
    estimated_symbols = C_H @ y_data                      # (num_blocks, Nt, Tc - Np)
    return estimated_symbols
        
    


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



def monte_carlo_ZF(SNR_dB_values, Nr, Nt, Eb = 1, dt = 1):
    num_points = len(SNR_dB_values)
    BER_Practical = np.zeros(num_points)
    BER_theory = np.zeros(num_points)
    #Monte Carlo Parameters
    batch_size = 800
    max_bits = 10_000_000
    threshold_errors = 500

    #For Each SNR point
    for j, SNR_dB in enumerate(SNR_dB_values):
        errors = 0
        i = 1
        while i > 0:
            transmitted_bits = np.random.choice([0, 1], size=batch_size)
            length = i * batch_size
            #BPSK Modulation
            transmitted_symbols = np.sqrt(Eb) * (1 - (2 * transmitted_bits))


            #MIMO 
            y_matrix, H_all = MIMO(transmitted_symbols, Nr, Nt, SNR_dB,Eb, dt)

            #ZF Receiver
            estimated_symbols = ZF_Receiver_MIMO(y_matrix, H_all, Nr, Nt, y_matrix.shape[1])
            estimated_bits = np.where(np.real(estimated_symbols) >= 0,0,1)
            errors += np.sum(estimated_bits != np.reshape(transmitted_bits, (Nt, -1)))

            #Break condition for loop
            if errors >= threshold_errors or length >= max_bits:
                break
            i += 1
        #Although we have computed Symbol errors but since we are using BPSK Modulation, Symbol errors = Bit errors.
        BER = errors / length
        BER_Practical[j] = BER
        
        # Theoretical BER for BPSK + Nr-Nt+1 Multiple Receiving Antenna System
        BER_theory[j] = thoery_bpsk_mrc_ber(SNR_dB, Nr-Nt+1)
        print(f'SNR {SNR_dB} done! BER_Prac = {BER_Practical[j]}, BER_Theory = {BER_theory[j]}')
        
    return BER_Practical, BER_theory



def monte_carlo_MMSE(SNR_dB_values, Nr, Nt, Eb = 1, dt = 1):
    Eb = Eb / Nt
    num_points = len(SNR_dB_values)
    BER_Practical = np.zeros(num_points)
    #Monte Carlo Parameters
    batch_size = 800
    max_bits = 10_000_000
    threshold_errors = 500

    #For Each SNR point
    for j, SNR_dB in enumerate(SNR_dB_values):
        errors_MMSE = 0
        i = 1
        while i > 0:
            transmitted_bits = np.random.choice([0, 1], size=batch_size)
            length = i * batch_size
            #BPSK Modulation
            transmitted_symbols = np.sqrt(Eb) * (1 - (2 * transmitted_bits))


            #MIMO 
            y_matrix, H_all = MIMO(transmitted_symbols, Nr, Nt, SNR_dB,Eb, dt)

            #MMSE Receiver
            estimated_symbols_MMSE = MMSE_Receiver_MIMO(y_matrix, H_all, Nr, Nt, Eb,SNR_dB, y_matrix.shape[1])
            estimated_bits_MMSE = np.where(np.real(estimated_symbols_MMSE) >= 0,0,1)
            errors_MMSE += np.sum(estimated_bits_MMSE != np.reshape(transmitted_bits, (Nt, -1)))


            #Break condition for loop
            if errors_MMSE >= threshold_errors or length >= max_bits:
                break
            i += 1
        #Although we have computed Symbol errors but since we are using BPSK Modulation, Symbol errors = Bit errors.
        BER = errors_MMSE / length
        BER_Practical[j] = BER
        
        print(f'SNR {SNR_dB} done! BER_Prac = {BER_Practical[j]}')
        
    return BER_Practical


if __name__ == "__main__":
  SNR_dB_values=np.arange(0, 15, 1)
  plt.figure(figsize=(10, 6), dpi=150)
  Nr, Nt = 2, 2
  Simulated, Theory = monte_carlo_ZF(SNR_dB_values, Nr, Nt)
  Simulated_MMSE = monte_carlo_MMSE(SNR_dB_values, Nr, Nt)
  Simulated_SIMO, Theory_SIMO = monte_carlo_mrc(Nr, SNR_dB_values)
  plt.semilogy(SNR_dB_values, Simulated_MMSE, 'o-', color='green', label=(f'Simulated {Nr} x {Nt} MIMO with MMSE Receiver'))
  plt.semilogy(SNR_dB_values, Simulated, 'o-', color='red', label=(f'Simulated {Nr} x {Nt} MIMO with ZF Receiver'))
  plt.semilogy(SNR_dB_values, Theory, '--', color='red', label=(f'Theory {Nr} x {Nt} MIMO with ZF Receiver'))
  plt.semilogy(SNR_dB_values, Simulated_SIMO, 'o-', color='blue', label=(f'Simulated {Nr} x 1 SIMO'))
  plt.semilogy(SNR_dB_values, Theory_SIMO, '--', color='blue', label=(f'Theory {Nr} x 1 SIMO'))
  plt.title(f'Bit Error Rate SIMO vs ZF MIMO vs MMSE MIMO', fontsize=14, fontweight='bold')
  plt.xlabel('SNR ($E_b/N_0$) [dB]', fontsize=12)
  plt.ylabel('Bit Error Rate (BER)', fontsize=12)
  plt.grid(True, which="both", linestyle='--', alpha=0.6)
  plt.legend(fontsize=11, loc='best')
  plt.savefig('SIMO_MIMO_ZF_MMSE.png', dpi=150, bbox_inches='tight')
  plt.show()

