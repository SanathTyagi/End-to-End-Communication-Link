import numpy as np
from QAM import QAM_map, Nearest_Neighbour, QAM_table
import math
from scipy.integrate import quad
from scipy.special import erfc

def tx_symbol_generation(tx_bits_1d, Es, SNR_dB, modulation_type = "BPSK", M=None):
    if modulation_type == "QAM":
        # bits per symbol
        k=int(np.log2(M))
        # bits per I/Q phase
        m=k//2
        # reshaping tx bits
        tx_bits_2d=np.reshape(tx_bits_1d,(-1,k))

        # amplitude level
        A=np.sqrt(3*Es/(2*(M-1)))
        # transmitted symbols
        tx_symbols = QAM_map(tx_bits_2d, M,A)
        #No computation
        Eb = Es/k
        SNR_linear=10**(SNR_dB/10)
        No=Eb/SNR_linear

    elif modulation_type == "BPSK":
        tx_symbols = np.sqrt(Es) * (1 - (2 * tx_bits_1d))   #doesnt require M.
        #No computation
        SNR_linear=10**(SNR_dB/10)
        No=Es/SNR_linear

    return tx_symbols, No

def OFDM_Tx(tx_bits_1d, Es,L ,SNR_dB, N, modulation_type = "BPSK",M=None):
    #Stage 1: tx_symbols generation and No Computation
    if modulation_type == "BPSK":
        tx_symbols, No = tx_symbol_generation(tx_bits_1d, Es, SNR_dB, "BPSK")
    elif modulation_type =="QAM":
        tx_symbols, No = tx_symbol_generation(tx_bits_1d, Es, SNR_dB, "QAM",M)

    #Stage 2: IFFT Pre-Processing
    #S/P conversion

    ofdm_tx_symbols = np.reshape(tx_symbols, (-1, N))    #meaning tx_symbols length must be in mutliple of N.
    #each row contains ofdm_tx_symbols X0,X1....XN-1.
    #IFFT
    ofdm_tx_samples = np.fft.ifft(ofdm_tx_symbols, axis=-1, norm="ortho")   #norm ortho implies scaling of 1/sqrtN.
    #axis = -1 implies the ifft points to be pciked from last axis while keeping the first axis like vectoried
    #shape of ofdm_tx_samples num_ofdm_samples x N.


    #Stage 3 Adding CP to each block
    #Length of CP fixed to Lc = L - 1. (will vary the knob in future simulations).
    Lc = L-1
    CP = ofdm_tx_samples[:,-Lc:]    #tail slice Lc = X(N-Lc),......X(N-1)  #shape num_ofdm_symbols,Lc.
    ofdm_tx_samples = np.concatenate((CP,ofdm_tx_samples), axis=1)   #for each row add columns , axis=1.
    #updated shape num_ofdm_symbols, (Lc + N).

    #P/S Conversion using Mux, Here np.reshape is used
    ofdm_tx_samples_1d = np.reshape(ofdm_tx_samples, -1)

    return ofdm_tx_samples_1d, No


#Stage 4 Fading and Noise (Frequency Selective Fading)
#pass through fading

def frequency_selective_fading(x, L, No):
    #transmitted samples x length = N.
    #Channels taps  = L (fixed).
    #consider uniform power division among among channel taps
    pdp_individual = 1/L  #total power is normalized to 1 so no channel active gain.
    pdp = np.full(L, pdp_individual)
    N = len(x)

    #h generation complex gaussian with total power = P_l.
    h = np.random.normal(0, np.sqrt(pdp/2), size = L) + 1j*(np.random.normal(0, np.sqrt(pdp/2), size = L))
    y_full = np.convolve(x, h, mode='full')
    #full mode gives total length = N+L-1 where N=length of x , L=channel taps(length of h) further we only need 
    #y(0),....y(N-1) so slicing of first N of y_full. and during this convolution consider x(n) = 0 n<0  (causal)
    y = y_full[:N]

    #complex noise addition
    n = np.random.normal(0, np.sqrt(No/2), size = N) + 1j*(np.random.normal(0, np.sqrt(No/2), size = N))
    y = y + n

    #for array computation
    y = np.array(y)
    h = np.array(h)
    return y, h

#to be checked zero noise case where both ZF= MMSE.
def ZF_Equalizer_OFDM(ofdm_rx_symbols, H):
    #shape ofdm_rx_symbols = num_ofdm_symbols, N, each row Y(k) k=0,1,2....N-1. 
    #shape H = N (1d)
    X_hat = ofdm_rx_symbols / H     #for each row, perform Y(k)/H(k) for all k.
    return X_hat

def MMSE_Equalizer_OFDM(ofdm_rx_symbols, H, No, Es):
    #shape ofdm_rx_symbols = num_ofdm_symbols, N, each row Y(k) k=0,1,2....N-1. 
    #shape H = N (1d)
    #general expression
    #sigma_2_n = noise power = complex noise power = No
    sigma_2_n = No
    W = np.conj(H) / ((np.abs(H)**2) + (sigma_2_n/Es))
    X_hat = ofdm_rx_symbols * W
    return X_hat



def OFDM_Rx(ofdm_rx_samples_1d, h, N, Es, No, modulation_type = "BPSK", equalizer_type ="ZF", M=None):


    #Stage 5 Rx FFT Processing
    #S/P Conversion
    L = len(h)
    Lc = L-1
    ofdm_rx_samples = np.reshape(ofdm_rx_samples_1d, (-1, N+Lc))

    #CP Removal
    ofdm_rx_samples = ofdm_rx_samples[:, -N:]   #for each row tail slice the last N columns.

    #FFT
    ofdm_rx_symbols = np.fft.fft(ofdm_rx_samples, axis = -1, norm="ortho")
    #ortho norm at fft ensures 1/sqrtN scaling of IFFT gets cancelled and we get clean Y0,Y1...YN-1.


    #Stage 6 Equalization
    #h is 1d and has length of L, we append zeros such that its length becomes N and further takes its fft.
    H  = np.fft.fft(h, n=N)
    #Equalization is computed in f domain so we take fft of h to.
    if equalizer_type == "ZF":
        X_hat = ZF_Equalizer_OFDM(ofdm_rx_symbols, H)
    elif equalizer_type == "MMSE":
        X_hat = MMSE_Equalizer_OFDM(ofdm_rx_symbols, H, No, Es)

    #Stage 7 Detection
    #P/S Conversion
    X_hat = np.reshape(X_hat, -1)

    if modulation_type == "BPSK":
        estimated_bits_1d = np.where(np.real(X_hat) >= 0, 0, 1)
    elif modulation_type =="QAM":
        # bits per symbol
        k=int(np.log2(M))
        # bits per I/Q phase
        m=k//2
        # amplitude level
        A=np.sqrt(3*Es/(2*(M-1)))
        # |r-(I_org+Q_org)|
        # finally pick the value by argmin.
        #qam dict:dict with key='0000', value=-A-jA.
        qam_dict=QAM_table(m, A)
        received_keys = []
        for r in X_hat:
            key = Nearest_Neighbour(qam_dict, r)
            received_keys.append(key)
        #received_keys=['0000', '0001'......]
        rows=[]
        for s in received_keys:
            rows.append(list(s))
        #rows a list: [['0','0','0','0'], ['0','0','0','1'].....]
        #then convert this rows into a 1d for error comparison
        estimated_bits_1d = np.array(rows, dtype=int).ravel()

    return estimated_bits_1d

def thoery_OFDM_BER(SNR_dB, modulation_type = "BPSK", M=None):
    #NOTE :The Channel Gain is normalized to 1 for simulation purpose, due to this reason we dont include L in SNR_eff term.
    #We are using fft with 1/sqrtN scaling , this makes noise power after fft = No (N gets cancelled due to the scaling factor).
    #In f domain we write Power of W(k) = No for all k.
    SNR_notes=2*(10**(SNR_dB/10))    #SNR_notes = 2Eb/No.
    if modulation_type == "BPSK":
        def integrand_bpsk(a):
            q_function = 0.5*erfc(np.sqrt(((a**2)*SNR_notes)/2))
            pdf_a = 2*a*np.exp(-(a**2))   #rayleigh distribution with unit variance, component variance in I and Q = 1/2.
            return q_function * pdf_a
        ber,_ = quad(integrand_bpsk, 0, np.inf)
        return ber
    elif modulation_type =="QAM":
        k =int(np.log2(M))
        def integrand_qam(a):
            #high SNR approximation ber_qam + fading(a**2) + effecitve SNR
            ber_qam = (4/k)*(1-1/(np.sqrt(M))) * 0.5 * erfc(np.sqrt((3*k*(a**2)*SNR_notes)/(4*(M-1))))
            pdf_a = 2*a*np.exp(-(a**2))   #rayleigh distribution with variance = 1/2.
            return ber_qam * pdf_a
        ber,_ = quad(integrand_qam, 0, np.inf)

    return ber