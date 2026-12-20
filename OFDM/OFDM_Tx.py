import numpy as np
from QAM import QAM_map


def OFDM_Transmitter(tx_data_1d, Es, M=None, modulation_type = "BPSK"):
    #Stage 1: tx_symbols generation
    if modulation_type == "QAM":
        # bits per symbol
        k=int(np.log2(M))
        # bits per I/Q phase
        m=k//2
        # reshaping tx bits
        tx_data_2d=np.reshape(tx_data_1d,(-1,k))
        
        # amplitude level
        A=np.sqrt(3*Es/(2*(M-1)))
        
        # transmitted symbols
        tx_symbols = QAM_map(tx_data_2d, M,A)
    elif modulation_type == "BPSK": 
        tx_symbols = np.sqrt(Es) * (1 - (2 * tx_data_1d))   #doesnt require M.

    #Stage 2: IFFT Pre-Processing
    #S/P conversion 
    ofdm_tx_symbols = np.reshape(tx_symbols, (-1, N))    #meaning tx_symbols length must be in mutliple of N.
    #each row contains ofdm_tx_symbols X0,X1....XN-1.
    
    #IFFT
    ofdm_tx_samples = np.fft.ifft(ofdm_tx_symbols, axis=-1, norm="ortho")   #norm ortho implies scaling of 1/sqrtN.
    #axis = -1 implies the ifft points to be pciked from last axis while keeping the first axis like vectoried
    #shape of ofdm_tx_samples num_ofdm_samples x N.


        