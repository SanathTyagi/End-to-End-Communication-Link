import numpy as np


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
    return y, h
    
    