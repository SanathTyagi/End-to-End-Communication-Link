import numpy as np


def rayleigh_block_fading_MIMO(tx_symbols_3d,Nr ,No, Tc):
    #tx_symbols_3d = num_blocks x Nt x Tc
    Nt = np.shape(tx_symbols_3d)[1]
    #block division , fading is same within a block.
    num_blocks = np.shape(tx_symbols_3d)[0]
    y_matrix = np.zeros((num_blocks, Nr, Tc), dtype=complex)
    h_all = np.zeros((num_blocks, Nr, Nt), dtype=complex)
    for i in range(num_blocks):
        x_block = tx_symbols_3d[i,:,:]
        #generate NrxNt rayleigh coeff
        # E{|h|^2}=1 so variance = 1/2.
        rayleigh_coeff_amplitude=np.random.rayleigh(scale=1/np.sqrt(2),size=Nr*Nt)   #variance=1/2  so scale=1/np.sqrt(2)
        rayleigh_coeff_phase=np.random.uniform(low=-np.pi,high=np.pi,size=Nr*Nt)
        h_block=rayleigh_coeff_amplitude*np.exp(rayleigh_coeff_phase*1j)
        h_block = h_block.reshape(Nr,Nt)
        #dim check 
        #y_block = Nr x Tc, h_block = Nr x Nt, x_block = Nt x Tc.
        y_block = h_block @ x_block  

        #store y_block and h_block
        y_matrix[i,:,:] = y_block
        h_all[i,:,:] = h_block
    #complex noise is added to each symbol differently.
    sigma=np.sqrt(No/2)
    noise=np.random.normal(0,sigma,size=num_blocks*Nr*Tc)+(1j*(np.random.normal(0,sigma,size=num_blocks*Nr*Tc)))
    noise = noise.reshape(num_blocks, Nr, Tc)
    y_matrix += noise
    return y_matrix, h_all