import numpy as np

def LS_estimator(tx_pilot, y_pilot):
    #Args:
    #tx_pilot = num_blocks x Nt x Np
    #y_pilot  = num_blocks x Nr x Np
    #Output: H_hat = num_blocks x Nr x Nt
    Y_p=y_pilot
    X_p = tx_pilot
    X_p_hermitian = np.swapaxes(X_p.conj(), 1, 2)  # (num_blocks, Np, Nt)
    
    H_hat = (Y_p @ X_p_hermitian) @ (np.linalg.inv(X_p @ X_p_hermitian))
    return H_hat