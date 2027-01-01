import numpy as np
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

def MMSE_Receiver_MIMO(y_data, H_hat, Nr, Nt, Es, No):
    # y_data shape: (num_blocks, Nr, Nd)  num_blocks = B*N
    # H_hat  shape: (num_blocks, Nr, Nt)

    # Average symbol power per transmit antenna
    P_d = Es / Nt

    H_matrix_hermitian = np.swapaxes(H_hat.conj(), 1, 2)  # (num_blocks, Nt, Nr)

    # (num_blocks, Nr, Nr) + (Nr, Nr)
    inverse_matrix = np.linalg.inv((P_d * (H_hat @ H_matrix_hermitian)) + No * np.identity(Nr))

    C_H = P_d * (H_matrix_hermitian @ inverse_matrix)     # (num_blocks, Nt, Nr)
    estimated_symbols = C_H @ y_data                      # (num_blocks, Nt, Nd)
    return estimated_symbols

