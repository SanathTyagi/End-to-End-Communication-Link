import numpy as np


def energy_division(Eb, Nt,Nr,Np,Tc,alpha):
    #Note: Eb is original energy per bit (no division with Nt).
    E_block = Tc * Eb
    E_pilot_block = alpha * E_block
    E_data_block = (1-alpha) * E_block
    E_pilot_symbol = E_pilot_block /(Np * Nt)
    E_data_symbol = E_data_block /((Tc - Np)*Nt)
    return E_pilot_symbol, E_data_symbol, E_data_block


def frame_division(tx_symbols_3d, y_matrix, Np):
    Nr = np.shape(y_matrix)[1]
    Nt = np.shape(tx_symbols_3d)[1]
    num_blocks = np.shape(y_matrix)[0]
    Tc = np.shape(y_matrix)[2]

    tx_pilot = np.zeros((num_blocks, Nt, Np), dtype=complex)
    tx_data = np.zeros((num_blocks, Nt, Tc - Np), dtype=complex)
    y_pilot = np.zeros((num_blocks, Nr, Np), dtype=complex)
    y_data = np.zeros((num_blocks, Nr, Tc - Np), dtype=complex)

    for i in range(num_blocks):
        tx_sub_matrix = tx_symbols_3d[i, :, :]      # shape = Nt x Tc
        y_sub_matrix = y_matrix[i, :, :]            # shape = Nr x Tc

        # frame division
        tx_pilot[i, :, :] = tx_sub_matrix[:, :Np]       # shape = Nt x Np
        tx_data[i, :, :] = tx_sub_matrix[:, Np:Tc]      # shape = Nt x (Tc - Np)
        y_pilot[i, :, :] = y_sub_matrix[:, :Np]         # shape = Nr x Np
        y_data[i, :, :] = y_sub_matrix[:, Np:Tc]        # shape = Nr x (Tc - Np)

    return tx_pilot, y_pilot, tx_data, y_data



def MIMO_Capacity_Power_Allocation(S ,P, No, Nt, type="water_filling"):
    #Input:
    #P total transmit power
    #sigma_2_n noise variance
    #S num_blocks, r=min(Nr,Nt) continaing singular values.
    sigma_2_n = No
    num_blocks, r = S.shape
    P_i_all = np.zeros((num_blocks, r))
    capacity_all = np.zeros(num_blocks)

    if type == "water_filling":
        for b in range(num_blocks):
            S_block = S[b, :]
            noise_floor = sigma_2_n / (S_block ** 2)
            k = len(S_block)
            while k > 0:
                mu = (1 / k) * (P + np.sum(noise_floor[:k]))
                if mu > noise_floor[k - 1]:
                    break
                k -= 1
            P_i_all[b, :k] = mu - noise_floor[:k]

    elif type == "uniform":
        P_i_all = np.full((num_blocks, r), P / r)

    # Compute capacity for ALL blocks
    for b in range(num_blocks):
        SNR = ((S[b, :] ** 2) * P_i_all[b, :]) / sigma_2_n
        capacity_all[b] = np.sum(np.log2(1 + SNR))

    return P_i_all, capacity_all