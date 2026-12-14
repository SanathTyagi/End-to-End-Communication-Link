# Maximal Ratio Combining (MRC) for BPSK and M-QAM

Monte Carlo simulation of a **SIMO MRC** receiver over **Rayleigh fading**, validated against **theoretical BER**.

## System Model

For $L$ receive antennas and $N$ transmitted symbols, the received samples and channel coefficients are stored in two $L \times N$ matrices:

```math
\mathbf{Y} = \begin{bmatrix} y_{11} & \cdots & y_{1N} \\ \vdots & \ddots & \vdots \\ y_{L1} & \cdots & y_{LN} \end{bmatrix}, \qquad
\mathbf{H} = \begin{bmatrix} h_{11} & \cdots & h_{1N} \\ \vdots & \ddots & \vdots \\ h_{L1} & \cdots & h_{LN} \end{bmatrix}
```

The fading is **fast and flat** ($T_c = T_s$), so $h$ changes with every symbol. The Rayleigh module is called $L$ times to fill the matrices.

For symbol $x$ (one column of each matrix):

```math
\mathbf{y} = \mathbf{h}x + \mathbf{n}
```

## MRC Module

**1. Weight vector**

```math
\mathbf{w} = \frac{\mathbf{h}}{\lVert\mathbf{h}\rVert} = \frac{1}{\lVert\mathbf{h}\rVert}\begin{bmatrix} h_1 \\ h_2 \\ \vdots \\ h_L \end{bmatrix}
```

**2. Combining**

```math
\tilde{y} = \mathbf{w}^H\mathbf{y} = \frac{\mathbf{h}^H(\mathbf{h}x + \mathbf{n})}{\lVert\mathbf{h}\rVert} = \lVert\mathbf{h}\rVert\,x + \mathbf{w}^H\mathbf{n}
```

**3. ZF normalization**

Combining scales the symbol by $\lVert\mathbf{h}\rVert$. This is removed before **nearest-neighbour detection**:

```math
\hat{y} = \frac{\tilde{y}}{\lVert\mathbf{h}\rVert} = x + \frac{\mathbf{w}^H\mathbf{n}}{\lVert\mathbf{h}\rVert}
```

## BPSK + MRC

### Theoretical BER

Following the convention in my notes, $\text{SNR} = 2E_b/N_0$. Let $g = \lVert\mathbf{h}\rVert^2$, a random variable. The **effective SNR after MRC** is $g \cdot \text{SNR}$, and the conditional BER is:

```math
P_b(g) = Q\left(\sqrt{g \cdot \text{SNR}}\right) = \frac{1}{2}\,\text{erfc}\left(\sqrt{\frac{g \cdot \text{SNR}}{2}}\right)
```

With $L$ antennas, $g$ follows a scaled chi-squared distribution with **$2L$ degrees of freedom**:

```math
f(g) = \frac{g^{L-1}e^{-g}}{(L-1)!}, \qquad g > 0
```

The **average BER** is the expectation over $g$:

```math
\bar{P}_b = \int_0^{\infty} P_b(g)\,f(g)\,dg
```

### Monte Carlo Simulation

1. Generate BPSK symbols with bit energy $E_b$.
2. Pass them through the MRC module.
3. Apply **ML (Maximum Likelihood) detection** on $\text{Re}(\hat{y})$.
4. For each SNR, simulate in batches until the **error threshold of 300** is reached.
5. Compute the theoretical BER at the same SNR.

## M-QAM + MRC

### Pipeline

1. Reshape the coded bits into columns of $k = \log_2 M$ bits.
2. Set the amplitude levels from $E_s$ and $M$.
3. Split each row into two halves and map them to I and Q using **Gray-coded PAM**. The existing QAM module is reused up to here.
4. Pass the complex symbols through the **same MRC module** used for BPSK, including ZF normalization.
5. Apply the **nearest-neighbour rule**, demap the symbols to bits and compute BER.

### Theoretical BER

The **high-SNR approximation**, with $g$ and SNR as defined above, is:

```math
P_b(g) \approx \frac{4}{k}\left(1 - \frac{1}{\sqrt{M}}\right) Q\left(\sqrt{\frac{3k \cdot g \cdot \text{SNR}}{2(M-1)}}\right)
```

The average BER is again the expectation over $g$. The Monte Carlo procedure is the same as for BPSK.

## Results

### 1. BPSK with L = 1, 3, 5

![BPSK MRC BER](BPSK_MRC_L.png)

**BER improves as $L$ increases**, and the simulation **matches theory**.

### 2. 64-QAM with L = 3, 5, 7

![64-QAM MRC BER](64_QAM_MRC_BER_.png)

With modulation fixed, **BER improves as $L$ increases** and matches theory.

### 3. 16, 64 and 256-QAM with L = 5

![16, 64, 256-QAM MRC BER](16_64_256_QAM_MRC_BER_.png)

With $L$ fixed, the comparison against theory shows that the **pipeline generalizes across $M$**.

## Future Work

Having recently covered MIMO, my next project is a comparison of **SIMO MRC vs ZF MIMO vs MMSE MIMO**.
