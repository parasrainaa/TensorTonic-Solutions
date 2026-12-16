# Outer Product

The **outer product** of two vectors forms a matrix by multiplying every element of the first vector by every element of the second. The vectors can have different lengths because each one determines a separate dimension of the result.

## How two vectors form a matrix

A vector with two elements supplies the row factors, and a vector with three elements supplies the column factors.

$$
a=\begin{bmatrix}2\\-1\end{bmatrix}
$$

$$
b=\begin{bmatrix}3&0&4\end{bmatrix}
$$

The first row is twice the second vector. The second row reverses the sign of each value in that vector.

$$
C=\begin{bmatrix}6&0&8\\-3&0&-4\end{bmatrix}
$$

The zero in the second vector makes an entire column zero. A zero in the first vector would make an entire row zero.

## How the outer product differs from a dot product

A **dot product** pairs elements at matching positions and adds the products together. It requires equal lengths and produces a single number.

An outer product keeps every pair separate. For vectors of lengths $M$ and $N$, the result has $M$ rows and $N$ columns. Each output entry depends on just two input values, so the threads computing different entries can work independently.

## How threads reuse input values

The starter code uses blocks of $16 \times 16$ threads. A full block covers 256 output entries, yet it needs only 16 distinct positions from each input vector.

Threads along the same row use the same value from the first vector. Threads down the same column use the same value from the second vector.

That gives 32 distinct input positions and 512 uses of those values across the block. The number of memory transactions depends on how the GPU combines requests and which values it already has in cache.