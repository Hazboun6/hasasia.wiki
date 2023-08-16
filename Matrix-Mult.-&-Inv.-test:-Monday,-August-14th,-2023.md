This plot is Time vs the dimension of the pseudo covariance matrix. It is a randomly generated matrix with all the properties of a covariance matrix: square, symmetric, invertible, and positive semi-definite(all positive eigenvalues). 
![dim_time](https://github.com/Hazboun6/hasasia/assets/139923929/00ca4795-521a-4a89-b82b-650a3f23e44a)

Here is how the pseudo covariance matrix is generated:
```
def generate_random_spd_matrix(n):
    random_matrix = np.random.rand(n, n)
    symmetric_matrix = (random_matrix + random_matrix.T) / 2
    eigenvalues, _ = np.linalg.eig(symmetric_matrix)
    min_eigenvalue = min(eigenvalues)
    if min_eigenvalue < 0:
        adjustment = np.identity(n) * (-min_eigenvalue + 1e-6)
        spd_matrix = symmetric_matrix + adjustment
    else:
        spd_matrix = symmetric_matrix
    return spd_matrix
```

**Matrix Mult.** is calculated via numpy matrix multiplication(@) and inversion:
``` 
Ncal = G.T@C@G
NcalInv = np.linalg.inv(Ncal)
```

**Chol. of Ncal** is calculated via a Cholesky Decomposition of `Ncal`:
```
Ncal = G.T@C@G
L = np.linalg.cholesky(Ncal)
inv_L = np.linalg.inv(L)
NcalInv = inv_L.T@inv_L
```

**Chol. at Covariance** is calculated via a Cholesky Decomposition of the covariance matrix:
```
L = sc.linalg.cholesky(CC) #uses sc, not numpy to get upper triangular matrix
A = L@G
Ncal = A.T@A
NcalInv = np.linalg.inv(Ncal)
```

The corresponding ones are computed using the same code, but using `Jax.numpy` and `Jax.scipy` instead.


All methods for computation was equivalent mathematically.