These plots includes the three types of computing `Ncal`

### Origonal Method
```
Ncal = np.matmul(G.T,np.matmul(psr.N,G)) #N_TOA-N_par x N_TOA-N_par
NcalInv = np.linalg.inv(Ncal) #N_TOA-N_par x N_TOA-N_par
```

### Origonal Method with Jax
```
Ncal = jnp.matmul(G.T,np.matmul(psr.N,G)) #N_TOA-N_par x N_TOA-N_par
NcalInv = jnp.linalg.inv(Ncal) #N_TOA-N_par x N_TOA-N_par
```

### Modified Method with Jax
```
L = jsc.linalg.cholesky(psr.N)            
A = jnp.matmul(L,G)
del L
Ncal = jnp.matmul(A.T,A)
del A
NcalInv = jnp.linalg.inv(Ncal)

```
![mem_time](https://github.com/Hazboun6/hasasia/assets/139923929/e2954152-3762-4a50-b6c8-d41842f43eba)
![colored_mem_time](https://github.com/Hazboun6/hasasia/assets/139923929/67567fe4-d2fc-46c7-af57-14a8eeebbc64)

Here is a text file containing information on memory usage per line of code when computing `Ncal`:
![meth_mem_time](https://github.com/Hazboun6/hasasia/assets/139923929/e77eb059-bf44-40ad-9bf9-432680741ab0)
