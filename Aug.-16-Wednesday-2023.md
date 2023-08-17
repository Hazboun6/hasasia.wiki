# Time Comparison of Matrix Multiplication Functions
![Figure_2](https://github.com/Hazboun6/hasasia/assets/139923929/3fc67661-ff1e-4210-aba7-ff35e9bdd658)

###  Cython Symmetric Product Optimized Function:
```
import numpy as np
cimport cython
cimport numpy as cnp

cnp.import_array()
DTYPE = np.double  

ctypedef cnp.double_t DTYPE_t
cdef extern from "cblas.h":
    double ddot "cblas_ddot"(int N, double *X, int incX, double *Y, int incY)

@cython.boundscheck(False)
@cython.wraparound(False)
def matmul(cnp.ndarray[DTYPE_t, ndim=2] A,cnp.ndarray[DTYPE_t, ndim=2] B):
    cdef Py_ssize_t i,j
    cdef int rows = A.shape[0]
    cdef int cols = B.shape[1]
    cdef cnp.ndarray[DTYPE_t, ndim=2] C 
    C = np.zeros([rows,cols], dtype=DTYPE)
    for i in range(A.shape[0]):
        for j in range(i,B.shape[1]):
            C[i,j] = ddot(A.shape[1], <DTYPE_t*>(A.data + i*A.strides[0]), A.strides[1] // sizeof(DTYPE_t), <DTYPE_t*>(B.data + j*B.strides[1]), B.strides[0] // sizeof(DTYPE_t))
            if i != j:  # Avoid duplicate calculation for diagonal elements
                C[j, i] = C[i, j]
    return C
```


`Numpy.matmul` takes advantage of symmetric matrix multiplication involving `A.T@A` or `A.T@A` so most likely, will be most efficient method for large symmetric matrix multiplication.

