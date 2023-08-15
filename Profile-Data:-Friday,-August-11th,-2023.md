# Folder Containing Memory and Time Profile Text Files
[Profile_Data_KG.zip](https://github.com/Hazboun6/hasasia/files/12346833/Profile_Data_KG.zip)

Conclusion:

Some regions to improve the speed of Hasasia.sensitivity.py include the matrix inversion and matrix multiplication found in the `NcalInv()` function. Something interesting to note is the matrix multiplication of `G.T @ psr.N @ G` uses roughly the same amount of memory as the matrix inversion of `Ncal`. This data can be found under "NcalInv_mem.txt." Another region where the code could be optimized is within the function `corr_from_psd()`. Specifically, at `integrand = np.matmul(tm,np.conjugate(tm.T))`. Again, we see that matrix multiplication is using up a lot of RAM. This data can be found under "corr_from_psd_mem.txt."