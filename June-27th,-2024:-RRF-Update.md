## RRF Introduction and Implementation ##
Before the start of summer term 2024, the beginning implementation of the rank reduced formalism for the PTA likelihood was unsuccessful. The first attempt of the timing model marginalization was derived incorrectly, leading to imaginary characteristic strain values. Early this week, the timing model marginalization over the Fourier coefficients was derived correctly. The analytical solution was found within the following document [here](https://arxiv.org/pdf/1202.5932). 

Attached is a PDF file that are notes walking through the derivation and how the results are used to create a inverse noise transmission function. 
[TTM_Rank_Reduced_Formalism.pdf](https://github.com/user-attachments/files/16021943/TTM_Rank_Reduced_Formalism.pdf)

The purpose of developing the ranked reduced formalism for the PTA likelihood is to reduce the computational costs required to calculate the characteristic strain of a given population of pulsars used by *NANOGrav*. The implementation within ```Hasasia``` is through a new Spectrum class called ```RRF_Spectrum```. The major differences between ```Spectrum``` and ```RRF_Spectrum``` are two new attributes: ```gamma``` and ```amp```. These attributes are used to create the red noise covariance matrix. The next major difference is how ```NcalInv``` is computed. Here is how it is computed within the method ```RRF_Spectrum```:
```
def NcalInv(self, full_matrix=False, return_Gtilde_Ncal=False):
        nf = len(self.freqs)
        #for pulsars with no red noise power
        if self.gamma == None or self.amp == None:
            C_rn_inv = np.zeros((2*nf, 2*nf))
        else:
            #creation of fourier coeffiecent covariance matrix, and computes inverse
            C_rn_proto = self.add_red_noise_power(A=self.amp, gamma=self.gamma, vals=True)
            C_rn_inv = np.zeros((2*nf, 2*nf))
            C_rn_inv[::2, ::2] = np.diag(1/C_rn_proto)   #odd elements
            C_rn_inv[1::2, 1::2] = np.diag(1/C_rn_proto) #even elements
            del C_rn_proto
            
        #cholesky decomposition speed up for symmetric matrix multiplication
        L = sl.cholesky(self.K_inv)
        A = jnp.matmul(L, self.J)
        del L
        Sigma = jnp.matmul(A.T, A) + C_rn_inv 
        del A
        SigmaInv = np.linalg.inv(Sigma)
        Z = jnp.matmul(SigmaInv, jnp.matmul(self.J.T, self.K_inv))
        del SigmaInv

        Gtilde = np.zeros((self.freqs.size,self.G.shape[1]),dtype='complex128')
        Gtilde = jnp.dot(np.exp(1j*2*np.pi*self.freqs[:,np.newaxis]*self.toas),self.G)

        NcalInv = self.K_inv + jnp.matmul(Z.T, jnp.matmul(Sigma, Z))   
        del Sigma, Z

        TfN = jnp.matmul(np.conjugate(Gtilde),jnp.matmul(NcalInv,Gtilde.T)) / 2
    
        if return_Gtilde_Ncal:
            return np.real(TfN), Gtilde, np.linalg.inv(NcalInv)
        elif full_matrix:
            return np.real(TfN)
        else:
            return np.real(np.diag(TfN)) / get_Tspan([self])
```

Here is its original implementation in the function ```get_NcalInv```:
```
def get_NcalInv(psr, nf=200, fmin=None, fmax=2e-7, freqs=None,
                exact_yr_freqs = False, full_matrix=False,
                return_Gtilde_Ncal=False, tm_fit=True, Gmatrix=None):
    toas = psr.toas
    # make filter
    T = toas.max()-toas.min()
    f0 = 1 / T
    if freqs is None:
        if fmin is None:
            fmin = f0/5
        ff = np.logspace(np.log10(fmin), np.log10(fmax), nf,dtype='float128')
        if exact_yr_freqs:
            ff = np.sort(np.append(ff,[fyr,2*fyr]))
            nf +=2
    else:
        nf = len(freqs)
        ff = freqs

    if tm_fit:
        if Gmatrix is None:
            G = G_matrix(psr.designmatrix)
        else:
            G = Gmatrix
    else:
        G = np.eye(toas.size)

    Gtilde = np.zeros((ff.size,G.shape[1]),dtype='complex128')
    #N_freqs x N_TOA-N_par

    # Note we do not include factors of NTOA or Timespan as they cancel
    # with the definition of Ncal
    Gtilde = np.dot(np.exp(1j*2*np.pi*ff[:,np.newaxis]*toas),G)
    # N_freq x N_TOA-N_par

    TfN = jnp.matmul(np.conjugate(Gtilde),jnp.matmul(psr.K_inv,Gtilde.T)) / 2

    if return_Gtilde_Ncal:
        return np.real(TfN), Gtilde, np.linalg.inv(psr.K_inv)
    elif full_matrix:
        return np.real(TfN)
    else:
        return np.real(np.diag(TfN)) / get_Tspan([psr])
```
One will note that two new quantities are being used in ```RRF_Spectrum``` while only one new quantity being used in ```Spectrum```: ```K_inv``` and ```J```. 

$K^{-1} = (G^TCG)^{-1}$
and
$J = G^{T}F$

In ```Spectrum```, *C* is the noise covariance matrix that contains both white noise and red noise. In ```RRF_Spectrum```, *C* is just the white noise covariance matrix. Since this quantity is needed in both methods, it replaced the covariance matrix attributes in ```Pulsar```, where the property is inherited into ```Spectrum``` and ```RRF_Spectrum``` respectively.

The quantity of ```J``` is computed within the function ```get_J```:
```
def get_J(psr):
    """
    psr: hasasia spectrum pulsar
    """
    get_J_mem.write(f"{psr.name}\n")
    T = psr.toas.max()-psr.toas.min()
    nf = len(psr.freqs)

    F, f = createfourierdesignmatrix_red(toas=psr.toas,nmodes=nf, Tspan=T)
    del f   

    J = psr.G.T @ F
    return J
```

The quantity of ```K_inv``` is computed within the ```Pulsar.K_inv``` method:
```
def K_inv(self):
        get_K_inv_mem.write(f"{self.name}\n")
        """
        K_inv is used later in RREF NcalInv calculation.
        :math: (G^{T} C_{WN} G)^{-1}
        """
        L = sl.cholesky(self.N)          
        A = jnp.matmul(L,self.G)
        del L
        K = jnp.matmul(A.T,A)
        del A
        self._K_inv = np.linalg.inv(K)
        del K
        return self._K_inv
```

## RRF Profile Code ##
In order to make testing the implementation of the RRF easier, the ```enterprise.pulsar``` objects are written to an HDF5 file. Only the attributes needed for the creation of the ```Hasasia.Pulsar``` object is written to the HDF5 file. The function that writes the list of ```enterprise.pulsar``` objects to disk is called ```pulsar_entry```:
```
def pulsar_entry():
    ePsrs = pulsar_class(pars, tims)
    Tspan = hsen.get_Tspan(ePsrs)

    #weird format HDF5 for list of strings
    name_list = np.array(['X' for _ in range(kill_count)], dtype=h5py.string_dtype(encoding='utf-8'))
    #computes all white noise covariance matrices for all the pulsars, a list of matrices
    wn_corrs = white_corr(ePsrs)
    #adds each white noise covariance matrix as an attribute
    for i in range(len(ePsrs)):
        ePsrs[i].N = wn_corrs[i]
    
    del wn_corrs

    with h5py.File(r'/home/gourliek/11_yr_enterprise_pulsars.hdf5', 'w') as f:
        Tspan_h5 = f.create_dataset('Tspan', (1,), float)
        Tspan_h5[:] = Tspan
        
        for i in range(len(ePsrs)): 
            hdf5_psr = f.create_group(ePsrs[i].name)
            toas = hdf5_psr.create_dataset('toas', ePsrs[i].toas.shape, ePsrs[i].toas.dtype, data=ePsrs[i].toas)
            toaerrs = hdf5_psr.create_dataset('toaerrs', ePsrs[i].toaerrs.shape,ePsrs[i].toaerrs.dtype, data=ePsrs[i].toaerrs)
            phi = hdf5_psr.create_dataset('phi', (1,), float, data=ePsrs[i].phi)
            theta = hdf5_psr.create_dataset('theta', (1,), float, data=ePsrs[i].theta)
            designmatrix = hdf5_psr.create_dataset('designmatrix', ePsrs[i].Mmat.shape, ePsrs[i].Mmat.dtype, data=ePsrs[i].Mmat)
            WN = hdf5_psr.create_dataset('N', ePsrs[i].N.shape, ePsrs[i].N.dtype, data=ePsrs[i].N)
            pdist = hdf5_psr.create_dataset('pdist', (2,), float, data=ePsrs[i].pdist)
            name_list[i] = ePsrs[i].name
            f.flush()
            
        f.create_dataset('names',data =name_list)
        del ePsrs[:]
        f.flush()
        gc.collect()
```

With this function, I can now just read from an HDF5 file to create ```Pulsar``` and ```Spectrum/RRF_Spectrum``` objects. This has saved me ~26 GB of RAM.

When comparing the two methods of generating characteristic strain quantities, two functions are used. Each function goes through the process of creating ```Pulsar``` objects, then ```Spectrum``` or ```RRF_Spectrum```. Lastly, both functions compute the characteristic strains ```h_c```. The function that uses the original method is called ```array construction```:
```
def array_construction(ePsr, freqs):

    #benchmark stuff
    get_NcalInv_mem.write(f'Pulsar: {ePsr.name}\n')
    corr_from_psd_mem.write(f'Pulsar: {ePsr.name}\n')
    start_time = time.time()
    #building red noise powerlaw using standard amplitude and gamma
    plaw = hsen.red_noise_powerlaw(A=9e-16, gamma=13/3., freqs=freqs)

    #if red noise parameters for an individual pulsar is present, add it to standard red noise
    if ePsr.name in rn_psrs.keys():
        Amp, gam = rn_psrs[ePsr.name]
        plaw += hsen.red_noise_powerlaw(A=Amp, gamma=gam, freqs=freqs)  #was +=

    #adding red noise components to the noise covariance matrix via power spectral density
    ePsr.N += hsen.corr_from_psd(freqs=freqs, psd=plaw,
                                toas=ePsr.toas[::thin])   
    
    #creating hasasia pulsar tobject 
    psr = hsen.Pulsar(toas=ePsr.toas[::thin],
                        toaerrs=ePsr.toaerrs[::thin],
                        phi=ePsr.phi,theta=ePsr.theta, 
                        N=ePsr.N, designmatrix=ePsr.Mmat[::thin,:])
    
    #setting name of hasasia pulsar
    psr.name = ePsr.name

    #enterprise pulsar is no longer needed
    del ePsr
    print(f"Hasasia Pulsar {psr.name} created\n")

    #creates spectrum hasasia pulsar to calculate characteristic strain
    time_hc_start = time.time()
    spec_psr = hsen.Spectrum(psr, freqs=freqs)
    spec_psr.name = psr.name

    #hasasia pulsar no longer needed
    del psr

    #grabbing data that I want from each pulsar
    h_c = spec_psr.h_c
   
    time_hc_end = time.time()
    hc_time_file.write(f"{spec_psr.name}\t{time_hc_end - time_hc_start}\n")

    name = spec_psr.name
    del spec_psr

    print(f"Hasasia Spectrum Pulsar {name} created\n")

    #benchmark stuff
    end_time = time.time()
    time_increments.write(f"{name} {start_time-null_time} {end_time-null_time}\n")
    print('\rPSR {0} complete\n'.format(name),end='',flush=True)

    return h_c
```  

The function that uses the RRF method is called ```rrf_array construction```:
```
def rrf_array_construction(ePsr, freqs):
    
    #benchmark stuff
    get_NcalInv_RFF_mem.write(f'Pulsar: {ePsr.name}\n')
    hc_time_start = time.time()
    start_time = time.time()
        
    #creating hasasia pulsar tobject 
    psr = hsen.Pulsar(toas=ePsr.toas[::thin],
                        toaerrs=ePsr.toaerrs[::thin],
                        phi=ePsr.phi,theta=ePsr.theta, 
                        N=ePsr.N, designmatrix=ePsr.Mmat[::thin,:])
    
    
    #setting name of hasasia pulsar
    psr.name = ePsr.name
    #calling this first so it doesn't have to be computed during h_c callup
    _ = psr.K_inv
    #extra variable needed for benchmarking

    #enterprise pulsar is no longer needed
    del ePsr
    print(f"Hasasia Pulsar {psr.name} created\n")
    #spectra_entry(psr)
    hc_time_start = time.time()
    
    #if red noise parameters for an individual pulsar is present, add it to standard red noise
    if psr.name in rn_psrs.keys():
        Amp, gam = rn_psrs[psr.name]
        #creates spectrum hasasia pulsar to calculate characteristic straing
        spec_psr = hsen.RRF_Spectrum(psr, amp = Amp, gamma = gam, freqs=freqs)
        spec_psr.name = psr.name
    
    else:
        #creates spectrum hasasia pulsar to calculate characteristic straing
        spec_psr = hsen.RRF_Spectrum(psr, freqs=freqs)
        spec_psr.name = psr.name
    
    #hasasia pulsar no longer needed
    del psr

    #grabbing wanted data
    h_c = spec_psr.h_c

    hc_time_end = time.time()
    name = spec_psr.name
    del spec_psr
   
    hc_RRF_time_file.write(f"RRF{name}\t{hc_time_end-hc_time_start}\n")

    print(f"Hasasia Spectrum RRF Pulsar {name} created\n")

    #benchmark stuff
    end_time = time.time()
    time_increments.write(f" RRF{name} {start_time-null_time} {end_time-null_time}\n")
    print('\rPSR RRF {0} complete\n'.format(name),end='',flush=True)
    
    return h_c
```

## Sensitivity Curve Results ##
![GWB_h_c](https://github.com/Hazboun6/hasasia/assets/139923929/4c8cce1e-1580-4cc0-b49e-a21a51093890)
