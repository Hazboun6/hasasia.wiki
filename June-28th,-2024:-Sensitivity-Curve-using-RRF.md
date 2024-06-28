Today, I was able to successfully generate a full Sensitivity Curve from the 11 year dataset, without any thinning. This has not been possible before in any of my attempts due to insufficient RAM. An upgrade to 64GB, along with writing ```Enterprise.Pulsar```, ```Hsen.Pulsar``` and ```Hsen,Spectrum```  objects to disk, made it possible.

Here are the results with a Stochastic, and Deterministic Signal:
![GWB_h_c](https://github.com/Hazboun6/hasasia/assets/139923929/1699fccb-eff9-4e90-a855-67091e4f803e)

In order to handle all the data, I made multiple functions to store each type of Pulsar object. The methods are very similar to the function used to store the ```Enterprise.Pulsar``` objects. This did require me to re-structure my entire test script. In the past, I used a single function, such as ```array_construction``` to generate each object one at a time, and delete the no longer needed objects as I go. Now, I split this process up into multiple functions:
```
def hsen_pulsar_entry(psr, type__):
    """Writes Hasasia Pulsar attributes to an HDF5 file

    Args:
    - psr (Hasasia Pulsar): Hasasia Pulsar object
    - type__ (str): 'og' XOR 'rrf'
    """
    if type__ == 'og':
        path = r'/home/gourliek/11_yr_pulsars_og.hdf5'

    elif type__ == 'rrf':
        path = r'/home/gourliek/11_yr_pulsars_rrf.hdf5'
        
    with h5py.File(path, 'a') as f:
        hdf5_psr = f.create_group(psr.name)
        hdf5_psr.create_dataset('toas', psr.toas.shape, psr.toas.dtype, data=psr.toas)
        hdf5_psr.create_dataset('toaerrs', psr.toaerrs.shape,psr.toaerrs.dtype, data=psr.toaerrs)
        hdf5_psr.create_dataset('phi', (1,), float, data=psr.phi)
        hdf5_psr.create_dataset('theta', (1,), float, data=psr.theta)
        hdf5_psr.create_dataset('designmatrix', psr.designmatrix.shape, psr.designmatrix.dtype, data=psr.designmatrix)
        hdf5_psr.create_dataset('G', psr.G.shape, psr.G.dtype, data=psr.G)
        hdf5_psr.create_dataset('K_inv', psr.K_inv.shape, psr.K_inv.dtype, data=psr.K_inv)
        hdf5_psr.create_dataset('pdist', (2,), float, data=psr.pdist)
        f.flush()
``` 

```
def hsen_creation(ePsr, freqs):
    """creation of hasasia pulsar, then saves result into HDF5 file.
    Note that this uses a noise covariance matrix with both red noise and white noise contributions for self.N

    Args:
        ePsr (PseudoPulsar): PseudoPulsar which is read from HDF5 file that save Enterprise.Pulsar attributes
        freqs (numpy.array): frequencies
    """
    #benchmark stuff
    
    corr_from_psd_mem.write(f'Pulsar: {ePsr.name}\n')
    #start_time = time.time()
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
                        N=ePsr.N, designmatrix=ePsr.Mmat[::thin,:], pdist=ePsr.pdist)
   
    #setting name of hasasia pulsar
    psr.name = ePsr.name
    _ = psr.K_inv
    hsen_pulsar_entry(psr, 'og')

    #enterprise pulsar is no longer needed
    del ePsr
    print(f"Hasasia Pulsar {psr.name} created\n")
```
```
def hsen_creation_rrf(ePsr):
    """creation of hasasia pulsar, then saves result into HDF5 file. 
    Note that RRF uses only a white noise covariance matrix for self.N

    Args:
        ePsr (PseudoPulsar): PseudoPulsar which is read from HDF5 file that save Enterprise.Pulsar attributes
        freqs (numpy.array): frequencies
    """
    #benchmark stuff
    #creating hasasia pulsar tobject 
    psr = hsen.Pulsar(toas=ePsr.toas[::thin],
                        toaerrs=ePsr.toaerrs[::thin],
                        phi=ePsr.phi,theta=ePsr.theta, 
                        N=ePsr.N, designmatrix=ePsr.Mmat[::thin,:], pdist=ePsr.pdist)
    
    #setting name of hasasia pulsar
    psr.name = ePsr.name
    _ = psr.K_inv
    hsen_pulsar_entry(psr, 'rrf') 

    #enterprise pulsar is no longer needed
    del ePsr
    print(f"Hasasia RRF Pulsar {psr.name} created\n")
```
```
def hsen_spectra_creation(freqs, names)->list:
    """Creation of hasasia spectrum pulsars 

    Args:
        - freqs (numpy.array): frequencies
        - names (list): list containing all names of pulsars

    Returns:
        - spectras (list): list of Hasasia Spectrum Pulsars
   """
    start_time = time.time()
    spectras = []
    path = r'/home/gourliek/11_yr_pulsars_og.hdf5'
    with h5py.File(path, 'r') as f:
        for name in names:
            psr = f[name]
            pseudo = PseudoSpectraPulsar(toas=psr['toas'][:], toaerrs=psr['toaerrs'][:], phi = psr['phi'][:][0],
                                    theta = psr['theta'][:][0], K_inv=psr['K_inv'][:], G=psr['G'][:], pdist=psr['pdist'][:],
                                    designmatrix=psr['designmatrix'])
            pseudo.name = name

            spec_psr = hsen.Spectrum(pseudo, freqs=freqs)
            spec_psr.name = pseudo.name

            del pseudo
            ########################################
            #quantity is called up so it is computed
            get_NcalInv_mem.write(f'Pulsar: {name}\n')
            NcalInv_time_start = time.time()
            _ = spec_psr.NcalInv
            NcalInv_time_end = time.time()
            ########################################
            end_time = time.time()
            NcalInv_time_file.write(f"RRF{name}\t{NcalInv_time_end-NcalInv_time_start}\n")
            time_increments.write(f" RRF{name} {start_time-null_time} {end_time-null_time}\n")
            spectras.append(spec_psr)
    return spectras
```
def hsen_spectra_creation_rrf(freqs, names)->list:
    """Creation of hasasia spectrum pulsars using RRF

    Args:
        - freqs (numpy.array): frequencies
        - names (list): list containing all names of pulsars

    Returns:
        - spectras (list): list of Hasasia Spectrum Pulsars
    """
    start_time = time.time()
    path = r'/home/gourliek/11_yr_pulsars_rrf.hdf5'
    spectras = []
    with h5py.File(path, 'r') as f:
        for name in names:
            psr = f[name]
            pseudo = PseudoSpectraPulsar(toas=psr['toas'][:], toaerrs=psr['toaerrs'][:], phi = psr['phi'][:][0],
                                    theta = psr['theta'][:][0], pdist=psr['pdist'][:], K_inv=psr['K_inv'][:], G=psr['G'][:],
                                    designmatrix=psr['designmatrix'])
            pseudo.name = name
            
            if pseudo.name in rn_psrs.keys():
                Amp, gam = rn_psrs[pseudo.name]
                #creates spectrum hasasia pulsar to calculate characteristic straing
                spec_psr = hsen.RRF_Spectrum(pseudo, amp = Amp, gamma = gam, freqs=freqs)
                spec_psr.name = pseudo.name
            
            else:
                #creates spectrum hasasia pulsar to calculate characteristic straing
                spec_psr = hsen.RRF_Spectrum(pseudo, freqs=freqs)
                spec_psr.name = pseudo.name
            
            #hasasia pulsar no longer needed
            del pseudo
            ########################################
            #quantity is called up so it is computed
            get_NcalInv_RFF_mem.write(f'Pulsar: {name}\n')
            NcalInv_time_start = time.time()
            _ = spec_psr.NcalInv
            NcalInv_time_end = time.time()
            end_time = time.time()
            ########################################
            NcalInv_RRF_time_file.write(f"RRF{name}\t{NcalInv_time_end-NcalInv_time_start}\n")
            time_increments.write(f" RRF{name} {start_time-null_time} {end_time-null_time}\n")
            spectras.append(spec_psr)
    return spectras
```