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

This is the order of the execution:
```
if __name__ == '__main__':
    null_time = time.time()
    Null_time_file.write(f'{null_time}\n')
    ###################################################
    kill_count =  34 #max is 34 for 11yr dataset
    thin = 1
    ###################################################
    #lists for plotting sensitivity curves
    spectra_list = []
    spectra_list_r = []
    names_list = [] 
    fyr = 1/(365.25*24*3600)
 
    #read time data for profiling
    with cProfile.Profile() as pr:
        psr_list, pars, tims, noise, rn_psrs = yr_11_data()
        ##################################################
        #IF you need to re-create enterprise pulsars
        #enterprise_entry()
        #exit()
        ##################################################
        
        with h5py.File(r'/home/gourliek/11_yr_enterprise_pulsars.hdf5', 'r') as f:
            #memory map to hdf5 file
            Tspan_pt = f['Tspan']
            names_pt = f['names']

            #disk to memory
            Tspan = Tspan_pt[:][0]
            names = names_pt[:]

            freqs = np.logspace(np.log10(1/(5*Tspan)),np.log10(2e-7),200)

            #converting byte strings to strings. This is how I could write list of strings to hdf5
            for i in range(kill_count):
                names_list.append(names[i].decode('utf-8'))

            #this will loop through every pulsar created from HDF5 file
            #hasasia_write()
            spectra_list_r = hsen_spectra_creation_rrf(freqs, names_list)
            ng11yr_rrf_sc = hsen.GWBSensitivityCurve(spectra_list_r)
            ng11yr_rrf_dsc = hsen.DeterSensitivityCurve(spectra_list_r)
            rrf_sc_hc = ng11yr_rrf_sc.h_c
            rrf_sc_freqs = ng11yr_rrf_sc.freqs
            rrf_dsc_hc = ng11yr_rrf_dsc.h_c
            rrf_dsc_freqs = ng11yr_rrf_dsc.freqs
            del ng11yr_rrf_sc, ng11yr_rrf_dsc, spectra_list_r

            spectra_list = hsen_spectra_creation(freqs, names_list)
            ng11yr_sc = hsen.GWBSensitivityCurve(spectra_list)
            ng11yr_dsc = hsen.DeterSensitivityCurve(spectra_list)
            sc_hc = ng11yr_sc.h_c
            sc_freqs = ng11yr_sc.freqs
            dsc_hc = ng11yr_dsc.h_c
            dsc_freqs = ng11yr_dsc.freqs
            del ng11yr_sc, ng11yr_dsc, spectra_list
```

## Speed Test of NcalInv Calculation ##
In order to test the relative speeds of the computational methods, the time it takes to compute ```NcalInv``` was used as a parameter. Specifically, this data is the change in time before and after the computation of ```NcalInv```. The computation is forced with the call-up ```_ = self.NcalInv```. This test was iterated 10 times and here is the average result:
![Screenshot from 2024-06-28 21-13-20](https://github.com/Hazboun6/hasasia/assets/139923929/82c127f6-dde8-4611-b4fa-78f003b21c59)

Here is the folder for where the data for this plot comes from. The data shown under the text files *NcalInv_time.txt* and *NcalInv_time_RRF.txt*.
[new_34.zip](https://github.com/user-attachments/files/16038743/new_34.zip)


Overall, it appears that on average, RRF method does take longer, slightly, than the original method for computing ```NcalInv```. This is not a surprise considering that the requirements for computing ```NcalInv``` involves more matrix multiplication and one more inversion compared to the original method. What must be noted is that for injections of realizations of SMBHB populations, only the ```Hsen.Spectrum``` object needs to be re-computed for RRF method compared to the original method. This is where the method will benefit. Not only is the time for computation relatively similar, but the entire covariance matrix for a PTA data is static. 

## Next Steps ##:
- Read papers on how to incorporate error analysis on Sensitivity Curves
- Look into implementation of ```dask``` and ```jax.jit``` and caching quantities
- Attempt creation of Sensitivity Curves for 12.5 yr dataset
- Attempt creation of Sensitivity Curves for 15 yr dataset using GPUs on Rogue and Santiam