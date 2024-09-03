Within the last two weeks, I have been attempting to successfully replication the NanoGrav 15yr sensitivity plots that Jeffrey Hazboun has created for the 15yr noise budget paper. Jeff provided me the code that he used for the creating the plot and the link can be found [here](https://github.com/Hazboun6/pta_sim/blob/master/pta_sim/scripts/ng15yr_hasasia.py).

When attempting to replicate the plots, I performed multiple runs, and altering at which frequencies the red noise had power at. Since I was using the max posterior value from the CURN chain for selecting the GWB power law parameters, I first selected the first 14 harmonics of $\frac{1}{\mathrm{Tspan}}$ for the GWB power and the first 30 harmonics for the IRN power. This resulted in the following sensitivity:

## NG15YR Sensitivity Plot with 14 Freq GWB Power and 30 Freq IRN:
![sc_h_c](https://github.com/user-attachments/assets/c2ccf2eb-1637-4369-aaa5-b0054d564b7a)

Something interesting to note is the bump that is occurring right at the harmonic in which the power turns off for the IRN. This is not present within the plot Jeff created for the NG15YR noise budget paper, so I decided to set all RN frequencies to be the same. This means that the frequencies I was using within the Fourier transform of the TOAs will be the same as the observed power for the RN. Note that in order for me to use the same frequencies for all, they must be harmonics of $\frac{1}{\mathrm{Tspan}}$. This is because within the implementation of Fourier models for modeling the red noise covariance matrix $\varphi$ and the Fourier Design Matrix, the Fourier series are the same harmonics. If the frequencies chosen to take the Fourier Transform of the TOAs are NOT harmonics of the inverse of the full PTA time-span, then I am mixing vector spaces together. Here is an example of what I am preferring to:
```
max_harm = 70
irn_harms = max_harm
gwb_harms = max_harm
freqs = np.logspace(np.log10(1/(5*Tspan)),np.log10(max_harm/Tspan),400)
freqs_rn = np.linspace(1/Tspan, irn_harms/Tspan, irn_harms)
freqs_gwb = np.linspace(1/Tspan, gwb_harms/Tspan, gwb_harms)
```

These frequencies were used to make the following plot:
## NG15YR Sensitivity Plot with Full Freq GWB & IRN Power:
![sc_h_c](https://github.com/user-attachments/assets/c851183f-45a3-438d-baec-6e6efa1a27b8)

As you can see, there is no bump within the plot, and it appears to match the plot Jeff made. To match Jeff's plot, I thinned the data the same amount that Jeff did. This means that if the number of times of arrival for an individual pulsar is greater than 20_000, then the data is thinned by 5. 