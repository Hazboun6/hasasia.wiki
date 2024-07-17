The implementation of Jax Just in Time Compilation, `jax.jit` has not improved the efficiency of `hasasia.sensitivity` library. The reasons for this comes from two major structures of `hasasia`: class structures and dynamic structures. 

`jax.jit` has benefits within functions that are static. The bottleneck computation of the inverse noise transmission function `NcalInv` requires the following attributes: 
* G
* toas
* freqs
* K_inv
* CirnInv
* CgwInv

Now, `jax.jit` will trace the selected function for future compilation of the XLA compiler. The idea is that if this function is used again within a program, the function will not need to be re-compiled, through the re-use of the trace. This trace can either be stored in memory or onto disk. Now, one thing to keep in mind that the jitted function will be re-traced and re-compiled if it is not pure. A pure function is: "all the input data is passed through the function parameters, all the results are output through the function results." In the case of the function that computes `NcalInv`, this means that if the parameters required for its computation change in size, then the jitted function will need to be re-compiled and re-traced. The only static parameters are the frequency-dependent parameters. Theses include `freqs`, `CirnInv`, and `CgwInv`. All other parameters are inherited by each pulsar and are dependent on the number of times of arrivals. This quantity is unique to the pulsar and it is not guaranteed to be the same per pulsar. Now, `NcalInv` is already being directly cached within the library of `hasasia.sensitivity`, so the only possible benefit would be re-using a single trace for the entire function that computes `NcalInv`. This is not possible because half the required parameters are not static, therefore the jitted function would need to be re-compiled each run. 

The second issue I had with `jax.jit` is that it is poorly integrated within class methods. An external library called `equinox` was required to use jit within class methods. Many modifications were required to use jit within class methods because the requirement that the function needed to be pure. This means that quantities had to be immutable, and any changes to class attributes had to be performed by creating an entirely new class object, inheriting all attributes of the previous object except the changed attribute, and then changing that specific attribute. 

My first attempt at integrating `jax.jit` involving making modifications of class methods and taking into account of static arguements. Here is an example of what was implemented within the class `RRF_Spectrum`:
```python
class RRF_Spectrum(eqx.Module):
    """Class to encode the spectral information for a single pulsar for use in Rank Reduced Formalism.

    Parameters
    ----------

    psr : `hasasia.Pulsar`
        A `hasasia.Pulsar` instance.

    amp : float
        Pulsar red noise spectra amplitude

    gamma: float
        Pulsar red noise spectral index

    nf : int, optional
        Number of frequencies over which to build the various spectral
        densities.

    fmin : float, optional [Hz]
        Minimum frequency over which to build the various spectral
        densities. Defaults to the timespan/5 of the pulsar.

    fmax : float, optional [Hz]
        Minimum frequency over which to build the various spectral
        densities.

    freqs : array, optional [Hz]
        Optionally supply an array of frequencies over which to build the
        various spectral densities.
    """
    psr: object = eqx.field(static=True)
    toas: jax.Array
    toaerrs: jax.Array
    phi: jax.Array
    theta: jax.Array
    G: jax.Array
    N: jax.Array = None
    K_inv: jax.Array = None
    designmatrix: jax.Array
    pdist: jax.Array
    amp: float = None
    gamma: float = None
    freqs_gw: jax.Array
    tm_fit: bool = True
    Tf_kwargs: dict = eqx.static_field(default_factory=dict)
    freqs: jax.Array
    _psd_prefit: jax.Array
    _H_0: float
    name: str = eqx.static_field()

    def __init__(self, psr, freqs_gw, amp = None, gamma = None, nf=400, fmin=None,
                  fmax=2e-7, freqs=None,  tm_fit=True, **Tf_kwargs):
        
        self._H_0 = 72 * u.km / u.s / u.Mpc
        self.toas = jnp.array(psr.toas)
        self.toaerrs = jnp.array(psr.toaerrs)
        self.phi = jnp.array(psr.phi)
        self.theta = jnp.array(psr.theta)
        self.G = jnp.array(psr.G)

        self.psr = psr
        self.K_inv = jnp.array(psr.K_inv)
    
        self.designmatrix = jnp.array(psr.designmatrix)
        self.pdist = jnp.array(psr.pdist)
        self.amp = amp
        self.gamma = gamma
        self.freqs_gw = jnp.array(freqs_gw)
        self.tm_fit = tm_fit
        self.Tf_kwargs = Tf_kwargs

        if freqs is None:
            f0 = 1 / get_Tspan([psr])
            if fmin is None:
                fmin = f0 / 5
            self.freqs = jnp.logspace(jnp.log10(fmin), jnp.log10(fmax), nf)
        else:
            self.freqs = jnp.array(freqs)

        self._psd_prefit = jnp.zeros_like(self.freqs)
        self.name = psr.name

    @cached_property
    def psd_postfit(self):
        """Postfit Residual Power Spectral Density"""
        return self.psd_prefit * self.NcalInv

    @property
    def psd_prefit(self):
        """Prefit Residual Power Spectral Density"""
        if jnp.all(self._psd_prefit==0):
            raise ValueError('Must set Prefit Residual Power Spectral Density.')
            # print('No Prefit Residual Power Spectral Density set.\n'
            #       'Setting psd_prefit to harmonic mean of toaerrs.')
            # sigma = sps.hmean(self.toaerrs)
            # dt = 14*24*3600 # 2 Week Cadence
            # self.add_white_noise_pow(sigma=sigma,dt=dt)

        return self._psd_prefit

    #################################NEED TO DEAL WITH self.N because ONLY quantity needed it is Tf
    @cached_property
    def Tf(self):
        self._Tf,_,_ = get_Tf(designmatrix=self.designmatrix,
                                toas=self.toas, N=self.N,
                                freqs=self.freqs, from_G=True, Gmatrix=self.G,
                                **self.Tf_kwargs)
        return self._Tf
    

    @cached_property
    def CirnInv(self):
        """Intrinsic Red Noise Covariance Matrix
        """
        nf = len(self.freqs)
        #for pulsars with no red noise power
        if self.gamma == None or self.amp == None:
            C_rn_inv = jnp.zeros((2*nf, 2*nf))
        else:
            #creation of fourier coeffiecent covariance matrix, and computes inverse
            C_rn_proto = self.add_red_noise_power(A=self.amp, gamma=self.gamma, vals=True)
            C_rn_inv = jnp.zeros((2*nf, 2*nf))
            C_rn_inv = C_rn_inv.at[::2, ::2].set(jnp.diag(1/C_rn_proto))
            C_rn_inv = C_rn_inv.at[1::2, 1::2].set(jnp.diag(1/C_rn_proto))
            del C_rn_proto
        return C_rn_inv
    
    @cached_property
    def CgwInv(self):
        """Gravitational Wave Red Noise Covariance Matrix
        """
        nf = self.freqs.size
        f_sub = jnp.zeros(nf)

        # Create a mask for elements in f that are in f_gw typed statically
        mask = jnp.isin(self.freqs, self.freqs_gw)
        f_sub = jnp.where(mask, self.freqs, 0.0)

        C_gwb_proto = self.add_red_noise_power(9e-16, gamma=13/3., vals=True, f_gw=f_sub)
        C_gwb_inv = jnp.zeros((2*nf, 2*nf))
        C_gwb_inv = C_gwb_inv.at[::2, ::2].set(jnp.diag(1/C_gwb_proto))
        C_gwb_inv = C_gwb_inv.at[1::2, 1::2].set(jnp.diag(1/C_gwb_proto))
        del C_gwb_proto
        return C_gwb_inv

    @cached_property
    @eqx.filter_jit
    @profile(stream = get_NcalInv_RFF_mem)
    def NcalInv(self, full_matrix=False, return_Gtilde_Ncal=False):
        """_summary_

        Args:
            full_matrix (bool, optional): _description_. Defaults to False.
            return_Gtilde_Ncal (bool, optional): _description_. Defaults to False.

        Returns:, 
            _type_: _description_
        """
        nf = len(self.freqs)
        T = self.toas.max()-self.toas.min()
        #for pulsars with no red noise power
     
        #Fourier Design matrix
        N = len(self.toas)
        F  = jnp.zeros((N, 2 * nf))
        f = 1.0 * jnp.arange(1, nf + 1) / T
        F = F.at[:, ::2].set(jnp.sin(2 * jnp.pi * self.toas[:, None] * f[None, :]))
        F = F.at[:, 1::2].set(jnp.cos(2 * jnp.pi * self.toas[:, None] * f[None, :]))
   
        J = jnp.matmul(self.G.T, F)
        del F
            
        Z = jnp.matmul(J.T, self.K_inv)
        Sigma = jnp.matmul(Z, J) + self.CirnInv + self.CgwInv
        SigmaInv = jnp.linalg.inv(Sigma)

        del J, Sigma
        
        Gtilde = jnp.zeros((self.freqs.size,self.G.shape[1]),dtype='complex128')
        Gtilde = jnp.dot(jnp.exp(1j*2*jnp.pi*self.freqs[:,jnp.newaxis]*self.toas),self.G)

        NcalInv = (self.K_inv + jnp.matmul(Z.T, jnp.matmul(SigmaInv, Z))) / 2#divide by 2 for some reason   

        del SigmaInv, Z
        #divided by 4, not 2 for some reason, possibly some normalization stuff
        TfN = jnp.matmul(jnp.conjugate(Gtilde),jnp.matmul(NcalInv,Gtilde.T)) / 2
    
        if return_Gtilde_Ncal:
            return jnp.real(TfN), Gtilde, jnp.linalg.inv(NcalInv)
        elif full_matrix:
            return jnp.real(TfN)
        else:
            return jnp.real(jnp.diag(TfN)) / get_Tspan([self])
            
    @cached_property
    def P_n(self):
        """Inverse Noise Weighted Transmission Function."""
        self._P_n = jnp.power(self.NcalInv, -1)
        return self._P_n

    @cached_property
    @eqx.filter_jit
    def S_I(self):
        r"""Strain power sensitivity for this pulsar. Equation (74) in `[1]`_

        .. math::
            S_I=\frac{1}{\mathcal{N}^{-1}\;\mathcal{R}}

        .. _[1]: https://arxiv.org/abs/1907.04341
        """
        return 1/resid_response(self.freqs)/self.NcalInv

    @cached_property
    def S_R(self):
        r"""Residual power sensitivity for this pulsar.

        .. math::
            S_R=\frac{1}{\mathcal{N}^{-1}}

        """
        return 1/self.NcalInv

    @cached_property
    def h_c(self):
        r"""Characteristic strain sensitivity for this pulsar.

        .. math::
            h_c=\sqrt{f\;S_I}
        """
        return jnp.sqrt(self.freqs * self.S_I)

    @cached_property
    def Omega_gw(self):
        r"""Energy Density sensitivity.

        .. math::
            \Omega_{gw}=\frac{2\pi^2}{3\;H_0^2}f^3\;S_I
        """
        return ((2*jnp.pi**2/3) * self.freqs**3 * self.S_I
                           / self._H_0.to('Hz').value**2)

    def add_white_noise_power(self, sigma=None, dt=None, vals=False):
        r"""
        Add power law red noise to the prefit residual power spectral density.

        **Note:** All noise information is furnished by the covariance matrix in
        the `hasasia.Pulsar` object, this is simply useful for bookkeeping and
        plots.

        Parameters
        ----------
        sigma : float
            TOA error.

        dt : float
            Time between observing epochs in [seconds].

        vals : bool
            Whether to return the psd values as an array. Otherwise just added
            to `self.psd_prefit`.
        """
        white_noise = 2.0 * dt * (sigma)**2 * jnp.ones_like(self.freqs)
        self = replace(self, _psd_prefit = self._psd_prefit + white_noise) 
        if vals:
            return white_noise

    @eqx.filter_jit
    def add_red_noise_power(self, A=None, gamma=None, vals=False, f_gw=None):
        """
        Add power law red noise to the prefit residual power spectral density.
        As :math:`P=A^2(f/fyr)^{-\gamma}`.

        Parameters
        ----------
        A : float
            Amplitude of red noise.

        gamma : float
            Spectral index of red noise powerlaw.

        vals : bool
            Whether to return the psd values as an array. Otherwise just added
            to `self.psd_prefit`.
        """
        if f_gw is None:
            ff = self.freqs
        else:
            ff = f_gw
        red_noise = A**2*(ff/fyr)**(-gamma)/(12*np.pi**2) * yr_sec**3
        self = replace(self, _psd_prefit = self._psd_prefit + red_noise)  #
        if vals:
            return red_noise

    def add_noise_power(self,noise):
        r"""Add any spectrum of noise. Must match length of frequency array.

        **Note:** All noise information is furnished by the covariance matrix in
        the `hasasia.Pulsar` object, this is simply useful for bookkeeping and
        plots.
        """
        self = replace(self, _psd_prefit = self._psd_prefit + noise) 
```
Attached here are the two modified python scripts that implement this use of jax within classs methods. Note that it is extremely slow to the point where this process was ditched as an implementation of `jax.jit`.
* [profile_test_jax_jit.txt](https://github.com/user-attachments/files/16272218/profile_test_jax_jit.txt)
* [sensitivity_jax_jit.txt](https://github.com/user-attachments/files/16272220/sensitivity_jax_jit.txt)

 