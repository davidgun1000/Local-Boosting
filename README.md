# Fast variational boosting for latent variable models

MATLAB code, data and saved results for the paper:

> D. Gunawan, D. J. Nott and R. Kohn. *Fast Variational Boosting for Latent Variable Models*. [arXiv:2502.19839](https://arxiv.org/abs/2502.19839)

The code approximates a posterior distribution with a mixture of Gaussians, adding one component at a time with global or local boosting steps. The paper has two examples:

- **Example 1 (Section 6.1):** random effects logistic regression with three priors for the random effects: a bimodal prior, a variable selection prior, and a heavy-tailed prior based on the Z distribution.
- **Example 2 (Section 6.2):** time-varying parameter regression, using simulated data and daily Fama–French data.

**Version used in the paper:** release `v1.0.0`, archived on Zenodo. The DOI is given in the paper.

## Requirements

- **MATLAB R2020b**, the version loaded by our cluster job scripts (`job1_GADI.txt`)
- **Statistics and Machine Learning Toolbox**
- **Parallel Computing Toolbox**, for the boosting scripts. Some of them start 10 workers with `parpool(10)`, so change this to suit your machine.
- **Optimization Toolbox**, only for the copula comparison

## Folders

```text
Example1/               Random effects logistic regression
  Bimodal/              Boosting scripts for the bimodal prior
    MCMC/               HMC benchmark
  VS/                   Variable selection prior (same layout)
  Z/                    Z prior (same layout)
  Results/              Saved results and plotting.m
    functions/          Copula methods used for comparison
Example2/               Time-varying parameter regression
  StateSpace/           Boosting scripts
    MCMC/               HMC benchmark
  Results/              Saved results and plotting.m
    functions/          Copula method used for comparison
```

## Making the figures

The saved results are included, so you can make the figures without rerunning the methods:

```matlab
cd Example1/Results                       % or Example2/Results
addpath('functions/SL2022/Derivatives')
edit plotting.m                           % run one section at a time (Ctrl+Enter)
```

| Script | Figures |
|---|---|
| `Example1/Results/plotting.m` | 1–6 and S1–S6 |
| `Example2/Results/plotting.m` | 7–11 and S7–S16 |

A comment at the start of each section names the figure it makes.

- Add only the `Derivatives` folder shown above. `functions/SL2022` and `functions/SLN2020` contain different functions with the same names.
- On Linux, file names are case-sensitive. Change `MixT` to `mixT` in the `load` commands of `Example1/Results/plotting.m`.

## Rerunning the methods

Run each script from its own folder. The boosting scripts save one file for each number of components, shown as `#` below (1 to 20), in the folder you run them from. Copy these files to `Results` to plot them.

The same script was used for several runs. Before you start, set the values below in the script and check the output file name, which is set by `mod_name` near the end. All the saved boosting results used:

| Setting | Value |
|---|---|
| `nrComponent` | 20 |
| `max_iter` | 5000 (8000 for the first component of the local boosting runs in Example 2) |
| `num_samples` | 10 |

One run of 20 components took about 4 to 7 hours of optimisation time on our cluster.

### Example 1: boosting

The scripts are in `Example1/Bimodal`, `Example1/VS` and `Example1/Z`. `num_some` is the number of random effects that have the prior for that folder. The others have a N(0, 1) prior.

| Saved results | Script | Settings |
|---|---|---|
| `mixCop_Global#_500_reparam_<prior>.mat` | `VB_Global_Rep.m` | `num_some = num_randeffect` |
| `mixCop_Global#_50_reparam_<prior>.mat` | `VB_Global_Rep.m` | `num_some = 50` |
| `mixCop_Global#_500_CV_<prior>.mat` | `VB_Global_CV.m` | `num_some = num_randeffect` |
| `mixCop_Local#_some_50_reparam_<prior>.mat` | `VB_Local_Rep.m` | `num_some = 50`, `num_chosen = 50` |
| `mixCop_Local#_some_500_reparam_<prior>.mat` | `VB_Local_Rep.m` | `num_some = num_randeffect`, `num_chosen = 50` |

`<prior>` is `mixT_Bimodal`, `mixT_VS` or `Z`:

| Folder | Prior for the random effects | Values |
|---|---|---|
| `Bimodal` | Mixture of two t densities | `prior.mu = [-2,2]`, `prior.sig2_alpha = [0.01,0.01]`, `prior.w_a = [0.5,0.5]`, `prior.df = 1000` |
| `VS` | Mixture of two t densities | `prior.mu = [0,0]`, `prior.sig2_alpha = [0.0001,1]`, `prior.w_a = [0.5,0.5]`, `prior.df = 3` |
| `Z` | Z distribution | `prior.mean = 0`, `prior.s = 0.1`, `prior.a = 0.5`, `prior.b = 0.5` |

With `prior.df = 1000`, the bimodal prior is close to a mixture of two normals. `VB_Global_Rep.m` and `VB_Local_Rep.m` update the precision matrices with the reparameterisation trick, and `VB_Global_CV.m` uses the control variate method.

### Example 2: boosting

The scripts are in `Example2/StateSpace`.

**Global boosting** uses `num_some = num_states`, so all state innovations have the Z prior:

- `VB_StateSpaceRegression_Global_Rep.m` (simulated data) saves `mixCop_Global#_200_statespace_Z_regression_FF.mat`
- `VB_StateSpaceRegression_Global_Rep_MeanField.m` (simulated data) saves `mixCop_Global#_200_statespace_Z_regression_FF_MF.mat`
- `VB_StateSpaceRegression_Global_Rep_RealData.m` (Fama–French data) saves `mixCop_Global#_571_statespace_Z_regression_FF_RealData_<data>.mat`
- `VB_StateSpaceRegression_Global_Rep_MeanField_RealData.m` (Fama–French data) saves `mixCop_Global#_571_statespace_Z_regression_FF_MF_RealData_<data>.mat`

**Local boosting** uses `num_some = 50`, `num_chosen = 50` and `prior.sig2 = 0.1`. Only the first 50 time points have the Z prior, and later innovations are normal with variance `prior.sig2`:

- `VB_StateSpaceRegression_Local_Rep.m` (simulated data) saves `mixCop_Local#_50_statespace_sv_Z_regression.mat`
- `VB_StateSpaceRegression_Local_Rep_RealData.m` (Fama–French data) saves `mixCop_Local#_50_statespace_sv_Z_regression_FF_RealData_<data>.mat`

For the Fama–French runs, set `y = FoodRF_stan` (`<data>` is `Food`) or `y = AgricRF_stan` (`<data>` is `Agric`, or `Agri` for local boosting). The `MeanField` scripts use a diagonal precision matrix for each component.

### HMC benchmark

`MCMC_HMC.m` in each `MCMC` folder runs the No-U-Turn sampler (Hoffman and Gelman, 2014) with `burn = 5000` warm-up iterations and `nit = 100000` further iterations. Before you run it:

- Make sure the main loop covers all the iterations: `for i=1:s`.
- Change any save path that starts with `/scratch`, which is a folder on our cluster.
- In Example 2, use `num_some = num_states` and `prior.sig2 = 1`. For the files ending in `_50.mat`, use `num_some = 50` and `prior.sig2 = 0.1`.
- For the simulated data in Example 2, load `Zdata.mat` instead of `FamaFrenchData.mat`, and remove the lines that set `y`, `x1`, `x2` and `x3`.

`plotting.m` reads the draws from `Post1.theta` (bimodal prior), `Post1_MixT_VS.theta` (variable selection prior), `Post_Z.theta` (Z prior) and `Post.theta` (Example 2).

### Copula comparison

`functions/SL2022` contains the t copula method of Smith and Loaiza-Maya (2023). Run `S_polypharm_logistic_reg_tcop_DG.m` from its own folder, after setting the prior or data set and the output name in the script. It saves one file for each of four transformations: none, `YJ`, `YJdouble` and `iGH`.

The Example 1 version is set up for the two mixture priors. For the Z prior, change the prior term in `Derivatives/log_posterior_polypharm.m` to use `zpdf_general.m` from `Example1/Z`.

`Example1/Results/functions/SLN2020` contains the earlier Gaussian copula method of Smith, Loaiza-Maya and Nott (2020). It is not used in the figures.

## Main functions

| Function | Purpose |
|---|---|
| `obtain_grad_logposterior_logit_some.m` (Example 1), `obtain_grad_param_statespace_sv_Z_higherdim.m` (Example 2) | Log posterior and its gradient |
| `obtain_grad_q.m` | Log density of the mixture approximation and its gradient |
| `SampleFromMixture_Weight.m` | Draws from the mixture approximation |
| `initialisation_global_update_used.m`, `initialisation_local_update_used.m` | Starting values for the latent variables in a new component |
| `initialisation_global_parameter.m` (Example 1) | Starting values for the global parameters in a new component |
| `calculating_RKL.m` (Example 1), `calculating_RKL_higherdim.m` (Example 2) | Criterion for choosing which latent variables are poorly approximated |
| `obtain_index_full_randeffect.m` (Example 1), `chol_pattern_indices.m` (Example 2) | Sparsity pattern of the Cholesky factor of the precision matrix |
| `NUTS_mixnom_logistic.m` | No-U-Turn sampler |

## Data

| File | Contents |
|---|---|
| `polypharm_data.mat` | Polypharmacy data (Hosmer, Lemeshow and Sturdivant, 2013): 500 subjects with 7 observations each. Column 1 is the response, column 2 is the subject, and columns 3–9 are the covariates. |
| `Zdata.mat` | Simulated data for Example 2: 200 time points, with the true coefficients in `beta1` to `beta4`. |
| `FamaFrenchData.mat` | 571 daily observations from 22 May 2023 to 29 August 2025: returns for the Food and Agriculture industries and the three Fama–French factors. The models use the variables ending in `_stan`, which are scaled to unit variance. |

## Notes on reproducibility

- The boosting and HMC scripts don't set a random seed, so a rerun gives slightly different numbers. The saved results in this repository are the ones used for the paper.
- The saved HMC files contain 1,000 thinned draws, because the full files are too large to include. The figures in the paper use the full set of draws, so HMC curves made from these files may look slightly different.

## Licence and credits

This repository is released under the GNU General Public License v3.0 (see `LICENSE`). It includes functions by other authors: `logdet.m` (Dahua Lin), `ssvkernel.m` (Hideaki Shimazaki), and copula code adapted from the two Smith et al. papers below.

## References

- Hoffman, M. D. and Gelman, A. (2014). The No-U-Turn sampler: adaptively setting path lengths in Hamiltonian Monte Carlo. *Journal of Machine Learning Research*, 15(1), 1593–1623.
- Hosmer, D. W., Lemeshow, S. and Sturdivant, R. X. (2013). *Applied Logistic Regression*. John Wiley & Sons.
- Smith, M. S. and Loaiza-Maya, R. (2023). Implicit copula variational inference. *Journal of Computational and Graphical Statistics*, 32(3), 769–781.
- Smith, M. S., Loaiza-Maya, R. and Nott, D. J. (2020). High-dimensional copula variational approximation through transformation. *Journal of Computational and Graphical Statistics*, 29(4), 729–743.
