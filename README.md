# Approximate Bayesian Computation SMC-PHD Filter

Reliable tracking of multiple targets in surveilled regions relies heavily on accurate modeling. However, real-world deployment of multitarget filters often hits the hurdle of **model misspecification**, where the expected spatio-temporal homogeneous conditions break down, and traditional probabilistic measurement models fail to represent the true data-generating mechanics.

To address this issue, a novel procedure is introduced based on **Approximate Bayesian Computation (ABC)** within the **Probability Hypothesis Density (PHD)** filtering framework. The described **ABC-PHD filter** replaces the standard update step of the Sequential Monte Carlo PHD (SMC-PHD) filter. Instead of relying on a potentially misspecified probabilistic measurement model, it uses an approximate deterministic model, achieving tracking performance close to that of a well-specified SMC-PHD and superior robustness under model misspecification.

The theoretical foundation and detailed analysis of this approach can be found in the paper *"Beyond Likelihood-Based SMC-PHD: Approximate Bayesian Multitarget Tracking"* by Petr Fiedler and Kamil Dedecius (Czech Technical University in Prague, submitted to EUSIPCO 2026).

## Repository Structure

The tracking algorithms and necessary components are provided as modular Python files, and they can be tested directly using the provided Jupyter notebooks:

- **`src/`**: Contains the core source code for the filters and models.
  - `SMCPHD.py`, `LikelihoodSMCPHD.py`: Base implementations of likelihood-based SMC-PHD.
  - `ABCSMCPHD.py`: Implementation of the proposed ABC-PHD filter.
  - Models & utilities: `CVM.py` (Constant Velocity Model), `MotionModel.py`, `MeasurementModel.py`, `GaussianMixture.py`, `ExoticMeasurements.py`, etc.
- **`gospapy/`**: Provides the evaluation metric for multitarget tracking models, the Generalized Optimal Sub-Pattern Assignment (GOSPA) metric.
- **`example_standard.ipynb`**: Simulation demonstrating tracking performance with standard observation setups.
- **`expample_gmm.ipynb`**: Simulation testing against model misspecifications using Gaussian Mixture distributions.
- **`figures/`**: Contains the plots generated from running the simulations.
- **`pickles/`**: Directory for cached tracking simulation data.

## Requirements

To run the simulation examples, Python 3 and the following dependencies are required:
- `numpy`
- `scipy`
- `matplotlib`
- `jupyter` (to run the `.ipynb` notebooks)

These can be installed via pip:
```bash
pip install numpy scipy matplotlib jupyter
```

## Usage

Launch Jupyter in the root of the repository and run one of the provided notebook examples to replicate the experiments.

```bash
jupyter notebook
```
From the interactive Jupyter session, open either `example_standard.ipynb` or `expample_gmm.ipynb` to execute the experiments block-by-block.
