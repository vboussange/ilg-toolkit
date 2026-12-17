# ILG-Toolkit: All You Need for Landscape Genetics (title wip)

## Introduction

### Current Systems' limitations 
Genetic optimization algorithms limited to a few hand-chosen rasters, unreliable evaluation protocol.
 
### Field-Wise limitations 
Data scarcity and limited influence of current landscape on genetic distances (presence of many confounders).

### Proposed approach
Differentiable pipeline, new cross validation evaluation, pooled training to prevent overfitting on region-wise genetic noise.

<p align="center">
  <img src="docs/assets/ilg-overview.webp" width="400" alt="Landscape features become conductance, effective resistance, and genetic predictions.">
</p>

## Related Work

### ResistanceGA & Circuitscape as industry standards
Pipelines used in majority of studies in this field, based on genetic optimization algorithms, limited to few hand chosen features.

### Circuit Theory
Principled modellization of the animal movement based on random walks on the graph.

### MLPE
Observation model widely used in the industry to model node specific random effects and address training samples' non indipendence.

## Method

### JaxScape 
End-to-end differentiable pipeline in JAX, using adjoint method, natively compatible with any ML model.

### LOPO and its evaluation metrics 
Sum delta NLL, ICC raw respectively as precision and confidence metrics.

### Geo foundation model's embeddings
Using AlphaEarth embeddings for higher resolution and more information on the landscape.

<p align="center">
  <img src="docs/assets/AlphaEarth.webp" width="550" alt="High resolution and multi-model world embeddings.">
</p>

## Experiments

### Tested on Wade et al. and Antunes et al. datasets
Validated the pipeline on two different datasets, with more than 200 samples across 14 regions and 3 different species. 
| | |
|:---:|:---:|
| ![](docs/assets/Antunes.png) | ![](docs/assets/Wade.jpg) |


### Tested against ResistanceGA (we could add CircuitScape?)
Tested in the same conditions against the industry standard.

### Comprehensive pipeline testing
Tested on 2 models, 2 features sets and across multiple different regularization sigmas.

## Results

**Wade (5 regions, 68 pops — LOPO)**

| Model | Sum $\Delta\text{NLL}$ | Wins | $V_{\text{grid}}$ | `ICC_raw` | `ICC_shape` | Mean $R^2$ | Mean $r$ | Mean $\rho$ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Empty Grid ($c_p \equiv 1$) | $+18.23$ | 35/68 | 0.000 | 0.000 | 0.000 | $+0.319$ | 0.568 | 0.628 |
| ResistanceGA2 (Geo) | $-44.04$ | 45/68 | 0.962 | 0.905 | 0.920 | $+0.425$ | 0.657 | 0.685 |
| LL Geo Single ($\sigma=3.0$) | $-52.97$ | **51/68** | 1.336 | 0.879 | 0.953 | $+0.393$ | 0.649 | 0.701 |
| **LL Geo Pooled ($\sigma=7.0$)** | $-93.18$ | 47/68 | 2.638 | **0.990** | **0.992** | **$+0.447$** | 0.654 | 0.680 |
| **LL AE Pooled ($\sigma=3.0$)** | **$-109.55$** | 49/68 | 1.353 | 0.975 | 0.983 | $+0.388$ | 0.705 | **0.716** |
| LL AE Pooled ($\sigma=7.0$) | $-88.07$ | 48/68 | 2.645 | 0.971 | 0.978 | $+0.227$ | **0.715** | 0.714 |

**Antunes (9 regions, 157 pops — LOPO)**

| Model | Sum $\Delta\text{NLL}$ | Wins | $V_{\text{grid}}$ | `ICC_raw` | `ICC_shape` | Mean $R^2$ | Mean $r$ | Mean $\rho$ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Empty Grid ($c_p \equiv 1$) | $-132.08$ | 101/157 | 0.000 | 0.000 | 0.000 | $+0.285$ | 0.481 | 0.507 |
| ResistanceGA2 (Geo) | $+14.41$ | 119/157 | 1.257 | 0.864 | 0.888 | $-1.195$ | 0.520 | 0.565 |
| **LL Geo Single ($\sigma=1.5$)** | **$-460.39$** | **136/157** | 1.051 | 0.920 | 0.941 | $+0.307$ | **0.548** | **0.579** |
| **LL Geo Pooled ($\sigma=1.0$)** | $-400.92$ | 127/157 | 0.949 | **0.945** | **0.952** | **$+0.328$** | 0.530 | 0.542 |
| LL AE Pooled ($\sigma=0.5$) | $-336.34$ | 133/157 | 0.574 | 0.939 | 0.941 | $+0.317$ | 0.516 | 0.531 |

> **Note:** All $\Delta\text{NLL}$ values use the **Log-Euclidean IBD** baseline ($d^{\text{IBD}}_{ij} = \ln d_{\text{pixel}}(i,j)$, Rousset 1997).


### ILG-Toolkit's model is faster and better
Across all metrics log-libear model is consistently superior to ResistanceGA while being 30x-180x faster. ResistanceGA flips maps due to overfitting and collinearities, log-linear pooled is protected and sum delta nll flags it.

### Pooling prevents overfitting on region's noise but suffers on coarse features
Pooled models manage to reliably recover conductive landscape even in unsampled areas leveraging information from multiple regions, while being very robust to overfitting. On low resolution features, like GEO, it risks underfitting.

### AlphaEarth recovers a more fine grained conductance grid and detects relevant sub-canopy information 
Models trained on AlphaEarth manage to detect barriers invisible on GEO rasters and is precise even where GEO models are quasi-blind (uniform forest).
<p align="center">
  <img src="docs/assets/pcsf_ne_barrier_zoom.png" width="100%"/>
</p>

## Conclusions

### Within region sum delta NLL & ICC are principled and reliable metrics
ICC> 0.9 and highest NLL reliably select the best conductance map across all models, while standard metrics (spearman and pearson r, R**2) systematically fail in regions with poor ecological signal and are not capable of separating the prediction edge given by the grid structure from what is obtained via the actual conductance maps.
<p align="center">
  <img src="docs/assets/icc_vs_dnll_diagnostic.png" width="100%"/>
</p>

### Superior, Reliable and Principled Pipeline
ILG-Toolkit is directly compatible with any size and type of embedding, and being extremely fast it allows for pooled LOPO training with exploratory sweeps to choose the best regularization sigma, then it is sufficient to select the best maps for each region choosing the best sum delta NLL for that region among all maps with an ICC > 0.9. (we could actually make a user ready script for this procedure)

## Appendix
We could add the best regions conductance maps, the tests on ResNet and per single region data.