# ILG-Toolkit: All You Need for Landscape Genetics (title wip)

## Introduction

### Current systems' limitations 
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


## Experiments

### Tested on Wade et al. and Antunes et al. datasets
Validated the pipeline on two different datasets, with more than 200 samples across 14 regions and 3 different species. 

![](docs/assets/study_regions_two_panel_map.jpg) 

**Question**: do we want close up or panned out maps? Do we want to put the regions on the map?(I didn't not to leak the position)

### Tested against ResistanceGA 
Tested in the same conditions against the industry standard.

### Comprehensive pipeline testing
Tested on 2 models, 2 features sets and across multiple different regularization sigmas.

## Results

**Table 1A — Wade Wetland Salamanders (*Hemidactylium scutatum*, `5` regions, `68` populations, `884` LOPO test pairs)**

| Model | Sum $\Delta\text{NLL}$ | Wins | `ICC_raw` | `ICC_shape` | Mean $R^2$ | Mean $r$ | Mean $\rho$ | Train Time | Region Wins |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Empty Grid ($c_p \equiv 1$) | $+18.23$ | 35/68 | 0.000 | 0.000 | $+0.319$ | 0.568 | 0.628 | `< 1 min` | 0/5 |
| ResistanceGA2 (Geo) | $-44.04$ | 45/68 | 0.905 | 0.920 | $+0.425$ | 0.657 | 0.685 | `47.1 h` | 0/5 |
| LL Geo Single | $-52.97$ | **51/68** | 0.879 | 0.953 | $+0.393$ | 0.649 | 0.701 | `—*` | 0/5 |
| **LL Geo Pooled** | $-93.18$ | 47/68 | **0.990** | **0.992** | **$+0.447$** | 0.654 | 0.680 | `~1.45 h` | **3/5** |
| LL AE Single | $-47.92$ | 49/68 | `—` | `—` | `—` | `—` | `—` | `—*` | `—` |
| **LL AE Pooled** | **$-109.55$** | 49/68 | 0.975 | 0.983 | $+0.388$ | **0.705** | **0.716** | `—*` | 2/5 |

**Table 1B — Antunes Carpathian Newts (*L. montandoni* & *L. vulgaris*, `9` regions, `157` populations, `2,994` LOPO test pairs)**

| Model | Sum $\Delta\text{NLL}$ | Wins | `ICC_raw` | `ICC_shape` | Mean $R^2$ | Mean $r$ | Mean $\rho$ | Train Time | Region Wins |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Empty Grid ($c_p \equiv 1$) | $-132.08$ | 101/157 | 0.000 | 0.000 | $+0.285$ | 0.481 | 0.507 | `< 1 min` | 0/9 |
| ResistanceGA2 (Geo) | $+14.41$ | 119/157 | 0.864 | 0.888 | $-1.195$ | 0.520 | 0.565 | `129.8 h` | 2/9 |
| **LL Geo Single** | **$-460.39$** | **136/157** | 0.920 | 0.941 | $+0.307$ | **0.548** | **0.579** | `—*` | 3/9 |
| **LL Geo Pooled** | $-400.92$ | 127/157 | **0.945** | **0.952** | **$+0.328$** | 0.530 | 0.542 | `~0.68 h` | **4/9** |
| LL AE Single | $-274.68$ | 131/157 | `—` | `—` | `—` | `—` | `—` | `—*` | `—` |
| LL AE Pooled | $-336.34$ | 133/157 | 0.939 | 0.941 | $+0.317$ | 0.516 | 0.531 | `~0.68 h` | 0/9 |

> **Table Notes**
> - **`Region Wins (ICC > 0.90)`**: counts the number of regions where a model achieves the lowest (most negative) per-region `Sum ΔNLL` vs Log-Euclidean IBD **while satisfying `ICC_raw > 0.90`** 
> - **`Total Train Time`**: `ResistanceGA2` ran on Jed (`16` CPU cores/task); `ilg-toolkit` models ran on `1` GPU on Izar. Entries marked `—*` correspond to runs whose exact SLURM wall-clock logs are currently stored only on Izar and therefore now lost.


**TODO**: rerun the experiments on the GPUs in Kuma to have a shared benchmark for training time (original training time of alphaeart single is lost on Izar) and to recover information on LL AE single runs

### ILG-Toolkit's model is faster and better
Across all metrics log-libear model is consistently superior to ResistanceGA while being 30x-180x faster. ResistanceGA flips maps due to overfitting and collinearities, log-linear pooled is protected and sum delta nll flags it.

### Pooling prevents overfitting on region's noise but suffers on coarse features
Pooled models manage to reliably recover conductive landscape even in unsampled areas leveraging information from multiple regions, while being very robust to overfitting (higher ICC, does not flip). On low resolution features, like GEO, it risks underfitting.

### AlphaEarth recovers a more fine grained conductance grid and detects relevant sub-canopy information 
Models trained on AlphaEarth manage to detect barriers invisible on GEO rasters and is precise even where GEO models are quasi-blind (uniform forest).
<p align="center">
  <img src="docs/assets/pcsf_ne_barrier_zoom.png" width="100%"/>
</p>

## Conclusions

### Within region sum delta NLL & ICC are principled and reliable metrics
ICC> 0.9 and highest NLL reliably select the best conductance map across all models, while standard metrics (spearman and pearson r, R**2) systematically fail in regions with poor ecological signal and are not capable of separating the prediction edge given by the grid structure from what is obtained via the actual conductance maps.

### Superior, Reliable and Principled Pipeline
ILG-Toolkit is directly compatible with any size and type of embedding, and being extremely fast it allows for pooled LOPO training with exploratory sweeps to choose the best regularization sigma, then it is sufficient to select the best maps for each region choosing the best sum delta NLL for that region among all maps with an ICC > 0.9. (we could actually make a user ready script for this procedure)

## Appendix
We could add the best regions conductance maps, the tests on ResNet and per single region data. (Maybe we can do a quick test with a small MLP).

<p align="center">
  <img src="docs/assets/icc_vs_dnll_diagnostic_maps.png" width="100%"/>
</p>

**Proposal**: definitely replace IBD log baseline with empty grid so that (0,0) is the empty grid instead of it being (0, x) with x varying depending on the fold.

## TODO
Rerun the experiments on MLP and higher resolution (Izar has been closed, the data was there), adding the slope to the geo features to isolate AE unique findings. If we have time using a synthetic dataset to validate our claims on sum delta NLL and ICC as reliable standalone metrics.