# ILG-Toolkit: All You Need for Landscape Genetics (title wip)

## Introduction

### Current Systems' limitations 
Genetic optimization algorithms, unreliable evaluation protocol.
 
### Field-Wise limitations 
Data scarcity and limited influence of current landscape on genetic distances.

### Proposed approach
Differentiable pipeline, new cross validation evaluation, pooled training to prevent overfitting on region-wise genetic noise.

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
Validated the pipeline on two different datasets, more than 20 regions

## Results

## Conclusions

## Appendix
