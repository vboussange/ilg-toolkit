# ILG-Toolkit Research Handoff — Next Session Technical Briefing

## 0. Quick-Start Prompt for a New Chat (Copy & Paste in Italian)

> Ciao! Continuiamo il lavoro su `ilg-toolkit` partendo esattamente dallo stato attuale del progetto. Prima di proporre qualsiasi modifica o lanciare esperimenti, leggi attentamente:
> 1. `/scratch/izar/adelfio/ilg-toolkit/HANDOFF_NEXT_SESSION.md`
> 2. `/scratch/izar/adelfio/ilg-toolkit/results/presentation_master_document.md`
>
> Rispetta tutte le invarianti metodologiche documentate lì (`Log-Euclidean IBD`, `--pool-by evo_unit` su Antunes, metriche intra-regione, esportazione griglie + `ICC_raw`, nessun `4-nb ResistanceGA2`). Poi procedi con i 3 filoni della Phase-Next (diagnosi ottimizzatore/momentum, `ResidualMLP` piccolo $\le 64$ canali, e `Micro-CNN` sub-patch compatta a parità di parametri).

---

## 1. Workspace, Cluster & Key File Inventory

### 1.1 Environment & Hardware
- **Primary repository:** `/scratch/izar/adelfio/ilg-toolkit`
- **Python virtualenv:** `/scratch/izar/adelfio/ilg-toolkit/.venv/bin/python` (Python 3.12, JAX + Equinox + Lineax + Optax + `jaxscape`)
- **Plotting cache:** always set `MPLCONFIGDIR=/tmp/mpl_cache` when running Matplotlib scripts.
- **Clusters:**
  - **Izar (`sbatch`, GPU):** Used for all JAX/Equinox neural & log-linear runs (`1` GPU/task; template script `/scratch/izar/adelfio/ilg-toolkit/run_conductance_grids.sh`). Note: CPU-only partitions on Izar stall in the queue.
  - **Jed (CPU archive):** Only used previously for the `225`-fold `ResistanceGA2` LOPO benchmark (`/scratch/adelfio/rga_lopo/ilg-toolkit`, `account=master`, `partition=academic`, `qos=academic`). All `ResistanceGA2` results, task JSONs, and conductance grids have **already been imported** to `/scratch/izar/adelfio/ilg-toolkit/results/resistancega_lopo/` — do not rerun unless explicitly requested.

### 1.2 Datasets & Important Disk-State Note
- **Wade (`5` regions, `68` populations — salamander *Hemidactylium scutatum*):** `CWMA`, `GSMNP`, `ORR`, `PCSF`, `RRG`.
  - `Geo` (`14` channels: 12 ESA WorldCover one-hot + `elevation` + `road_density`): `/scratch/izar/adelfio/DeepILG/outputs/benchmark/processed/<REG>/`
  - `AlphaEarth` (`64` channels): `/scratch/izar/adelfio/ilg-toolkit/data/wade2025/processed_alphaearth/<REG>/`
  - **Important filesystem check (observed 2026-12-15):** `/scratch/izar/adelfio/ilg-toolkit/data/wade2025/fst/` is currently empty and `/scratch/izar/adelfio/DeepILG/data/wade2025/fst/` does not exist on disk. Verify or restore Wade `*_FST.csv` files (from git/backup/user or `/scratch/izar/adelfio/ilg-toolkit/results/pair_r2/*/pair_predictions.csv` if only targets are needed for offline checks) before launching new Wade runs.
- **Antunes (`9` regions, `157` populations — Carpathian newts across `3` evolutionary units):**
  - `Lm` (*L. montandoni*): `D_Lm`, `L_Lm`, `S_Lm`, `T_Lm`, `U_Lm`
  - `Lvv` (*L. vulgaris vulgaris*): `D_Lv`, `S_Lv`, `T_Lv`
  - `Lva` (*L. vulgaris ampelensis*): `LU_Lv`
  - `Geo` (`14` ch): `/scratch/izar/adelfio/ilg-toolkit/data/antunes/processed/<REG>/`
  - `AlphaEarth` (`64` ch): `/scratch/izar/adelfio/ilg-toolkit/data/antunes/processed_alphaearth/<REG>/`
  - `FST` matrices (verified present on disk): `/scratch/izar/adelfio/ilg-toolkit/data/antunes/fst/<REG>_FST.csv`

### 1.3 Core Code & Reports
- **Main training/evaluation runner & grid exporter:** `/scratch/izar/adelfio/ilg-toolkit/loop_wade.py`
- **Model implementations (`/scratch/izar/adelfio/ilg-toolkit/src/ilg_toolkit/models/`):**
  - `base.py` (`AbstractDistanceModel`, `ConductanceModel`, `EmbeddingDistanceModel`)
  - `ibd.py` (uses `jnp.log(distances)` for Log-Euclidean IBD)
  - `loglinear.py` (`LogLinearConductance`)
  - `resnet.py` (`ResNet9Conductance`)
- **Reports, Benchmark CSVs & Figures:**
  - Presentation master document: `/scratch/izar/adelfio/ilg-toolkit/results/presentation_master_document.md`
  - Self-contained export bundle (markdown + 12 PNGs + 6 vector PDFs): `/scratch/izar/adelfio/ilg-toolkit/results/presentation_export/`
  - Full numerical report: `/scratch/izar/adelfio/ilg-toolkit/results/full_benchmark_comparison.md`
  - Per-population LOPO lollipop CSVs: `/scratch/izar/adelfio/ilg-toolkit/results/lollipop_data/`
  - Legacy Linear-IBD archive (reference only, do not mix with current tables): `/scratch/izar/adelfio/ilg-toolkit/results/lin_IBD/`

---

## 2. Non-Negotiable Methodological Invariants

1. **Dual Null Baseline = Log-Euclidean IBD ($\ln d_{\text{pixel}}$) + Empty Conductance Grid ($c_p \equiv 1$):**
   - **Baseline 1 (`IBD`):** `ibd.py` applies `jnp.log(distances)` and `loop_wade.py` instantiates `IBDModel(patch_size=1)` so populations sharing a $32\times 32$ ($960\text{ m}$) patch still have strictly positive Euclidean distance $d_{\text{pixel}} > 0$. Conductance models remain at `patch_size=32`. Never revert to linear Euclidean IBD.
   - **Baseline 2 (`Empty Grid`, `UniformConductance`):** `uniform.py` evaluates a feature-independent uniform conductance surface ($c_p \equiv 1$) on the same $32\times 32$ lattice graph (`loop_wade.py --model empty_grid` and recorded automatically per fold as `empty_grid_test_nll`, `delta_nll_vs_empty`). This yields the exact additive decomposition:
     $$\Delta\mathrm{NLL}_{\text{vs IBD}} \;=\; \underbrace{\left(\mathrm{NLL}_{\text{empty}} - \mathrm{NLL}_{\text{IBD}}\right)}_{\text{pure 2D circuit-theory / boundary geometry}} \;+\; \underbrace{\left(\mathrm{NLL}_{\text{model}} - \mathrm{NLL}_{\text{empty}}\right)}_{\text{pure learned conductance-grid gain } (\Delta\mathrm{NLL}_{\text{vs Empty}})}$$
2. **Biological Grouping on Multi-Species Datasets:**
   - On **Antunes**, always pool by evolutionary unit (`--pool-by evo_unit`: `Lm`, `Lvv`, `Lva`) for `Log-Linear` (or shared-backbone `ms3` heads for multi-layer networks). Never pool `Lm` and `Lv` into a single shared conductance head.
3. **Evaluation Metrics (Always Joint & Strictly Within-Region):**
   - Never compute $R^2$, Pearson $r$, or Spearman $\rho$ across pooled regions (inter-region intercept shifts $\hat{\beta}_{0,g}$ confound grid quality). Always compute them **within each region $g$** and report `Mean ± SD`.
   - **Always export per-fold conductance grids (`<region>.npz` + `conductance_grid_stability.csv`)** and evaluate every new model under the **joint criterion `(ICC_raw ≥ 0.90 AND Sum ΔNLL_vs_IBD < 0 AND Sum ΔNLL_vs_Empty < 0)`**, alongside `V_cons` (spatial variance of consensus map $\bar{\ell}_p$) and `ICC_shape` (unit-contrast shape ICC).
   - **Why:** Comparing against `Empty Grid` proves that **`96.9%–98.6%`** of `ResNet9`'s apparent `-240` NLL gain on Antunes (`-236.37` out of `-239.63` / `-243.86` in 5-fold CV; `V_cons = 0.0002`, `ICC_raw = 0.17–0.20`) came purely from 2D circuit boundary geometry rather than learned landscape structure (`ΔNLL_vs_Empty = -3.26` Geo / `-7.49` AE).
4. **No Artificial `4-nb ResistanceGA2`:** Compare solely against native 8-neighbor `ResistanceGA2`.
5. **Mathematical Clarity Rule:** Define every variable, symbol, and acronym on first use. Reply to the user concisely in Italian with clickable `[label](file:///abs/path)` links.

---

## 3. Gold-Standard Baselines to Beat (Dual Baseline: Log-Euclidean IBD & Empty Grid $c_p \equiv 1$)

### 3.1 Wade (`5` regions, `68` populations)

| Model (CV Split) | Sum ΔNLL (vs IBD) | Wins (vs IBD) | Sum ΔNLL (vs Empty) | Wins (vs Empty) | $V_{\text{cons}}$ | `ICC_raw` | `ICC_shape` | Within-Region $R^2$ | Within-Region $r$ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `IBD` ($\ln d_{\text{pixel}}$, LOPO) | `0.00` | — | `-18.23` | `33/68` | — | — | — | `+0.323 ± 0.136` | `0.566 ± 0.106` |
| `Empty Grid` ($c_p \equiv 1$, LOPO) | `+18.23` | `35/68` | `0.00` | — | `0.000` | `0.000` | `0.000` | `+0.319 ± 0.116` | `0.568 ± 0.090` |
| `ResistanceGA2` (Geo, Single, LOPO) | `-44.04` | `45/68` | `-62.27` | `48/68` | `0.962` | `0.905` | `0.920` | `+0.425 ± 0.182` | `0.657 ± 0.125` |
| `LL Geo Single` ($\sigma=3.0$, LOPO) | `-52.97` | **`51/68`** | `-71.19` | **`55/68`** | `1.336` | `0.879` | `0.953` | `+0.393 ± 0.188` | `0.649 ± 0.129` |
| **`LL Geo Pooled`** ($\sigma=7.0$, LOPO) | `-93.18` | `47/68` | `-111.41` | `50/68` | `2.638` | **`0.990`** | **`0.992`** | **`+0.447 ± 0.233`** | `0.654 ± 0.200` |
| **`LL AE Pooled`** ($\sigma=3.0$, LOPO) | **`-109.55`** | `49/68` | **`-127.78`** | `52/68` | `1.353` | `0.975` | `0.983` | `+0.388 ± 0.530` | `0.705 ± 0.217` |
| `LL AE Pooled` ($\sigma=7.0$, LOPO) | `-88.07` | `48/68` | `-106.30` | `49/68` | `2.645` | `0.971` | `0.978` | `+0.227 ± 1.008` | **`0.715 ± 0.252`** |
| `Empty Grid` ($c_p \equiv 1$, 5f) | `+12.19` | `27/68` | `0.00` | — | `0.000` | `0.000` | `0.000` | `+0.281 ± 0.138` | `0.534 ± 0.119` |
| `ResNet9 Geo ch16` (`0.08, 0.015`, 5f) | `+5.50` | `35/68` | `-6.68` | `47/68` | `0.021` | `0.416` | `0.364` | `+0.336 ± 0.174` | `0.577 ± 0.142` |
| `ResNet9 AE ch16` (`0.02, 0.004`, 5f) | `+16.40` | `27/68` | `+4.21` | `39/68` | `0.0001` | `0.147` | `0.148` | `+0.282 ± 0.139` | `0.536 ± 0.119` |

### 3.2 Antunes (`9` regions, `157` populations)

| Model (CV Split) | Sum ΔNLL (vs IBD) | Wins (vs IBD) | Sum ΔNLL (vs Empty) | Wins (vs Empty) | $V_{\text{cons}}$ | `ICC_raw` | `ICC_shape` | Within-Region $R^2$ | Within-Region $r$ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `IBD` ($\ln d_{\text{pixel}}$, LOPO) | `0.00` | — | `+132.08` | `56/157` | — | — | — | `+0.236 ± 0.266` | `0.426 ± 0.290` |
| `Empty Grid` ($c_p \equiv 1$, LOPO) | `-132.08` | `101/157` | `0.00` | — | `0.000` | `0.000` | `0.000` | `+0.285 ± 0.305` | `0.481 ± 0.300` |
| `ResistanceGA2` (Geo, Single, LOPO) | `+14.41` | `119/157` | `+146.48` | `113/157` | `1.257` | `0.864` | `0.888` | `-1.195 ± 3.455` | `0.520 ± 0.292` |
| **`LL Geo Single`** ($\sigma=1.5$, LOPO) | **`-460.39`** | **`136/157`** | **`-328.31`** | **`136/157`** | `1.051` | `0.920` | `0.941` | `+0.307 ± 0.282` | **`0.548 ± 0.264`** |
| **`LL Geo Pooled evo_unit`** ($\sigma=1.0$, LOPO) | `-400.92` | `127/157` | `-268.84` | `128/157` | `0.949` | **`0.945`** | **`0.952`** | **`+0.328 ± 0.314`** | `0.530 ± 0.292` |
| **`LL AE Pooled evo_unit`** ($\sigma=0.5$, LOPO) | `-336.34` | `133/157` | `-204.27` | `117/157` | `0.574` | `0.939` | `0.941` | `+0.317 ± 0.303` | `0.516 ± 0.285` |
| `Empty Grid` ($c_p \equiv 1$, 5f) | `-236.37` | `112/157` | `0.00` | — | `0.000` | `0.000` | `0.000` | `+0.263 ± 0.309` | `0.495 ± 0.279` |
| `ResNet9 Geo ms3 ch16` (`0.04, 0.008`, 5f) | `-239.63` | `113/157` | `-3.26` | `88/157` | **`0.0002`** | `0.172` | `0.163` | `+0.266 ± 0.306` | `0.497 ± 0.277` |
| `ResNet9 AE ms3 ch16` (`0.02, 0.004`, 5f) | `-243.86` | `114/157` | `-7.49` | `91/157` | **`0.0002`** | `0.203` | `0.196` | `+0.265 ± 0.310` | `0.497 ± 0.279` |

---

## 4. Technical Roadmap for Phase-Next Experiments

### Direction A — Optimizer Conditioning, Momentum & Non-Convergence Diagnostics
- **Current optimizer code (`loop_wade.py:808–865`):**
  - `LogLinearConductance` uses `optax.lbfgs()` (default `memory_size=10`, `gradient_tolerance=1e-6`). While `Geo` converges in ~100–250 steps, `Wade AlphaEarth Pooled` at $\sigma \ge 1.5$ stops at step limit (`0/68` formally converged at 400–800 steps) due to correlated `64`-channel Hessian ill-conditioning (plus soft-capping at `max_conductance=1000`, `_CAP_SCALE=0.1` in `loglinear.py`).
  - `ResNet9` currently uses `optax.adamw(lr=1e-4)` for backbone/head weights (`300` steps) and `optax.adam(lr=2e-2)` for scalars — a very conservative step budget without learning-rate warmup/cosine decay.
- **Concrete next tests:**
  1. Test `optax.lbfgs(memory_size=50)` + feature standardization/whitening (zero-mean unit-variance per training fold, or PCA decorrelation) on `Wade AE Pooled` to verify whether formal convergence (`gradient_tolerance=1e-6`) recovers additional out-of-sample `ΔNLL` at $\sigma = 3.0\text{–}7.0$.
  2. For small non-linear neural models (`MLP` / `Micro-CNN`), benchmark **full-batch `float64` `L-BFGS` (`SiLU`/`GELU`)** vs **SGD + Nesterov momentum (`nesterov=True`) with cosine decay & warmup** vs **`AdamW` (`lr ∈ [3e-3, 1e-2]`, cosine schedule, `500–1000` steps)**, logging final gradient norm $\|\nabla \mathcal{L}\|_2$, training NLL, test `ΔNLL`, and `ICC_raw`.

### Direction B — Small Patch-Averaged `ResidualMLPConductance` (`hidden_dim ∈ {8, 16, 32, 64}`)
- **Why this is the highest-value next experiment:**
  - `LogLinearConductance` cannot model pairwise environmental interactions (e.g. `elevation × crop` or `road_density × forest`), whereas `ResNet9 ch16` (~`78k` params) suffered a ~`1,000×` parameter-to-population excess (`68–157` populations) and collapsed to a flat grid under strong regularization.
  - A patch-averaged `ResidualMLPConductance` (new module `/scratch/izar/adelfio/ilg-toolkit/src/ilg_toolkit/models/mlp.py` inheriting `ConductanceModel` just like `LogLinearConductance`) runs on `$32\times 32$` patch-averaged features, making **full LOPO CV** fast (no per-pixel conv forward/backward pass).
- **Recommended parameterization (critical lesson from `ResNet9`):**
  1. **Residual skip around `Log-Linear`:**
     $$\eta_{p,s} \;=\; \left(\mathbf{x}_p^\top \mathbf{w}_{\text{lin},s} + b_{0,s}\right) \;+\; \mathbf{v}_s^\top \mathrm{SiLU}\!\left(W_1 \mathbf{x}_p + \mathbf{b}_1\right), \qquad c_{p,s} = c_{\min} + \exp_{\text{capped}}(\eta_{p,s})$$
     where $W_1 \in \mathbb{R}^{h \times D_{\text{in}}}$ is shared within the `evo_unit` pool (or `ms3` multi-species head), $h \in \{8, 16, 32, 64\}$, and $(\mathbf{w}_{\text{lin},s}, \mathbf{v}_s)$ are species-specific output weights.
     - *Advantage:* Decoupled Gaussian Ridge priors $(\sigma_{\text{lin}}, \sigma_{\text{mlp}})$ guarantee that as $\sigma_{\text{mlp}} \to 0$, the model gracefully recovers the exact `Log-Linear` map (`ICC ≥ 0.94`) rather than collapsing to an empty uniform grid! Any gain above `Log-Linear` cleanly isolates genuine non-linear interactions.
  2. **Smooth activations + `float64`:** Use `jax.nn.silu` (infinitely smooth, friendly to `L-BFGS` and Nesterov momentum) instead of ReLU kinks.
  3. **Start small (`h ∈ {8, 16, 32}` first, then `64`):**
     - On `Geo` (`14` ch): `h=8` has `129` MLP weights (+`14` linear); `h=16` has `257`; `h=32` has `513`; `h=64` has `1,025`.
     - On `AlphaEarth` (`64` ch): `h=8` has `529`; `h=16` has `1,057`; `h=32` has `2,113`; `h=64` has `4,225`.
- **Execution order:** Benchmark first on **`Antunes Lvv/Lm`** and **`Wade GSMNP/PCSF/ORR`** using full LOPO, checking **`ICC_raw ≥ 0.90`**, **`V_cons`**, and **out-of-sample `Sum ΔNLL`** against `LL Geo Pooled/Single` and `LL AE Pooled`.

### Direction C — Ultra-Compact Sub-Patch `MicroCNNConductance` (MLP-Comparable Parameter Count)
- **Why `ResNet9Conductance` (`resnet.py`) failed at downsizing:**
  1. Hardcodes 7 `3×3` conv layers and `GroupNorm(8, C)` (requiring channels divisible by `8` and **wiping out absolute patch-level channel means**, blinding it to baseline elevation/forest composition!).
  2. Uses global spatial mean pooling inside each `32×32` patch, diluting narrow `30 m` linear barriers (e.g., canyons, streams, highways) by $1/32$.
  3. Even at `ch16` (`16-32-64`), `ResNet9` still has `~78,000` parameters (`100×–600×` larger than `h=8..32` MLPs).
- **Recommended `MicroCNNConductance` architecture (`src/ilg_toolkit/models/micro_cnn.py`, ~250–1,300 params):**
  1. **`1×1` bottleneck convolution:** projects `D_in` (`14` or `64`) raw `30 m` channels $\to C_{\text{bot}} \in \{4, 8\}$ channels (`14×4 + 4 = 60` params on `Geo`; `64×4 + 4 = 260` params on `AE`). **No `GroupNorm`** (apply global dataset/fold standardization or keep raw `[0,1]` covariates so absolute levels are preserved).
  2. **1 lightweight spatial block:** a single depthwise `3×3` (or `5×5`) + `1×1` pointwise conv with `SiLU` (`~60–150` params) to detect sub-patch spatial edges/steepness/gorges directly at `30 m` before pooling.
  3. **Multi-statistic sub-patch pooling (`[mean, max, std]`):** pool the `32×32` patch into `3 × C_bot` features (`12` or `24` values per patch) so a narrow `30 m` barrier or steep canyon wall inside a `960 m` forested patch registers in `max`/`std` even when `mean` looks average!
  4. **Linear/MLP species head + `Log-Linear` residual skip:** combine with patch-averaged `Log-Linear` baseline ($\sigma_{\text{lin}}$ fixed near optimal, $\sigma_{\text{cnn}}$ swept tightly) for a total of **`~250–450` params on `Geo`** and **`~700–1,300` params on `AE`** — **60×–300× smaller than `ResNet9 ch16`**, matching the small `ResidualMLP` budget, and directly testable on **5-fold CV** first (then LOPO if promising).
- **Strict Gating Rule:** Build and evaluate `ResidualMLP` (Direction B) **before** `Micro-CNN` (Direction C). If `Micro-CNN` outperforms both `Log-Linear` AND parameter-matched `ResidualMLP` with `ICC_raw ≥ 0.90`, that isolates pure **sub-patch 2D spatial morphology** (as opposed to patch-averaged non-linearity). If it ties or falls back to `ICC < 0.90`, that decisively closes the CNN line in favor of regularized `Log-Linear` / `ResidualMLP` for the paper.
