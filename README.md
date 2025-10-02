# Boosting & Additive Trees (ESL Ch. 10) — Theoretical README

This project implements a full **gradient boosted decision tree (GBDT)** pipeline and explains it using the vocabulary of **Chapter 10: Boosting and Additive Trees** from *The Elements of Statistical Learning (ESL)*.

The code constructs a rich feature map \(\phi(x)\) from paired time series segments \((A,B)\) and learns an **additive model in tree basis functions** by **forward stagewise optimization** of **binomial deviance**, with **shrinkage** and **stochastic subsampling**. Cross-validated early stopping and pre-boosting screening regularize the fit; artifacts persist the fitted ensemble and the exact feature map used.

---

## 1) Statistical framing (ESL Ch. 10)

### Additive trees and loss
We model the log-odds as an additive expansion of small trees:
\[
f_M(x)=\sum_{m=1}^M \nu\,\beta_m\,T_m(x),\quad
\Pr(Y=1\mid x)=\sigma\!\big(f_M(x)\big),\ \ \sigma(z)=\tfrac{1}{1+e^{-z}}.
\]

Training minimizes **binomial deviance** (logistic loss) via **forward stagewise additive modeling**:
1. compute **pseudo-residuals** (negative gradients of deviance),
2. fit a small tree \(T_m\) to those residuals,
3. update \(f\leftarrow f+\nu\,\beta_m\,T_m\).

### 1.1) Tree basis function \(T_m(x)\): formal definition

The \(m\)-th **regression-tree basis function** added at stage \(m\) is a real-valued, piecewise-constant function:
\[
T_m(x) \;=\; \sum_{j=1}^{J_m} c_{jm}\;\mathbf{1}\{x \in R_{jm}\},
\]
where
- \(R_{jm}\) are the terminal regions (leaves) of the \(m\)-th tree, forming a partition of the feature space;
- \(c_{jm}\) is the score assigned to region \(R_{jm}\);
- \(J_m\) is the number of leaves (roughly \(J_m \approx 2^{\text{depth}}\)).

**Construction at stage \(m\)** (forward stagewise):
1. Compute **pseudo-residuals** at the current model \(f_{m-1}\):
   \[
   r_{im} \;=\; -\,\left.\frac{\partial \ell(y_i, f(x_i))}{\partial f}\right|_{f=f_{m-1}(x_i)} .
   \]
   For logistic (binomial deviance), these are the negative gradients of deviance.
2. Fit a **small CART tree** to predict \(r_{im}\) from \(x_i\), which determines the regions \(R_{jm}\).
3. Set **leaf values** by (per-leaf) 1-D optimization:
   \[
   c_{jm} \;=\; \arg\min_{c}\; \sum_{x_i \in R_{jm}} \ell\!\big(y_i,\, f_{m-1}(x_i) + c\big).
   \]
   (Squared-error case: \(c_{jm}\) is the mean residual. For logistic, a Newton/line-search gives the optimal \(c_{jm}\).)

The stagewise update is then \(f_m(x) = f_{m-1}(x) + \nu\, T_m(x)\) with **shrinkage** \(\nu \in (0,1]\).

### 1.2) How splits are chosen (greedy CART under gradient boosting)

At each node with sample index set \(\mathcal{I}\), a candidate split on feature \(x_j\) at threshold \(s\) partitions \(\mathcal{I}\) into
\(\mathcal{I}_L=\{i\in\mathcal{I}: x_{ij}\le s\}\) and \(\mathcal{I}_R=\mathcal{I}\setminus\mathcal{I}_L\).
We pick \((j,s)\) to **maximize the reduction** in node objective (a greedy step).

**(A) Squared-error fit to residuals.** If stage targets are residuals \(r_i\),
\[
\text{Gain}(j,s)
= \sum_{i\in\mathcal{I}}(r_i-\bar r_{\mathcal{I}})^2
 -\Big[ \sum_{i\in\mathcal{I}_L}(r_i-\bar r_L)^2 + \sum_{i\in\mathcal{I}_R}(r_i-\bar r_R)^2 \Big].
\]

**(B) General losses (e.g., logistic/binomial deviance) with Newton approximation.**  
Let per-example gradient \(g_i=\partial \ell(y_i,f)/\partial f\) and Hessian \(h_i=\partial^2 \ell/\partial f^2\) at the current \(f\). For a set \(\mathcal{S}\), define \(G_{\mathcal{S}}=\sum_{i\in\mathcal{S}} g_i\), \(H_{\mathcal{S}}=\sum_{i\in\mathcal{S}} h_i\). With L2 leaf penalty \(\lambda\) and split penalty \(\gamma\), the **approximate gain** is
\[
\text{Gain}(j,s) \;=\; \tfrac{1}{2}\!\left(
\frac{G_L^2}{H_L+\lambda} + \frac{G_R^2}{H_R+\lambda} - \frac{G_T^2}{H_T+\lambda}
\right) - \gamma,
\]
where \(T\) is the parent node, \(L\) and \(R\) its children. The **leaf weight** for region \(\mathcal{S}\) is the Newton step
\[
w^* \;=\; -\,\frac{G_{\mathcal{S}}}{H_{\mathcal{S}}+\lambda}.
\]

**Practical constraints / regularization affecting splits**
- **Max depth / leaves (\(J\))**: caps interaction order and tree complexity.
- **Min child size / min \(H\)**: avoids tiny, unstable leaves.
- **\(\lambda,\gamma\)**: penalize large leaf weights and low-value splits.
- **Row/column subsampling** (\(\eta, q\)): decorrelate steps, reduce variance.
- **Histogram/quantile thresholds** (implementation): candidate \(s\) come from binned values for speed; the gain formulas still apply.

---

## 2) Data → feature map \(\phi(x)\)

Each example is a long-form dataframe grouped by `id`, with two segments per group:
- `period == 0` → segment **A**
- `period == 1` → segment **B**
- `value` → the measured series

From each \((A,B)\) pair, the pipeline computes a high-signal, **mostly robust** set of contrasts, summaries, dependence, change-point, and spectral descriptors (see the **Features Reference** below). A lightweight **dead-feature pruning** removes nearly-missing/constant columns; optional screens then down-select features before boosting.

---

## 3) Training procedure (high level)

1. **Feature extraction & pruning**  
   Build \(\phi(x)\) per group; drop “dead” features.

2. **(Optional) Screening** to stabilize boosting
   - **L1-logistic insights** (sparse linear view)  
   - **RFE** down to \(p^\*\)  
   - **Permutation importance** on a hold-out

3. **Cross-validated boosting**  
   - **K-fold StratifiedGroupKFold** (groups never split across folds)  
   - Stagewise additive trees with \((M,\nu,J,\eta,q)\)  
   - Early stopping chooses \(\hat M\); report OOF AUC.

4. **Final refit** on all data with the selected feature subset and (possibly) larger \(M\).

5. **Persist artifacts**: masks, names, RFF kernel, preprocessing, and the fitted booster.

6. **Inference** reconstructs the very same \(\phi(\cdot)\), applies masks/transforms, and returns \(\hat p(x)=\sigma(f_{\hat M}(x))\).

---

## 4) Hyperparameter dictionary (ESL ↔ libraries)

| ESL symbol | Meaning                          | LightGBM / XGBoost / CatBoost |
|------------|----------------------------------|--------------------------------|
| \(M\)      | # boosting steps (trees)         | `n_estimators` / `iterations`  |
| \(\nu\)    | shrinkage                        | `learning_rate`                |
| \(J\)      | interaction depth (tree size)    | `max_depth` (+ `num_leaves` LGBM) |
| \(\eta\)   | row subsample                    | `subsample`                    |
| \(q\)      | column subsample                 | `colsample_*` / `rsm`          |
| loss       | binomial deviance (logistic)     | `objective="binary"` / `binary:logistic` |
| \(\hat M\) | early-stopped size               | validation callbacks           |

Defaults in the script follow the **Chapter 10 recipe**: *small trees + shrinkage + subsampling*, choose \(M\) by validation.

---

## 5) CV protocol & leakage guards

- **StratifiedGroupKFold** ensures no group leakage between train/val.  
- **OOF AUC** aggregates fold performance.  
- **Leakage probes**:  
  (a) appends pure noise; (b) a synthetic *group-mean* signal. If either lifts AUC beyond small thresholds, training aborts.

---

## 6) Model interpretation

- **Relative variable importance** (a.k.a. relative influence): total split-gain per feature aggregated over all trees.  
- The fitted \(f(x)\) supports **partial dependence** and **ICE** (not plotted here, but recommended for auditing top features).

---

## 7) Features Reference (what the model uses)

Below is the **exhaustive list** produced by `_get_feature_names()` (grouped for readability). Names correspond one-to-one with columns of the design matrix after extraction.  

> Tip: Many items come in A/B pairs; “A_…” measures segment A alone, “B_…” measures segment B, while some quantify A↔B contrasts.

<details>
<summary><strong>Click to expand full feature list</strong></summary>

### Global A↔B contrasts
- `wasserstein`, `ks`, `mmd2_rff`  
- `qdiff_p10`, `qdiff_p25`, `qdiff_p50`, `qdiff_p75`, `qdiff_p90`  
- `acf1_diff_abs`, `arp10_lr_stat`, `ret_std_diff_abs`, `absret_acf1_diff_abs`

### Stationarity & components (A-only then B-only)
- A: `stat_trend_A`, `stat_block_A`, `stat_var_A`, `stat_spec_A`, `stat_dep_A`, `stat_adf_A`, `stat_kpss_A`, `stat_pp_A`
- B: `stat_trend_B`, `stat_block_B`, `stat_var_B`, `stat_spec_B`, `stat_dep_B`, `stat_adf_B`, `stat_kpss_B`, `stat_pp_B`

### Lengths (basic)
- `len_A`, `len_B`, `len_min`

### Near-boundary contrasts (trimmed windows)
- `nb64_w`, `nb64_ks`, `nb64_mmd`, `nb64_q10`, `nb64_q25`, `nb64_q50`, `nb64_q75`, `nb64_q90`

### Whole-series tests & moments (A+B concatenated)
- `chow_test`, `cusum_test`, `skew_diff_abs`, `kurt_diff_abs`, `entropy_diff`, `var_diff`, `slope_diff_abs`

### Time/position/length extras
- `len2_min`, `len2_max`, `len_ratio`, `log_len_A`, `log_len_B`, `sqrt_len_A`, `sqrt_len_B`, `n_eff_A`, `n_eff_B`

### Position & run structure (A-only, then B-only)
- A: `pos_max_A`, `pos_min_A`, `pos_bigjump_A`, `pos_cusumpeak_A`, `pos_medcross_A`, `rate_signchg_A`
- B: `pos_max_B`, `pos_min_B`, `pos_bigjump_B`, `pos_cusumpeak_B`, `pos_medcross_B`, `rate_signchg_B`

### Trends & curvature (A-only, then B-only)
- `slope_A_lin`, `curv_A_quad`, `slope_B_lin`, `curv_B_quad`

### Rolling variance slope & EWM contrasts
- `rollvar_slope_A`, `rollvar_slope_B`, `ewm_mean_diff_A`, `ewm_mean_diff_B`

### Run-length & ascent fraction
- `run_longest_A`, `run_fracpos_A`, `run_longest_B`, `run_fracpos_B`

### Simple spectral centroid (broadband proxy)
- `spec_centroid_A`, `spec_centroid_B`

### Rolling summaries (A-only)
For each block below, the suffixes are: `_mean`, `_std`, `_slope`, `_max`, `_min`, `_last_minus_first`.
- `roll_mean_A_*`
- `roll_var_A_*`
- `roll_logvar_A_*`
- `roll_acf1_A_*`
- `roll_qspread_A_*`
- Plus: `roll_kpss_rate_A`

### Rolling summaries (B-only)
(Same suffix pattern as A.)
- `roll_mean_B_*`
- `roll_var_B_*`
- `roll_logvar_B_*`
- `roll_acf1_B_*`
- `roll_qspread_B_*`
- Plus: `roll_kpss_rate_B`

### Frequency-domain block (A-only; requires PSD enabled)
- `A_band_lo`, `A_band_lomid`, `A_band_midhi`, `A_band_hi`  
- `A_band_lo_hi_ratio`, `A_band_lo_mid_ratio`  
- `A_rolloff85`, `A_rolloff95`  
- `A_centroid`, `A_spread`, `A_spec_skew`, `A_spec_kurt`  
- `A_alpha_1overf`  
- `A_peak_freq`, `A_peak_height_rel`, `A_peak_width_bins`, `A_peak_count`  
- `A_spec_entropy`, `A_spec_flatness_psd`

### Frequency-domain block (B-only; requires PSD enabled)
> **Note:** the code’s feature-name list contains a likely typo (`A_peak_width_bins` appears under B). The computed value is B’s peak width; the persisted name follows the list verbatim.
- `B_band_lo`, `B_band_lomid`, `B_band_midhi`, `B_band_hi`  
- `B_band_lo_hi_ratio`, `B_band_lo_mid_ratio`  
- `B_rolloff85`, `B_rolloff95`  
- `B_centroid`, `B_spread`, `B_spec_skew`, `B_spec_kurt`  
- `B_alpha_1overf`  
- `B_peak_freq`, `B_peak_height_rel`, `A_peak_width_bins` *(intended: `B_peak_width_bins`)*, `B_peak_count`  
- `B_spec_entropy`, `B_spec_flatness_psd`

### Spectral dissimilarity (A vs B; PSD enabled)
- `spec_L1_AB`, `spec_cos_AB`, `spec_KLsym_AB`

### Change-point scans (A+B concatenated; CP enabled)
- `cp_mmd_stat`, `cp_mmd_pos`, `cp_mosum_stat`, `cp_mosum_pos`,  
  `cp_cusum_stat`, `cp_cusum_pos`, `cp_energy_stat`, `cp_energy_pos`,  
  `cp_bs_count`, `cp_bs_top1_pos`, `cp_bs_top1_stat`,  
  `cp_near_boundary_frac`, `cp_min_dist_boundary`, `cp_median_dist_boundary`, `cp_count_valid`

### Robust distribution features (A-only)
- `A_iqr`, `A_idr`, `A_mad`, `A_mad_sigma`, `A_bowley_skew`, `A_moors_kurt`,  
  `A_trimmed_std80`, `A_winsor_std90`, `A_tukey15_frac`, `A_tukey30_frac`, `A_p95_over_p50`, `A_p50_over_p05`,  
  `A_ret_iqr`, `A_ret_mad`, `A_ret_bowley_skew`, `A_ret_abs_med`

### Robust distribution features (B-only)
- `B_iqr`, `B_idr`, `B_mad`, `B_mad_sigma`, `B_bowley_skew`, `B_moors_kurt`,  
  `B_trimmed_std80`, `B_winsor_std90`, `B_tukey15_frac`, `B_tukey30_frac`, `B_p95_over_p50`, `B_p50_over_p05`,  
  `B_ret_iqr`, `B_ret_mad`, `B_ret_bowley_skew`, `B_ret_abs_med`

### Robust A↔B differences
- `rob_iqr_diff_abs`, `rob_idr_diff_abs`, `rob_mad_diff_abs`,  
- `rob_bowley_diff_abs`, `rob_moors_diff_abs`

</details>

---

## 8) Files & artifacts

- `model.joblib` — the fitted stagewise additive trees (GBDT).
- `artifacts.joblib` — dictionary containing:
  - training config; feature-extraction flags;
  - RFF kernel (`omega`, `b`, `sigma`) used for MMD;
  - `prune_mask`, `selection_mask`, `selected_feature_names`;
  - preprocessing objects: `imputer`, and if enabled: `scaler`, `pca_model`.

---

## 9) Practical guidance

- Prefer **small \(\nu\)** (≤ 0.05) with more steps \(M\); stop by validation AUC.  
- Keep **\(\eta\)** in ~0.5–0.9; moderate **\(J\)** (e.g., depth 3–6).  
- Use **screening** when \(p\) is large vs. \(n\) or groups are small.  
- Audit **relative importance** and (optionally) **PDP/ICE** on top features.

---

### In one line
This pipeline builds a robust feature map from paired sequences and learns a **regularized additive tree** model exactly in the spirit of ESL Ch. 10: **forward stagewise** fitting of **small trees** to **pseudo-residuals**, with **shrinkage**, **stochastic subsampling**, and **validation-driven** model size.

