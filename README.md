# AirDRIVE: Physics-Guided Probabilistic Spatio-Temporal GNN for 72-Hour $\text{PM}_{2.5}$ Forecasting

**AirDRIVE** (*Air-quality forecasting with DRIVer Ensembles*) is a physics-guided probabilistic spatio-temporal graph neural network (ST-GNN) designed for multi-day (0–72 hour) fine particulate matter ($\text{PM}_{2.5}$) forecasting across 184 Chinese cities.

Unlike purely data-driven forecasters that ignore atmospheric transport physics—or benchmark protocols that assume perfect future weather at inference time—AirDRIVE **forecasts its own weather drivers** strictly from historical observations, evolves $\text{PM}_{2.5}$ through an explicit **semi-implicit physics core**, and outputs a **32-member probabilistic ensemble** trained with the fair Continuous Ranked Probability Score (CRPS).

---

## Key Features

* **History-Only Weather Driver Forecasting:** A probabilistic driver module predicts six future meteorological drivers (`u950`, `v950`, boundary-layer height, total precipitation, `RH950`, and `K-index`) from the past 72 hours alone, eliminating future-information leakage.
* **Explicit Atmospheric Physics Core:** Advances $\text{PM}_{2.5}$ over a directed city graph using unconditionally stable, non-negative semi-implicit sub-stepping ($\Delta t = 1\text{ h}$) across six physical processes:
  * Wind-driven advection
  * Graph diffusion
  * Boundary-layer height (BLH) dilution
  * Precipitation wet scavenging
  * Diluted diurnal and weekly emissions with AR(1) multiplicative noise
  * Domain boundary inflow (across 13 convex-hull cities)
  * *Corrected by a small, bounded learned residual.*
* **Probabilistic Ensemble Output:** Generates a 32-member ensemble (8 weather scenarios $\times$ 4 emission-noise samples) at test time, providing uncertainty quantification, exceedance probabilities (e.g., against WHO guidelines), and a robust median point forecast.
* **Controlled Multi-Family Benchmark:** Evaluated on the public **KnowAir** dataset under a strict chronological 2:1:1 split against **18 baselines** spanning five model families.

---

## Architecture Overview

AirDRIVE operates over a directed city graph of **184 nodes** and **3,794 edges** and consists of three coupled components:

1. **Probabilistic Driver Module (Stage 1):** Encodes the past 72 hours of weather drivers and calendar features with a 2-layer GRU (`hidden_size=64`) and graph mixing, then decodes spatially coherent 72-hour weather scenarios using per-city and domain-shared noise vectors.
2. **History Encoder:** A 2-layer GRU (`hidden_size=64`) with graph mixing that processes historical $\text{PM}_{2.5}$, missing-value masks, meteorological variables, and calendar features to produce missing-state initializations ($x_0$), diurnal/weekly emission profiles, and bounded residual inputs.
3. **Physics-Structured Graph Dynamics:** Integrates $\text{PM}_{2.5}$ forward in 3 one-hour sub-steps per 3-hour forecast step via a semi-implicit update:

$$x_i^{\text{new}} = \frac{x_i + \Delta t \left(A_i + I_i + D_i + E_i + r_i^{\text{add}} + \max(r_i^{\text{rate}}, 0)x_i\right)}{1 + \Delta t \left(k_i^{\text{out}} + k_d W_i + \lambda_i^{\text{ent}} + \lambda_i^{\text{wet}} + \lambda_0 + \max(-r_i^{\text{rate}}, 0)\right)}$$

---

## Dataset & Experimental Protocol

Experiments use the public **KnowAir** dataset (3-hourly $\text{PM}_{2.5}$ and ERA5 meteorological reanalysis across 184 Chinese cities, 2015–2018, 18 variables per city):

| Split | Years | Stride | Forecast Origins |
| :--- | :--- | :---: | :---: |
| **Training** | 2015–2016 | 2 | 2,901 |
| **Validation** | 2017 | 8 | 360 |
| **Test** | 2018 | 1 | 2,873 |

* **Forecast Window:** Past 24 steps (72 h) $\rightarrow$ Future 24 steps (72 h), 3-hour resolution.
* **Missing Values:** Zero $\text{PM}_{2.5}$ entries (0.38%) are treated as missing and masked in both training loss and evaluation metrics.
* **Preprocessing:** Standardized using training-year statistics only; BLH is log-transformed and precipitation is transformed via $\log(1+x)$.
* **Graph Construction:** Following PM2.5-GNN, directed edges connect cities within $3^\circ$ latitude/longitude where fewer than 3 terrain grid cells along the connecting line rise more than $1,200\text{ m}$ above either city (184 nodes, 3,794 directed edges, 13 boundary cities).

---

## Results (KnowAir 2018 Test Set, 0–72 h)

AirDRIVE achieved the **lowest error across all four metrics** against 18 baselines spanning statistical, machine-learning, deep-learning, spatio-temporal GNN, and physics-guided GNN families:

| Rank | Model | Family | MSE ($(\mu\text{g/m}^3)^2$) | RMSE ($\mu\text{g/m}^3$) | MAE ($\mu\text{g/m}^3$) | SMAPE (%) |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: |
| **1** | **AirDRIVE (ours)** | **Physics-guided ST-GNN** | **946.23** | **30.76** | **19.34** | **42.90** |
| 2 | ASTGCN | Spatio-temporal GNN | 985.30 | 31.39 | 19.92 | 44.00 |
| 3 | ARIMA | Statistical time series | 1020.80 | 31.95 | 20.66 | 45.08 |
| 4 | MLP | Deep learning | 958.16 | 30.95 | 20.75 | 45.45 |
| 5 | CNN-LSTM | Deep learning | 968.17 | 31.12 | 20.89 | 45.50 |
| 6 | 1D-CNN | Deep learning | 964.78 | 31.06 | 21.03 | 46.17 |
| 7 | Random Forest | Machine learning | 1002.88 | 31.67 | 21.25 | 45.77 |
| 8 | T-GCN | Spatio-temporal GNN | 991.17 | 31.48 | 21.30 | 46.43 |
| 9 | AirPhyNet | Physics-guided GNN | 1009.30 | 31.77 | 21.31 | 47.00 |
| 10 | LightGBM | Machine learning | 987.75 | 31.43 | 21.37 | 46.57 |

* **Relative MAE Reduction:** AirDRIVE reduces MAE by **2.9%** over ASTGCN (strongest baseline), **6.4%** over ARIMA, **9.2%** over AirPhyNet (physics-guided baseline), and up to **21.3%** over VAR ($24.56~\mu\text{g/m}^3$).

---

## Training Configuration & Environment

* **Stack:** Python 3, PyTorch, NumPy, pandas, scikit-learn, LightGBM, statsmodels, SciPy, Matplotlib
* **Hardware:** Single NVIDIA Tesla T4 GPU (16 GB) via Kaggle Notebooks / Google Colab Pro
* **Optimizer:** Adam (`lr=1e-3`, `weight_decay=1e-5`, gradient clipping at `1.0`)
* **Loss Function:** Fair CRPS on observed $\text{PM}_{2.5}$ + `0.01` $\times$ residual penalty
* **Schedule:** 15 epochs (driver) / 30 epochs (dynamics) with early stopping (`patience=5`)
* **Batch Size:** 16 forecast windows (8 at evaluation)
* **Ensemble:** 8 driver samples during training (true drivers mixed in 25% of batches); 32 members at test time (forecast drivers only)
* **Reproducibility:** Fixed random seed `42` across all components

---

## Limitations & Future Work

* **Multi-Seed & Ablation Studies:** Current results come from a single training run (`seed=42`). Future work includes multi-seed variance reporting, lead-time block breakdowns, probabilistic calibration metrics (CRPS, interval coverage), and per-term physics ablations.
* **Operational Weather & Regional Transfer:** Replacing the learned driver module with operational ensemble weather forecasts and adapting AirDRIVE to local station networks (e.g., Bangladesh national air-quality monitoring).

---

## Authors

* **Md. Saimum Islam Hamza** — AirDRIVE architecture, physics dynamics, CRPS training
* **Sharif Md. Husain** — Baseline implementations, evaluation pipeline, comparative analysis

---

## Acknowledgments & License

* KnowAir dataset and city-graph construction protocol are adapted from **PM2.5-GNN** (Wang et al., *ACM SIGSPATIAL*, 2020).
* *Add your chosen repository license here (e.g., MIT License).*
