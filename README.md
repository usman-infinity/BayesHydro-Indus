<div align="center">

# 🌊 BayesHydro-Indus

### Bayesian Hydro-Risk Modeling for the Indus Basin

[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Interactive%20Dashboard-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![License](https://img.shields.io/badge/License-Research-blue.svg)](#license)
[![Open-Meteo](https://img.shields.io/badge/Data-Open--Meteo-00A0B0)](https://open-meteo.com/)

**A reproducible research scaffold for uncertainty-aware flood and salinity risk analysis across four hydro-meteorological nodes in Punjab, Pakistan.**

[Features](#-key-features) • [Architecture](#-architecture) • [Quick Start](#-quick-start) • [Research Scope](#-research-scope) • [Repository Map](#-repository-map)

</div>

---

> [!WARNING]
> **Research prototype — not an operational forecasting system.** The available dataset does not contain independently observed flood or salinity events. Flood and salinity labels are explicitly constructed proxy targets from weather and soil-moisture thresholds. Reported metrics evaluate these proxies, not verified real-world events.

## 🌐 Overview

**BayesHydro-Indus** integrates Open-Meteo weather and soil-moisture data, directed graph convolutions, recurrent temporal modeling, Monte Carlo dropout uncertainty estimation, calibration metrics, and an interactive Streamlit scenario explorer.

The repository supports end-to-end experimentation across four connected basin nodes:

| Node | Region | Coordinates |
|---|---|---|
| `Okara_Upstream` | Okara | 30.8081° N, 73.4458° E |
| `Sahiwal_Central` | Sahiwal | 30.6682° N, 73.1114° E |
| `Pakpattan_Sutlej` | Pakpattan | 30.3410° N, 73.3866° E |
| `Vehari_Downstream` | Vehari | 30.0452° N, 72.3489° E |

## ✨ Key Features

- 🗺️ **Four-node basin representation** for upstream-to-downstream hydro-risk analysis
- 🌦️ **Open-Meteo ingestion** for precipitation, temperature, evapotranspiration, soil moisture, and water balance
- 📊 **Spectral feature engineering** with NDVI, NDWI, NDSI, and exact-SVD PCA
- 🧠 **Directed spatiotemporal GRU** combining graph propagation and temporal sequence learning
- 🎲 **Uncertainty estimation** through 50 Monte Carlo dropout passes
- 📈 **Calibration evaluation** with Brier score, Expected Calibration Error, and ROC-AUC
- 🎛️ **Interactive scenarios** for rainfall and canal-irrigation sensitivity analysis
- 🧭 **One-click scenario presets** for monsoon surges, dry conditions, and canal releases
- ⚖️ **Observed-weather baseline comparison** with node-level percentage-point changes
- 📉 **Uncertainty-aware charts** with 95% intervals, ordered basin nodes, and concise risk KPIs
- ⬇️ **One-click exports** for scenario CSVs and model evaluation metrics
- 🧪 **Tabbed model-quality view** with calibration scores, proxy thresholds, and data coverage
- ⏱️ **Chronological evaluation** using the final 20% of the dataset as a temporal holdout
- 🔬 **Transparent proxy-target definitions** rather than unverifiable binary event claims

## 🧭 Architecture

```mermaid
flowchart LR
    A[Open-Meteo Archive API] --> B[Data Downloader]
    B --> C[Daily Node-Level Dataset]
    C --> D[Spectral Indices + SVD-PCA]
    C --> E[Directed Graph Convolution]
    D --> F[Spatiotemporal Feature Window]
    E --> G[Node-wise GRU]
    F --> G
    G --> H[MC Dropout<br/>50 Forward Passes]
    H --> I[Flood / Salinity Probability]
    H --> J[95% Uncertainty Intervals]
    I --> K[Calibration Metrics]
    J --> L[Streamlit Scenario Dashboard]
    K --> L
```

### Directed spatiotemporal model

For a directed graph, $A_{ij}$ represents an edge from node $j$ to node $i$. After adding self-loops and row normalization:

$$
H_t = \operatorname{ReLU}(\tilde A X_t W_g + b_g)
$$

The resulting node-wise sequences are encoded with a GRU. The final hidden state is passed through dropout and a linear output head with flood and salinity logits.

At inference, dropout remains active for stochastic sampling. With $M=50$ Monte Carlo passes:

$$
\bar y = \frac{1}{M}\sum_{m=1}^{M}\hat y^{(m)},
\qquad
s_y = \sqrt{\frac{1}{M}\sum_{m=1}^{M}(\hat y^{(m)}-\bar y)^2}
$$

## 📊 Evaluation

The project reports the following calibration and discrimination measures on chronological held-out proxy labels:

| Metric | Purpose |
|---|---|
| **Brier score** | Measures probabilistic accuracy and calibration |
| **ECE** | Compares predicted probabilities with observed bin frequencies |
| **ROC-AUC** | Measures binary ranking performance |
| **Reliability diagram** | Visualizes confidence-versus-frequency behavior |

> These metrics describe performance on proxy targets. They must not be presented as validated flood or salinity event performance.

## 🚀 Quick Start

### Requirements

- Python 3.10+
- `pip`
- Internet access for Open-Meteo data retrieval

### 1. Clone the repository

```bash
git clone https://github.com/usman-infinity/BayesHydro-Indus.git
cd BayesHydro-Indus
```

### 2. Create a virtual environment

<details>
<summary><b>Windows PowerShell</b></summary>

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

</details>

<details>
<summary><b>Linux / macOS</b></summary>

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

</details>

### 3. Download the hydro-meteorological dataset

```bash
python data/fetch_openmeteo.py
```

The downloader retrieves 2020-01-01 through 2025-12-31 data for the four configured nodes.

### 4. Train the model

```bash
python src/train.py
```

Training writes:

- `models/bayeshydro_stgcn.pt` — model checkpoint
- `models/metrics.json` — held-out proxy-target metrics and threshold definitions

### 5. Run the baseline comparison

```bash
python src/run_baselines.py
```

The script reuses the trainer's 14-day windows, proxy targets, and chronological
train/test split. It evaluates a constant training-rate forecast, per-node
monthly climatology, standardized shared logistic regression, a no-graph GRU,
and the existing Bayesian STGCN. Results are saved to `models/baselines.json`
and printed as a Markdown table. The GRU defaults to 20 epochs; use
`--epochs`, `--batch-size`, or `--seed` to control its training run.

### 6. Launch the interactive dashboard

```bash
streamlit run app.py
```

Open the local URL displayed by Streamlit. The dashboard offers quick scenario presets
and adjustable rainfall/irrigation controls. Enable baseline comparison to see the
selected scenario alongside the latest observed-weather input (with no added irrigation).
Risk tables and charts use the fixed upstream-to-downstream node order, and CSV/JSON
downloads are available from the dashboard.

## 🧪 Proxy-Target Definitions

### Flood / waterlogging proxy

A positive proxy label requires both:

- Future 7-day precipitation at or above the node's training-period 90th percentile
- Mean 0–7 cm soil moisture at or above the node's training-period 75th percentile

### Salinity proxy

A positive proxy label requires both:

- Future 7-day mean 7–28 cm soil moisture at or below the node's training-period 25th percentile
- Future 7-day mean reference evapotranspiration at or above the node's training-period 75th percentile

These definitions make the available data trainable. They are not a substitute for hydrologic observation records, validated inundation mapping, or salinity measurements.

## 📁 Repository Map

```text
BayesHydro-Indus/
├── app.py                         # Streamlit scenario dashboard
├── data/
│   ├── fetch_openmeteo.py         # Open-Meteo data downloader
│   └── indus_punjab_hydro_meteo.csv
├── models/
│   ├── bayeshydro_stgcn.pt        # Trained checkpoint, if generated
│   ├── baselines.json             # Held-out model and baseline comparison
│   └── metrics.json               # Held-out proxy metrics
├── notebooks/                     # Exploratory research notebooks
├── paper/                         # Manuscript or publication assets
├── src/
│   ├── train.py                   # Model training pipeline
│   ├── run_baselines.py           # Shared-split baseline evaluation
│   ├── evaluation/                # Brier, ECE, ROC-AUC, reliability tools
│   ├── features/                  # Spectral and PCA feature utilities
│   └── models/                    # Directed Graph-GRU implementation
├── requirements.txt
└── README.md
```

## 🔬 Research Scope

This project is intended for:

- Reproducible hydro-risk machine-learning research
- Probabilistic model and calibration experiments
- Graph-neural-network and GRU benchmarking
- Demonstrating uncertainty-aware scenario interfaces
- Developing a transparent scaffold for future observed-event modeling

It is **not** intended for emergency response, dam operation, irrigation dispatch, insurance decisions, or flood/salinity warnings until validated against independent observations.

## 🗺️ Roadmap

- [ ] Add verified flood and salinity event labels
- [ ] Introduce independent spatiotemporal validation
- [ ] Compare against persistence, Random Forest, and probabilistic baselines
- [ ] Extend to additional Indus Basin subregions
- [ ] Integrate uncertainty calibration methods
- [x] Add CSV scenario and JSON model-metrics downloads
- [ ] Add exportable research reports and reproducible experiments
- [ ] Publish a peer-reviewed methodology and results

## 🤝 Contributing

Contributions are welcome. Please use focused pull requests and include:

1. A clear description of the proposed change
2. Relevant tests or validation runs
3. Updated documentation when behavior changes
4. Research limitations or new assumptions

For scientific changes, reproducible experiments and clear proxy/observed-target distinctions are strongly preferred.

## 📚 Data Attribution

Data retrieval is implemented through the [Open-Meteo Archive API](https://open-meteo.com/en/docs/historical-weather-api). This repository includes the downloaded CSV; run the downloader to refresh it.

When redistributing data, please review and comply with [Open-Meteo terms and attribution requirements](https://open-meteo.com/en/terms).

## ⚖️ License

A license has not yet been declared in this repository. Until one is added, the code should be considered subject to the repository owner's copyright and not assumed to be openly licensed for reuse.

## 📬 Project

**Repository:** [usman-infinity/BayesHydro-Indus](https://github.com/usman-infinity/BayesHydro-Indus)

For research questions, model limitations, or collaboration opportunities, open a GitHub issue or discussion.

<div align="center">

**BayesHydro-Indus** — from hydro-meteorological signals to uncertainty-aware basin scenarios.

</div>
