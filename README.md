# Bayesian Hydro-Risk Modeling for the Indus Basin

Research scaffold for exploring hydro-meteorological drivers of flood and
salinity risk across four Punjab basin nodes. It includes a reproducible
Open-Meteo data downloader, spectral feature engineering, a directed
spatiotemporal neural-network baseline, calibration utilities, and a Streamlit
scenario interface.

> **Scope and evidence note.** The downloaded weather and soil-moisture data do
> not include observed flood or salinity event labels. Training therefore uses
> explicitly defined meteorological/soil-moisture proxy targets, and reported
> metrics evaluate those proxies rather than independently verified events.
> Before training, the app uses illustrative prior draws. Neither output is an
> operational forecast; observed labels and independent validation are needed
> for decision-grade use.

## Architecture

```text
Open-Meteo Archive API
        │
        ▼
data/fetch_openmeteo.py ──► daily node-level CSV
                                  │
              ┌───────────────────┴────────────────────┐
              ▼                                        ▼
 spectral indices + exact-SVD PCA       directed graph convolution
                                                │
                                                ▼
                                         per-node GRU
                                                │
                                     MC dropout (50 passes)
                                                │
                        calibration metrics / scenario dashboard
```

`src/train.py` fits the GRU/graph model to 14-day histories and proxy outcomes
for the following 7-day interval. The temporal split holds out the final 20%
of the record. It writes the model to `models/bayeshydro_stgcn.pt` and
held-out metrics and proxy threshold definitions to `models/metrics.json`.
The app loads these files when present and otherwise displays the documented
illustrative-prior fallback. Its scenario controls modify the latest input
window using explicit rainfall/irrigation assumptions.

### Spectral features and PCA

For red ($R$), near-infrared ($NIR$), green ($G$), and short-wave infrared
($SWIR$) reflectance, the element-wise indices are

$$
\mathrm{NDVI} = \frac{NIR-R}{NIR+R},\qquad
\mathrm{NDWI} = \frac{G-NIR}{G+NIR},\qquad
\mathrm{NDSI} = \frac{G-SWIR}{G+SWIR}.
$$

Undefined zero-denominator values are returned as `NaN`. For a centered
feature matrix $X_c$, exact singular value decomposition is

$$
X_c = U\Sigma V^\top,\qquad
\rho_k = \frac{\sigma_k^2}{\sum_j \sigma_j^2}.
$$

`SpectralFeatureExtractor` retains the smallest leading component count $K$
whose cumulative explained variance $\sum_{k=1}^{K}\rho_k$ is at least 0.95
(configurable).

### Directed spatiotemporal model

The graph convention is $A_{ij}$ for a directed edge $j\to i$. With added
self-loops and row normalization $\tilde A$, each time-step graph layer is

$$
H_t = \operatorname{ReLU}(\tilde A X_t W_g + b_g).
$$

The node-wise sequence $H_{1:T}$ is encoded by a GRU; the final hidden state
is passed through dropout and a linear output head. At inference, dropout stays
active for stochastic forward passes. Given outputs $\hat y^{(m)}$ from $M=50$
passes, the posterior approximation is

$$
\bar y = \frac{1}{M}\sum_{m=1}^{M}\hat y^{(m)},\qquad
s_y = \sqrt{\frac{1}{M}\sum_{m=1}^{M}
  \left(\hat y^{(m)}-\bar y\right)^2}.
$$

The model returns logits and their mean/standard deviation; the training and
app code apply a sigmoid for binary proxy risks. The uncertainty interval is
the sigmoid of the mean logit plus/minus 1.96 standard deviations.

### Training targets and evaluation caveats

Flood/waterlogging proxy positives require both future 7-day precipitation at
or above the node's training-period 90th percentile and mean 0–7 cm soil
moisture at or above its 75th percentile. Salinity proxy positives require
future 7-day mean 7–28 cm soil moisture at or below its 25th percentile and
mean ET0 at or above its 75th percentile. These operational definitions make
the pipeline trainable on the available CSV; they do **not** establish that a
flood or salinity event occurred. Brier score, ECE, and ROC-AUC are calculated
on the chronological held-out proxy labels and should not be interpreted as
real-world event performance.

## Data

`data/fetch_openmeteo.py` queries the Open-Meteo Archive API for
2020-01-01 through 2025-12-31 in `Asia/Karachi` for:

| Node | Latitude | Longitude |
|---|---:|---:|
| Okara_Upstream | 30.8081 | 73.4458 |
| Sahiwal_Central | 30.6682 | 73.1114 |
| Pakpattan_Sutlej | 30.3410 | 73.3866 |
| Vehari_Downstream | 30.0452 | 72.3489 |

It saves daily precipitation, FAO reference ET0, mean 2 m temperature, daily
means of hourly 0–7 cm and 7–28 cm soil moisture, and
$\mathrm{water\_balance}=\mathrm{precipitation\_sum}-
\mathrm{et0\_fao\_evapotranspiration}$ to
`data/indus_punjab_hydro_meteo.csv`.

The CSV is fetched on demand and is not required to be committed. API
availability and historical reanalysis coverage may affect returned values.
The included CSV was retrieved from the Open-Meteo Archive API. Please
attribute Open-Meteo when redistributing the data; see the
[Open-Meteo Terms](https://open-meteo.com/en/terms) for the applicable
attribution and license terms.

## Setup

Use Python 3.10+ and install the dependencies:

```powershell
python -m pip install -r requirements.txt
```

Download the dataset:

```powershell
python data\fetch_openmeteo.py
```

Train the model and write its checkpoint and metrics:

```powershell
python src\train.py
```

Launch the simulator (trained checkpoint is used when available):

```powershell
streamlit run app.py
```

## Evaluation helpers

`src/evaluation/calibration.py` provides binary Brier score, equal-width-bin
Expected Calibration Error (ECE), ROC-AUC, and a reliability diagram. These
metrics require held-out labeled observations; the simulator does not fabricate
evaluation labels.
