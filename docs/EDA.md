# Exploratory data analysis

Source: [`notebooks/01_eda.ipynb`](../notebooks/01_eda.ipynb). It reads the DuckDB warehouse read-only; every chart is real
public data (IMD rainfall, DES crop statistics, MoSPI CPI). Re-run it with `make eda`. Charts are written to
`docs/figures/`.

## Key findings

| # | Finding | Consequence for modelling |
|---|---|---|
| 1 | Monsoon 1901–2017: 11 subdivisions show a significant decline (Gangetic plain, central India, north-east, Kerala) and 6 a rise (west, peninsula). | Rainfall "normal" is not stationary everywhere; departures are always measured against one fixed 1961–2010 baseline. |
| 2 | Detrended kharif yield vs monsoon departure is positive for all 8 crops but modest (Spearman ρ 0.09–0.34). | Rainfall alone will not explain most yield variation; a strong yield-history baseline is essential. |
| 3 | Deficient monsoons cut cotton and groundnut yields by about 13–15 % against trend. | Rainfed crops are where a drought-risk signal is useful. |
| 4 | Sensitivity is strongest in rainfed western and peninsular states and weak in irrigated Punjab/Haryana and high-rainfall eastern states. | Effects differ by state, which motivates state-crop features and the state clustering. |
| 5 | No detectable link between monsoon departure and rural (headline) CPI inflation. | CPI is reported, not used as a yield feature. |
| 6 | 11 state-crop-years have unit slips (production or area 10 to 1,000 times off neighbouring years). | Flagged `unit_suspect` and excluded from modelling; real extremes such as droughts are kept. |

The notebook's trend lines are fitted on all years, which is fine for description but would leak the future into a
forecast. The models re-fit every trend on training years only (see [MODELING.md](MODELING.md)).

## Charts

| Chart | What it shows |
|---|---|
| ![Departure heatmap](figures/subdivision_departure_heatmap.png) | Monsoon departure from normal for every IMD subdivision and year. |
| ![Subdivision trends](figures/subdivision_trends.png) | Long-term monsoon trend per subdivision, 1901–2017 (% of mean per decade); coloured bars are significant at p < 0.05. |
| ![National monsoon](figures/national_monsoon.png) | National monsoon 1997–2023, weighted by kharif crop area (rain where crops grow). |
| ![Yield trends](figures/yield_trends.png) | National kharif yield index by crop (1997–99 = 100); bajra +114 %, cotton +85 %, soyabean −5 %. |
| ![Yield vs rain](figures/yield_vs_rain_by_crop.png) | Detrended yield anomaly vs monsoon departure, one panel per crop, with Spearman ρ. |
| ![Yield response](figures/yield_response_bins.png) | Median detrended yield by departure bin: monotonic and steepest in deficits (−9.4 % below −40 %), no visible penalty for excess rain. |
| ![Sensitivity](figures/state_crop_sensitivity.png) | Rain–yield rank correlation for each state-crop series. |
| ![CPI](figures/cpi_rural_urban.png) | Rural vs urban CPI inflation (base 2012). |
| ![CPI gap](figures/cpi_gap_by_state.png) | Average rural-minus-urban inflation gap by state. |
| ![Unit slips](figures/unit_slip_examples.png) | Examples of unit slips detected in the crop statistics (cotton production). |

## What this data cannot tell us

- **Correlation is not causation.** A wet year can coincide with good prices, low pest pressure or a policy push.
- **Irrigation is the main missing confounder.** Punjab's weak rain–yield link almost certainly reflects canals and
  tubewells, but the dataset has no irrigation variable.
- **Reporting bias.** Crop statistics are reported estimates. Zero-production rows are excluded because crop failure
  cannot be told apart from non-reporting, which may understate the worst droughts.
- **Rainfall after 2017 is a calibrated proxy**, 12 states are low-confidence, and 2020 is missing in the source
  (see [DATA_SOURCES.md](DATA_SOURCES.md)).
