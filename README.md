# IDS-Project-F9: Tyre degradation and pit strategy in Formula 1

## Authors
- Rickie Magnus Jojo Roberts
- Hendrik Treufeldt
- Adele Tasa

## Motivation and goal

Tyre degradation and pit stop timing are important factors in Formula 1 race strategy. Different tyre compounds offer different levels of performance and durability, making it important to understand how lap times change as tyres get older.

The goal of our project is to estimate tyre degradation for different compounds, predict lap times and explore how these results could be used to compare pit stop strategies.

## Data

We use Formula 1 race data from the 2023–2025 seasons collected through the OpenF1 API. We removed laps affected by pit stops, safety cars, red flags and wet-weather tyre compounds to focus on normal dry-weather racing conditions.

The 2023–2024 data is used for training and the 2025 data for testing.

## Method and results

We use multiple linear regression with interaction features between tyre age and compound. This allows us to estimate different degradation rates for soft, medium and hard tyres.

Our model achieved an MAE of 1.61 seconds and an RMSE of 2.12 seconds, outperforming the mean lap time baseline. The model estimates that soft tyres degrade faster than medium and hard tyres.

## Repository structure

- `data/laps_2023_2025.parquet` – original lap data.
- `data/race_control_2023_2025.parquet` – race control messages.
- `data/laps_clean.parquet` – cleaned dataset used for modelling.
- `data/cleaning_log.csv` – summary of the data cleaning process.
- `src/build_dataset.py` – collects and combines data from the OpenF1 API.
- `src/prepare_data.py` – cleans the data and creates training and test sets.
- `notebooks/IDS2026_HW07.ipynb` – project setup and initial data exploration.
- `notebooks/IDS2026_HW10.ipynb` – data preparation, modelling, evaluation and visualisations.
- `cache/` – cached API responses.

## How to reproduce the analysis

1. Clone or download this repository.
2. Install the required Python libraries: pandas, numpy, requests, pyarrow, scikit-learn, matplotlib and jupyter.
3. Open `notebooks/IDS2026_HW10.ipynb` in Jupyter Notebook.
4. Run all cells in order to reproduce the analysis, model results and graphs.
