# Detecting Shocks in Real Estate Markets with Autoencoders

Course project for MGSC 673 (Deep Learning), McGill University, Fall 2026.

An autoencoder learns what a *normal* trading day looks like across 13 US REITs in seven property types (office, retail, residential, industrial, data centres, healthcare, self-storage). Days it cannot reconstruct well get a high **shock score**. Unlike a rule that flags large daily drops, the score also reacts when property types stop moving together the way they usually do.

The notebook compares a dense autoencoder, an LSTM autoencoder, PCA and a large-drop rule, runs eight experiments (latent size, learning rate, dropout, window length, market removal, training period, model type, random seeds), and then uses the final model to study which property types were hit by events such as the 2008 crisis, COVID-19, the 2022 rate hikes, the 2023 bank failures and the 2025 tariffs.

![Shock score timeline](figures/shock_timeline.png)

## Main results

| Model | Co-movement break AUC (val) | Uniform drop AUC (val) | Event AUC 2020–2026 | Event AUC 2005–2009 |
|---|---|---|---|---|
| Dense autoencoder | 0.914 | 0.557 | 0.684 | 0.972 |
| LSTM autoencoder | 0.894 | 0.561 | 0.682 | 0.954 |
| PCA | 0.919 | 0.509 | 0.677 | 0.972 |
| Large-drop rule | 0.535 | 0.977 | 0.524 | 0.448 |

The reconstruction models catch broken co-movement that the drop rule cannot see, and they identify the 2008 crisis out of sample. On 2020–2026 events, the autoencoders and PCA perform almost the same. The notebook discusses every experiment, the limitations and how the model was used.

## Repository structure

```
reit-shock-detector/
├── notebooks/
│   └── REIT_Shock_Detector.ipynb   # full project: data, models, experiments, analysis
├── figures/                        # figures used in this README
├── requirements.txt
└── README.md
```

## How to run

1. Open `notebooks/REIT_Shock_Detector.ipynb` in Google Colab or Jupyter (Python 3.10+).
2. Run all cells. A GPU is not needed.
3. The first run downloads the price data and saves it as `reit_prices.csv` next to the notebook; later runs reuse that file. Trained weights and daily scores are written to `outputs/`.

To run locally: `pip install -r requirements.txt`, then start Jupyter.

## Data

Daily adjusted closing prices (January 2005 to October 2026) for BXP, VNO, SLG, SPG, O, ESS, MAA, PLD, EQIX, DLR, WELL, VTR, PSA, the S&P 500 (`^GSPC`) and VNQ, from Yahoo Finance via [`yfinance`](https://ranaroussi.github.io/yfinance). The data is **not included** in this repository: `yfinance` is intended for research and educational use, and Yahoo's terms limit redistribution. The notebook's download cell recreates the dataset. Yahoo occasionally revises adjusted prices, so a fresh download may give slightly different numbers.

## References

Event dates come from primary sources and news reports from the time (Federal Reserve, FDIC, UPI, MPR News, Kelley Drye); each link is listed in the notebook's event table.

