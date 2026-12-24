# European Power Fair Value Forecasting Prototype


## Overview

This project builds a simple pipeline to forecast day-ahead electricity prices for the German power market (DE-LU) and translate those forecasts into a basic trading signal.

The goal was not just to build a model, but to connect price forecasting with how it might be used in a real energy trading or analytics workflow.

## What the pipeline does

- loads and cleans power market data
- performs basic data quality checks
- creates features (lagged prices, net load, time features)
- trains an XGBoost model for forecasting
- compares forecast with market price to estimate fair value
- generates a simple LONG / SHORT signal
- produces a short AI-based explanation of the results

## Model Performance

MAE: ~2.27 €/MWh

The model improves over a simple persistence baseline and captures short-term price behavior reasonably well.

## Website

A one-page site in `docs/` presents the project: the forecast against the market price for every test hour, the signal for any hour, the data, and the logged AI output.

https://chinmayy13.github.io/european-power-price-forecasting/

To view it locally:

`python -m http.server --directory docs`

then open http://localhost:8000/. Opened straight from disk, the page shows a note in place of the charts, because browsers do not load its script or its data file that way.

The page reads `docs/assets/data.json`. To rebuild that file after a new run:

`python scripts/build_site_data.py`

The charts, the key figures, the QA table and the AI log follow that file. A few things in `docs/index.html` are written by hand and need a look if a new run changes the results: the two descriptions in the head, the dates of the data and the test period, the lowest and highest price named in the description of the history chart, the note, the sentence in section 04 and the button that refer to the report's example, the number of days on the "All 145 days" button, the sentences on feature importance and on the AI log, and the preview image `docs/assets/og.png`. The numbers typed into `docs/index.html` (the ticket at the top, the key figures, the QA table, the importance bars, the first log entry, the largest miss) are those of the committed run. The page shows them without JavaScript or when the data file does not load, so they need the same update by hand.

## Setup & Run

Install dependencies:

`pip install -r requirements.txt`

(Optional) To enable the AI explanation module, set your OpenAI API key:

`export OPENAI_API_KEY="your_api_key_here"`

Run the pipeline:

`python main.py`

## Outputs

Running the pipeline generates:

- `submission.csv` (forecast output)
- plots in the `figures/` folder
- QA report in `qa_output/data_quality_report.txt`
- AI logs in `qa_output/llm_log.txt`

## Notes

- Raw dataset is not included due to size; data can be downloaded from Open Power System Data
- `rolling_mean_24` is the mean price of the 24 hours before the hour being forecast
- `case_study_report.pdf` was written from an earlier run: it gives 33.97 €/MWh for the example hour, the current outputs give 33.96
- This is a prototype and not a production trading model
- The model relies heavily on lagged prices and uses actual generation instead of forecasted fundamentals
