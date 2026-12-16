# RetailVision – AI-Based Customer Purchase Forecasting

End-to-end machine learning system for weekly retail demand forecasting, built for **ITM Skills University Case Study No. 135** using the local **M5 Forecasting – Accuracy** dataset.

## Project Structure
- `m5-forecasting-accuracy/`: Local M5 raw dataset (untouched)
- `data/processed/`: Weekly aggregated & featured parquet datasets
- `src/`: Modular pipeline (`data_loader.py`, `eda.py`, `preprocessing.py`, `feature_engineering.py`, `model_training.py`, `model_evaluation.py`, `forecasting.py`, `business_analysis.py`)
- `models/`: Saved `.pkl` pipelines (`linear_regression.pkl`, `random_forest.pkl`, `gradient_boosting.pkl`, `best_model.pkl`)
- `artifacts/`: EDA plots, evaluation plots, `eda_summary.json`, `model_metrics.json`
- `reports/`: Academic deliverables (`dataset_analysis.md`, `feature_engineering.md`, `model_comparison.md`, `business_proposal.md`)
- `app/dashboard.py`: 6-page interactive Streamlit application
- `tests/test_retailvision.py`: Automated unit & integration tests

## Installation & Execution (macOS)
```bash
pip3 install -r requirements.txt

# 1. Run EDA
python3 -m src.eda

# 2. Run Preprocessing & Feature Engineering
python3 -m src.preprocessing
python3 -m src.feature_engineering

# 3. Train & Evaluate Models
python3 -m src.model_training
python3 -m src.model_evaluation

# 4. Run Automated Tests
python3 -m unittest discover -s tests -v

# 5. Launch Streamlit Dashboard
streamlit run app/dashboard.py
```
