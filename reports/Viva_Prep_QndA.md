# RetailVision – Viva & Panelist Q&A Guide

This document answers all key conceptual and project-specific questions for your **RetailVision – AI-Based Customer Purchase Forecasting** presentation, with exact code locations.

---

## 1. What is an LLM (Large Language Model)?
An **LLM** is an AI model trained on massive amounts of text to understand, generate, and reason with human language (for example, GPT, Gemini, or Claude).
- **Relation to your project:** Your course is *LLMs, RAG & Agentic AI*, and you used an AI coding assistant powered by an LLM to architect and build RetailVision. However, **RetailVision's forecasting models themselves are tabular regression models** (`LinearRegression`, `RandomForestRegressor`, `GradientBoostingRegressor` in `src/model_training.py`), because tabular sales forecasting is best solved with regression algorithms rather than text-based LLMs.

---

## 2. What is RAG (Retrieval-Augmented Generation)?
**RAG** is a technique where an LLM **retrieves** relevant facts from an external knowledge base (like PDFs, databases, or documents) *before* generating an answer, instead of relying only on its training memory. This reduces hallucinations and keeps answers grounded in real data.
- **Relation to your project:** RetailVision does not use a text RAG pipeline because it predicts numerical sales from structured CSV/Parquet tables (`m5-forecasting-accuracy/` and `data/processed/weekly_features.parquet`), not unstructured text documents.

---

## 3. What is MCP (Model Context Protocol), Why Is It Used, and Examples?
**MCP (Model Context Protocol)** is an open standard (originally introduced by Anthropic) that acts like a **universal USB-C port for AI models**. It lets AI assistants/agents connect to external tools, databases, filesystems, and APIs in a standardized way.
- **Why it is used:** Without MCP, every AI app needs custom glue code for every tool. With MCP, any MCP-compatible client can talk to any MCP server using one standard protocol.
- **Examples:**
  - **Filesystem MCP:** Lets an AI agent safely read/write project files.
  - **Database / Postgres MCP:** Lets an AI query live SQL tables.
  - **GitHub / Slack / Google Drive MCP:** Lets an AI read issues, send messages, or fetch docs.

---

## 4. What are Precision, Recall, and F1 Score?
These are **classification** metrics (used when predicting categories like *Spam vs. Not Spam* or *Fraud vs. Normal*):
- **Precision:** Out of all items the model predicted as Positive, how many were actually Positive?  
  `Precision = TP / (TP + FP)`
- **Recall:** Out of all actual Positive items, how many did the model correctly catch?  
  `Recall = TP / (TP + FN)`
- **F1 Score:** The harmonic mean of Precision and Recall (balances both into one score).  
  `F1 = 2 × (Precision × Recall) / (Precision + Recall)`

> **Important for Panelists:** RetailVision is a **regression** problem (predicting a continuous number: weekly units sold), **not** a classification problem. Therefore, we do **not** use Precision, Recall, or F1 Score—instead, we use **MAE** and **RMSE** in `src/model_training.py`.

---

## 5. Dataset & Its 14 Features in Detail

### Dataset: M5 Forecasting – Accuracy (`m5-forecasting-accuracy/`)
Loaded by `src/data_loader.py` (`load_all_raw()`):
1. `sales_train_evaluation.csv`: Daily unit sales for **3,049 products** across **10 stores** (`30,490` product-store series) over **1,941 days** (`d_1` to `d_1941`).
2. `calendar.csv`: Dates, week IDs (`wm_yr_wk`), months, years, and special events (`event_name_1`, `event_type_1`).
3. `sell_prices.csv`: Weekly selling prices (`sell_price`) per `store_id`, `item_id`, and `wm_yr_wk`.

### The 14 Engineered Features (`src/feature_engineering.py` → `create_features()`)
1. `Product_ID` (`item_id`): Identifies the specific product.
2. `Store_ID` (`store_id`): Identifies the store (`CA_1`..`WI_3`).
3. `Product_Category` (`cat_id`): Product category (`FOODS`, `HOBBIES`, `HOUSEHOLD`).
4. `Selling_Price` (`sell_price`): Weekly price of the item.
5. `Price_Change_Percentage`: Week-over-week % change in price.
6. `Week_Number`: ISO week of the year (`1–52`) for seasonality.
7. `Month`: Calendar month (`1–12`).
8. `Festival_Flag`: `1` if a holiday/event occurred that week, else `0`.
9. `Festival_Type`: Type of event (`Cultural`, `National`, `Religious`, `Sporting`, or `None`).
10. `Price_Drop_Indicator`: `1` if `Price_Change_Percentage < -0.02` (>2% price drop), else `0` (transparent proxy for `Promotion_Flag`).
11. `Previous_Week_Sales`: Sales 1 week ago (`shift(1)`).
12. `Previous_2_Week_Sales`: Sales 2 weeks ago (`shift(2)`).
13. `Previous_4_Week_Average`: Rolling 4-week average of past sales (`shift(1).rolling(4).mean()`).
14. `Previous_Year_Sales`: Sales 52 weeks ago (`shift(52)`).

---

## 6. What Are Protocols and Why Are They Used?
A **protocol** is a set of agreed-upon rules that two systems follow so they can communicate reliably (just like traffic rules on a road).
- **Why used:** They ensure different software systems, servers, and clients understand each other without confusion.
- **Examples in your project & web:**
  - **HTTP/HTTPS:** Used by your browser to load the Streamlit dashboard at `http://localhost:8501`.
  - **MCP (Model Context Protocol):** Used by AI agents to communicate with external tools.

---

## 7. What Is Chunking, and Why Am I Implementing It?
- **In RAG / LLMs:** Chunking means splitting large text documents (like a 100-page PDF) into smaller pieces (e.g., 500-token chunks) so they fit into an LLM's context window and can be searched accurately.
- **In RetailVision (Tabular Data):** We do **not** use text chunking. Instead, to handle **59+ million daily records** without running out of RAM:
  - `src/preprocessing.py` (`aggregate_daily_to_weekly()`) groups daily columns by week (`wm_yr_wk`) using fast NumPy matrix summation, reducing 59M daily rows to `6,719,161` weekly rows.
  - `src/model_training.py` (`train_all_models()`) uses a deterministic `200,000`-row sample (`MAX_TREE_TRAIN_ROWS = 200_000`) for training Random Forest and Gradient Boosting efficiently on CPU.

---

## 8. Where Are Outputs Stored, and Where Can I Show Them to Panelists?
Every output is saved on disk so you can show it directly to panelists:

1. **Interactive Live Dashboard (Best for Demo):**  
   Run `python3 -m streamlit run app/dashboard.py` and open `http://localhost:8501` (`app/dashboard.py`).
2. **Processed Datasets (`data/processed/`):**  
   - `weekly_sales_processed.parquet` (6.71M weekly rows)  
   - `weekly_features.parquet` (5.13M rows with 14 features)
3. **Trained ML Models (`models/`):**  
   - `linear_regression.pkl`, `random_forest.pkl`, `gradient_boosting.pkl`, `best_model.pkl`
4. **Charts & Metrics (`artifacts/`):**  
   - 8 EDA plots (`eda_*.png`), 5 evaluation plots (`eval_*.png`), `eda_summary.json`, `model_metrics.json`
5. **Academic Reports (`reports/`):**  
   - `dataset_analysis.md`, `feature_engineering.md`, `model_comparison.md`, `business_proposal.md`, `academic_project_report.md`, `PS_QndA.md`, `Viva_Prep_QndA.md`

---

## 9. What Is the Final Output of the Project?
1. **Accurate Weekly Demand Forecasts:** Predicting future weekly unit sales for any product-store pair (`src/forecasting.py`).
2. **Model Benchmark Results:** Proving **Random Forest** achieved the best Test MAE (**3.4603**) and Test RMSE (**8.2055**) on unseen M5 test data (`src/model_training.py`).
3. **Inventory Replenishment Plan & Cost Simulation:** Calculating target stock, expected shortages, and cost savings vs. no-forecasting (`src/business_analysis.py`).
4. **6-Page Interactive Web Application:** Ready-to-use Streamlit dashboard (`app/dashboard.py`).

---

## 10. What Are MAE and RMSE?
Both are **regression evaluation metrics** that measure how far off our predictions are from actual sales (lower is better):
- **MAE (Mean Absolute Error):**  
  `MAE = (1 / n) × Σ |Actual - Predicted|`  
  Average of all absolute errors. Every mistake is weighted equally.
- **RMSE (Root Mean Squared Error):**  
  `RMSE = √[(1 / n) × Σ (Actual - Predicted)²]`  
  Squares each error before averaging, so **large mistakes (outliers)** are penalized much more heavily than small ones.
- **Where implemented in code:**  
  - Calculated in `train_all_models()` inside `src/model_training.py` (Random Forest achieved Test MAE `3.4603`, Test RMSE `8.2055`).  
  - Plotted in `generate_evaluation_plots()` inside `src/model_evaluation.py`.

---

## 11. What Is Tokenization?
**Tokenization** is the process of splitting raw text into smaller units called **tokens** (words, sub-words, or characters) and converting them into numbers so an LLM can process them.  
*Example:* `"RetailVision forecasting"` → `["Retail", "Vision", " forecast", "ing"]` → `[1423, 9812, 11045, 278]`.
- **Relation to your project:** Since RetailVision works on structured tabular numbers (`weekly_sales`, `sell_price`) rather than text, we use **`OrdinalEncoder`** (for `Product_ID`, `Store_ID`, `Product_Category`, `Festival_Type`) and **`StandardScaler`** in `build_preprocessor()` inside `src/model_training.py` instead of text tokenization.

---

## 12. What Is an Embedding?
An **embedding** is a dense list of numbers (a vector, e.g. `[0.12, -0.45, 0.88, ...]`) that represents the **meaning** of text, images, or categories in a way that similar items sit close together in vector space.
- **Relation to your project:** Text embeddings are used in RAG/semantic search. In RetailVision's tabular pipeline (`src/model_training.py`), categorical IDs are encoded numerically via `OrdinalEncoder` inside `build_preprocessor()`.

---

## 13. What Is LangChain?
**LangChain** is a popular open-source Python/JS framework for building **LLM-powered applications**. It provides ready-made building blocks to connect LLMs with prompts, memory, document loaders, vector databases (for RAG), and external tools/agents.
- **Relation to your project:** RetailVision is built with **Scikit-learn, Pandas, NumPy, and Streamlit** (`requirements.txt`) because it is a tabular time-series regression & analytics system, so LangChain is not required in the forecasting pipeline.
