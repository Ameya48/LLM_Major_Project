# RetailVision – Short Presentation Script (60 Seconds)

> **"Good morning/afternoon, everyone. I am presenting Case Study No. 135: RetailVision – AI-Based Customer Purchase Forecasting.**
>
> **Problem:** RetailVision wants to forecast weekly product demand to avoid **overstocking** (wasted holding costs) and **understocking** (lost sales and unhappy customers). Since we are predicting a continuous number—weekly units sold—this is a **regression** problem.
>
> **Implementation:** Using the real-world **M5 Forecasting** dataset (`3,049` products, `10` stores, `1,941` days), we aggregated daily sales into `6.7M` weekly records and engineered **14 leakage-free features** covering prices, price drops, holidays, and past sales lags.
>
> **Results:** We trained **Linear Regression**, **Random Forest**, and **Gradient Boosting** chronologically. **Random Forest** performed best on unseen test data with a **Test MAE of 3.4603** and **Test RMSE of 8.2055**.
>
> **Application:** We deployed the system as a **6-page Streamlit dashboard** where users can explore sales analytics, generate multi-week forecasts, compare models, and simulate inventory replenishment and cost savings. Thank you!"
