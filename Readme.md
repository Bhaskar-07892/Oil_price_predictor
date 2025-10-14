# ⛽ Oil Price Predictor (End-to-End ML Deployment)

## 📝 Project Description

This project is a **full-stack Machine Learning (ML) application** developed to predict crude oil prices. It demonstrates a complete MLOps workflow, moving from data acquisition and model training to deployment as a live, functional web service.

The application’s core function is to allow a user to select a date, retrieve the necessary historical features for that day from a persistent CSV file, and use a pre-trained ML model to generate a price forecast, all delivered via a high-performance API.

---

🔗 Live Application
You can view and interact with the deployed application at the following link:

**Live URL:** [Oil Price Predictor](https://oil-price-predictor-ew8t.onrender.com/)

---

## 🛠️ Key Tools and Technologies Used

The project utilizes a modern Python-based stack, emphasizing performance and reliability:

| Tool/Library | Category | Purpose |
| :--- | :--- | :--- |
| **FastAPI + Uvicorn** | Web API Server | Built the fast, asynchronous REST API to host the prediction logic. |
| **Pandas** | Data Processing | **Time-series data manipulation**, feature engineering (lag values), and critical data type conversions. |
| **YFinance** | Data Acquisition | Fetched live and historical financial data for model training and feature generation. |
| **Scikit-learn** | ML Modeling | The underlying Regression Model used for generating price forecasts. |
| **HTML/CSS/JS** | Frontend | User interface for input, dynamic API calls (**fetch**), and result display. |

---

## 🧠 What I Learned and Skills Mastered

This project was a significant learning experience, especially in resolving real-world data and deployment inconsistencies. Key skills demonstrated include:

### 1. Data Engineering and Time-Series Handling
* **Data Type Correction Mastery:** Successfully debugged the persistent **`Can only use .dt accessor with datetimelike values`** error by mastering the use of **`pd.to_datetime(errors='coerce')`** to force the correct `datetime64[ns]` data type on CSV columns.

### 2. API Development and Error Resolution
* **FastAPI Implementation:** Successfully created API endpoints (`/features` and `/predict`) to modularize the application, separating data retrieval from model inference.
* **Advanced Debugging:** Developed strong debugging practices by isolating the source of **Internal Server Error (500)** responses, leading to fixes in data types, column names, and missing data points.
* **Full-Stack Integration:** Utilized JavaScript's **`fetch API`** to dynamically connect the frontend form to the FastAPI backend.
