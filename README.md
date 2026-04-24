# MavenRail-Refund-Analysis
Machine learning project using logistic regression
# MavenRail Ticket Refund Prediction Analysis


[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

This repository contains a professional machine learning pipeline for predicting customer refund requests in the rail industry. The project focuses on statistical model selection, feature engineering, and hypothesis testing.

##  Project Overview
The objective is to understand the drivers behind refund requests. By analyzing journey data (delays, pricing, and ticket types), we built a predictive model to help operators anticipate and manage refund claims.

##  Repository Structure
- `Machine-Learn-Python/`:
  - `maven_rail_analysis.py`: The core Python script containing the full ML pipeline.
- `README.md`: Project documentation.
- `LICENSE`: MIT License file.

##  Methodology
We implemented an iterative modeling approach to find the most efficient predictor:
1. **Model A (Baseline)**: Status-based prediction.
2. **Model B (Full)**: Comprehensive features including pricing and class.
3. **Model C (Optimized)**: A reduced model selected via **AIC** (Akaike Information Criterion) and **Likelihood Ratio Tests (LRT)** to ensure parsimony.

##  Data Privacy & Notice
**Original datasets (`.csv` files) are NOT included in this repository** to comply with university data privacy policies and intellectual property rights.

### Expected Input Schema
To run the analysis script, the following CSV files are required in the root directory:
- `MavenRail_cleaned2.csv`: Training data.
- `ToPredict_with_refund.csv`: Unseen test data for prediction task.

##  Installation & Usage
1. Clone the repository.
2. Install the required libraries:
   ```bash
   pip install pandas numpy statsmodels matplotlib seaborn scipy scikit-learn
   