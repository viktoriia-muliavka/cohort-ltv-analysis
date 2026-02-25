# Cohort Retention, ARPU & LTV Analysis

End-to-end cohort analysis pipeline for subscription-style transactional data, implemented in Python.

This project demonstrates how to compute core subscription metrics — including retention, ARPU, and lifetime value (LTV) — from raw transaction-level data.

---

## Overview

The analysis computes:

- **Trial → Paid Conversion Rate**
- **Cohort Retention Matrix**
- **Active User ARPU (Average Revenue Per User)**
- **Monthly LTV Component (Retention × ARPU)**
- **Cumulative LTV by Cohort**
- **Retention Forecast Extension (Multiplicative Decay Model)**

The logic is implemented as a reusable Python module (`src/ltv_analysis.py`) and demonstrated in a Jupyter notebook.

---

## Methodology

1. Filter to settled transactions within the analysis window  
2. Define **cohort** as the user’s first payment month  
3. Compute per-cohort and per-month:
   - Retention rate  
   - Active user ARPU  
4. Calculate: Monthly LTV = Retention Rate × ARPU
5. Compute cumulative LTV across months  
6. Extend missing retention values using a simple multiplicative decay forecast  

---

## Installation

Create a virtual environment (recommended), then install dependencies:

```bash
pip install -r requirements.txt
python -c "from src.ltv_analysis import run_pipeline; print(run_pipeline('data/sample.csv')['conversion_rate'])"