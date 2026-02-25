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

- Cohort assignment based on each user’s first transaction month  
- Retention matrix computed by cohort and months-since-acquisition  
- ARPU calculation using active-user revenue normalization  
- Monthly and cumulative LTV curves for cohort comparison  
- Retention forecast extension using multiplicative decay modeling  

---

## Example Outputs
![Cohort LTV](assets/ltv_plot.png)

---

## Installation

Create a virtual environment (recommended), then install dependencies:

```bash
pip install -r requirements.txt
python -c "from src.ltv_analysis import run_pipeline; print(run_pipeline('data/sample.csv')['conversion_rate'])"