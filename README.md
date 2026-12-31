# Machine Learning for Risk Prediction in Multiple Myeloma

This repository contains the Python code accompanying the manuscript:

**Machine learning for sequential risk assessment and selection between IRd and KRd in multiple myeloma**

## Overview

Regimen-specific machine learning models were developed to predict disease progression or death within 24 months of treatment initiation in patients receiving ixazomib, lenalidomide, and dexamethasone (IRd) or carfilzomib, lenalidomide, and dexamethasone (KRd).

The code includes data preprocessing, model fitting, cross-validation, risk threshold determination, and temporal evaluation using known binary outcomes.

## Files

- `model_development.py` — Model development and evaluation
- `settings.example.json` — Example configuration
- `requirements.txt` — Python package dependencies

## Installation

```bash
pip install -r requirements.txt
```

## Usage

Copy `settings.example.json` to `settings.json` and specify the input data path, column names, and predictor variables.

```bash
python model_development.py --config settings.json
```

## Data availability

Patient-level data are not publicly available due to privacy and institutional restrictions. Access to the original study data is required to reproduce the reported results.

## Contact

Eun Kyoung Chung, PharmD, PhD<br>
Professor of Clinical Pharmacy<br>
College of Pharmacy, Kyung Hee University<br>
cekchung@khu.ac.kr

For questions regarding the code, please contact:

Taemin Park<br>
College of Pharmacy, Kyung Hee University<br>
ptyoon1@gmail.com
