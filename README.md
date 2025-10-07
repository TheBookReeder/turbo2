# AML Alert Scoring System

## Overview

Production-ready machine learning inference pipeline for Anti-Money Laundering 
(AML) alert scoring. This system processes financial transaction alerts and uses 
XGBoost models to predict whether alerts are true or false positives.

## Features

- **Scalable Architecture**: Modular design with clear separation of concerns
- **Robust Error Handling**: Comprehensive exception handling and recovery mechanisms
- **Production Monitoring**: Prometheus metrics and health checks
- **Feature Engineering**: Advanced feature generation from multiple data sources
- **Model Explanations**: SHAP-based model interpretability
- **Data Validation**: Multi-stage data quality checks
- **Asynchronous Processing**: Efficient parallel processing where applicable

## Architecture

┌─────────────┐     ┌─────────────┐     ┌─────────────┐
│   Denodo    │────▶│   Feature   │────▶│   XGBoost   │
│  Database   │     │ Engineering │     │    Model    │
└─────────────┘     └─────────────┘     └─────────────┘
│                    │
▼                    ▼
┌─────────────┐     ┌─────────────┐
│     ADLS    │     │  SQL Server │
│   Storage   │     │   Database  │
└─────────────┘     └─────────────┘

## Installation

### Prerequisites

- Python 3.9+
- Docker and Docker Compose (optional)
- Access to Denodo database
- Azure Data Lake Storage account
- SQL Server database

### Local Setup

1. Clone the repository:
```bash
TDOD: Put the azure address in here




















## TODO: Update the old structure below



📂 AML/

|─ 📂 dumps/                # serialized objects and trained model artifacts                
│   ├── aml_queries.txt     # AML queries log                 
│   ├── columns_to_drop.pkl  # pickle file containing list of columns to drop             
│   ├── ohe_obj.p             # One-Hot Encoder object
│   ├── X_train_dropped.pkl    # reference trained dataset (columns in training data)       
│   ├── xgb_model.p             #trained XGBoost model 
│  
─ 📂 config/                  # configuration files
│   ├── connections/            
│       ├── denodo_connection.py #denodo connection
│   ├── config.yaml              #main configuration file         
│ 
|── 📂 driver/                    # stores the denodo driver
│   ├── denodo-vdp-jdbcdriver.jar
|
|── 📂 manifests/             # kubernetes deployment manifests               
│   ├── deployment.yaml       # deployment configuration         
│   ├── job.yaml              # job configuration
│   ├── namespace.yaml        # namespace definition     
│   ├── pv.yaml               # persistent volume spec
│   ├── pvc.yaml              # persistent volume claim spec
│   ├── service_account.yaml  # service account definition           
|
├── 📂 scripts/               # source code for modular processing           
│   ├── data_pull.py          # script for pulling raw data   
│   ├── clean.py              # data cleaning logic
│   ├── alerts_feat.py        # feature engineering for alerts      
│   ├── acc_party_feat.py      # feature engineering for accounts/parties       
│   ├── loan_feat.py           # feature engineering for loans
│   ├── risk_feat.py           # feature engineering for risk scoring
|   ├── preprocessing.py       # general preprocessing utilities
|   ├── data_writer.py         # Writes processed data to storage (sql and adls)
|
│── utils/                  # utility functions
│   │── config_loader.py    # loads configurations
│   │── directory.py        # directory utilities 
|   ├── CONFIG.py
|   ├── model_train.py       # Model training pipeline
│
├── 📂 training files or notebooks/   # training experiments & archived notebooks             
│   ├── preprocessing.py                    
│   ├── CONFIG.py/    
│   ├── Training.ipynb               # main training Jupyter notebook
│
│── app.py # ADLS write deployment  
│── Dockerfile              # Container setup
├── main.py                 # main entry point for orchestrated runs
├── requirements.txt        # python dependencies

