""""model_train.py: this model_train contains a class that will help
train various machine learning models."""
__author__ = "Mbongeni Mlotha and Mtho Nsango"
import pandas as pd
import numpy as np
from src import CONFIG as FIG
from xgboost import XGBClassifier
from sklearn.metrics import f1_score, confusion_matrix, accuracy_score, classification_report, precision_score, recall_score, f1_score, roc_curve, auc, matthews_corrcoef
from xgboost import XGBClassifier
import os
from collections import defaultdict
import logging

# Configure logger
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class ModelTrainer:
    def __init__(self, models):
        """
        Initialize the ModelTrainer class.
        """
        self.models = FIG.models
        self.mean_tpr = {}  # Dictionary to store the mean true positive rate for each model
        self.mean_fpr = {}  # Dictionary to store the mean false positive rate for each model
        self.logger = logger
        self.logger.info("Initialized ModelTrainer with configured models.")

    def train_models(self, X_train, X_test, y_train, y_test):
        """
        Train models, compute evaluation metrics, and store ROC curve information.
        """
        class_results_dict = defaultdict(list)  # Dictionary to store evaluation metrics for each model
        for name, model_info in self.models.items():
            try:
                model = model_info['model']  # Get the model object
                model_type = model_info['model_type']  # Get the model type
                self.logger.info(f"Training model: {name}")
                # Fit the model 
                model.fit(X_train, y_train)
                # Make predictions on unseen test dataset
                y_pred = model.predict(X_test)
                # Compute evaluation metrics for the current fold
                accuracy = accuracy_score(y_test, y_pred)
                precision = precision_score(y_test, y_pred)
                recall = recall_score(y_test, y_pred)
                f1 = f1_score(y_test, y_pred)
                mcc = matthews_corrcoef(y_test, y_pred)
                
                # Append evaluation metrics to the results dictionary
                class_results_dict['Model Name'].append(name)
                class_results_dict['Model Type'].append(model_type)
                class_results_dict['ML Model'].append(model)
                class_results_dict['Accuracy'].append(accuracy)
                class_results_dict['Precision'].append(precision)
                class_results_dict['Recall'].append(recall)
                class_results_dict['F1-score'].append(f1)
                class_results_dict['MCC'].append(mcc)
                self.logger.info(f"Finished training {name} with Accuracy: {accuracy:.4f}, F1: {f1:.4f}")

            except Exception as e:
                self.logger.error(f"Error training model {name}: {e}")  
        self.logger.info(f"Trained models:{class_results_dict['Model Name']}")
        return class_results_dict            
