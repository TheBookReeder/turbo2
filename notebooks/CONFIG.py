"""CONFIG.py: all static variables are stored here for ease of editing"""


import logging
import base64
import pandas as pd
import posixpath
import pytz

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC
from xgboost import XGBClassifier
from sklearn.linear_model import SGDClassifier
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier

# # *************************** Model Dictionary *************************
# Creating a dictionary of models with model types
models = {
    'LR': {
        'model': LogisticRegression(solver='lbfgs'),
        'model_type': 'Non-tree'
    },
    'RandForest': {
        'model': RandomForestClassifier(n_estimators=100, 
                                        max_depth=2, 
                                        random_state=42),
        'model_type': 'Tree'
    },
    'CART': {
        'model': DecisionTreeClassifier(),
        'model_type': 'Tree'
    },
    'NB': {
        'model': GaussianNB(),
        'model_type': 'Non-tree'
    },
    'XGboost': {
        'model': XGBClassifier(objective='binary:logistic',
                               eval_metric='logloss',
                               alpha=0.1),
        'model_type': 'Tree'
    },
    'GBR': {
        'model': GradientBoostingClassifier(),
        'model_type': 'Tree'
    },
    'LinearSVM': {
        'model': SGDClassifier(random_state=42),
        'model_type': 'Non-tree'
    },
    'Non-linear SVM': {
        'model': SVC(gamma="scale"),
        'model_type': 'Non-tree'
    }
}
