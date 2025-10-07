"""CONFIG.py: all static variables are stored here for ease of editing"""

from xgboost import XGBClassifier


# Creating a dictionary of models with model types
models = {
    'XGboost': {
        'model': XGBClassifier(objective='binary:logistic',
                               eval_metric='logloss',
                               scale_pos_weight=4.16,
                               gamma= 0.0,
                               learning_rate=0.25, 
                               max_depth= 10, 
                               n_estimators= 300),  
        'model_type': 'Tree'
    }
}

