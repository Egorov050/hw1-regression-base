"""Предобработка base-ДЗ: name и torque не используются."""
import re
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
NUMERIC=['year','km_driven','mileage','engine','max_power']
CATEGORICAL=['fuel','seller_type','transmission','owner']
RAW_COLUMNS=NUMERIC+CATEGORICAL+['seats']

def first_number(value):
    if pd.isna(value):return np.nan
    if isinstance(value,(int,float,np.number)):return float(value)
    m=re.search(r'[-+]?\d+(?:\.\d+)?',str(value).replace(',',''))
    return float(m.group()) if m else np.nan

def parse_cars(frame):
    missing=set(RAW_COLUMNS)-set(frame.columns)
    if missing:raise ValueError('Отсутствуют колонки: '+', '.join(sorted(missing)))
    out=frame.drop(columns=['torque'],errors='ignore').copy()
    for col in ['mileage','engine','max_power']:
        out[col]=out[col].map(first_number).astype(float)
    for col in ['year','km_driven','seats']:
        out[col]=pd.to_numeric(out[col],errors='coerce')
    return out

class CarParser(TransformerMixin,BaseEstimator):
    def fit(self,X,y=None):return self
    def transform(self,X):return parse_cars(X)

def numeric_pipeline(model,scale=True):
    steps=[('impute',SimpleImputer(strategy='median'))]
    if scale:steps.append(('scale',StandardScaler()))
    return Pipeline(steps+[('model',model)])

def car_pipeline(model):
    pre=ColumnTransformer([
      ('num',Pipeline([('impute',SimpleImputer(strategy='median')),('scale',StandardScaler())]),NUMERIC),
      ('cat',Pipeline([('impute',SimpleImputer(strategy='most_frequent')),
                      ('ohe',OneHotEncoder(drop='first',handle_unknown='ignore',sparse_output=False))]),CATEGORICAL),
      ('seats',Pipeline([('impute',SimpleImputer(strategy='median')),
                        ('ohe',OneHotEncoder(drop='first',handle_unknown='ignore',sparse_output=False))]),['seats'])
    ])
    return Pipeline([('parse',CarParser()),('preprocess',pre),('model',model)])
