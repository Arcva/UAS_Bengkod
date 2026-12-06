import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

class CleanData(BaseEstimator, TransformerMixin):
    def __init__(self, clip=True):
        self.clip = clip
    def normalize(self, X):
        X = X.copy()
        for c in X:
            if pd.api.types.is_numeric_dtype(X[c]):
                X[c] = X[c].replace([np.inf,-np.inf],np.nan)
                if c == 'indeks_pembangunan_kota':
                    X[c] = X[c].where(X[c].between(0,1))
                elif c != 'persentase_kenaikan_gaji':
                    X[c] = X[c].where(X[c]>=0)
            else:
                s = X[c].astype('string').str.strip().str.lower().str.replace(r'\s+',' ',regex=True)
                s = s.replace(['','-','?','nan','null','n/a','unknown'],pd.NA)
                X[c] = s.astype(object).where(s.notna(),np.nan)
        return X
    def fit(self, X, y=None):
        X = self.normalize(X)
        self.bounds_ = {}
        if self.clip:
            for c in X.select_dtypes('number'):
                q1,q3=X[c].quantile([.25,.75]); iqr=q3-q1
                if pd.notna(iqr) and iqr>0: self.bounds_[c]=(q1-1.5*iqr,q3+1.5*iqr)
        return self
    def transform(self, X):
        X = self.normalize(X)
        for c,(lo,hi) in self.bounds_.items(): X[c]=X[c].clip(lo,hi)
        return X
