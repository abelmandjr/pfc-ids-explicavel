"""Pré-processador partilhado por treino, avaliação entre domínios e protótipo.

Sem parâmetros aprendidos: fixa a ordem das colunas e aplica log1p aos atributos de volume
(bytes, pacotes, débito). Pode por isso ser reutilizado tal e qual noutros domínios.
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from config import DROP_FEATURES, TARGET_ATTACK, TARGET_BINARY, TARGET_FAMILY

VOLUME_KEYS = ("BYTES", "PKTS", "THROUGHPUT")


def model_features(columns) -> list[str]:
    """Atributos de entrada do modelo: tudo excepto alvos e atributos espúrios."""
    return [c for c in columns
            if c not in (TARGET_BINARY, TARGET_ATTACK, TARGET_FAMILY) and c not in DROP_FEATURES]


def volume_features(features) -> list[str]:
    return [c for c in features if any(k in c for k in VOLUME_KEYS)]


class Preprocessor(BaseEstimator, TransformerMixin):
    def __init__(self, features=None):
        self.features = features

    def fit(self, X: pd.DataFrame, y=None):
        self.features_ = list(self.features) if self.features is not None else model_features(X.columns)
        self.log_features_ = volume_features(self.features_)
        self.log_idx_ = np.array([self.features_.index(c) for c in self.log_features_], dtype=int)
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        missing = [c for c in self.features_ if c not in X.columns]
        if missing:
            raise ValueError(f"Atributos em falta: {missing}")
        # em float64 até ao fim: alguns débitos (SECOND_BYTES) excedem o máximo de float32
        A = X[self.features_].to_numpy(dtype=np.float64, copy=True)
        A[:, self.log_idx_] = np.log1p(np.clip(A[:, self.log_idx_], 0, None))
        f32 = np.finfo(np.float32).max
        return np.clip(np.nan_to_num(A, nan=0.0, posinf=f32, neginf=-f32), -f32, f32).astype(np.float32)

    def get_feature_names_out(self, input_features=None):
        return np.array(self.features_)
