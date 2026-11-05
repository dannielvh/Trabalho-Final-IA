import os, warnings, unicodedata
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import StratifiedGroupKFold, cross_validate, RandomizedSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder, LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.feature_selection import f_classif
from sklearn.dummy import DummyClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report
)

warnings.filterwarnings('ignore')
sns.set_theme(style='whitegrid', palette='muted')

BASE_DIR = os.path.dirname(os.path.abspath(__file__)) if '__file__' in globals() else os.getcwd()
OUTPUT_DIR = os.path.join(BASE_DIR, 'figures')
os.makedirs(OUTPUT_DIR, exist_ok=True)
CSV_PATH = os.path.join(BASE_DIR, 'dataset.csv')   # arquivo baixado do Kaggle

RANDOM_STATE = 42
TUNE = True        # False = pula a busca de hiperparametros (mais rapido)


def slug(texto):
    """Converte um nome em um slug ASCII (sem acentos/espacos)."""
    texto = unicodedata.normalize('NFKD', texto).encode('ascii', 'ignore').decode('ascii')
    return texto.lower().replace(' ', '_')


# ============================================================
# 1. CARREGAMENTO E FILTRO DOS DADOS
# ============================================================
GENEROS = ['classical', 'hip-hop', 'heavy-metal', 'country', 'techno', 'sleep']

df = pd.read_csv(CSV_PATH)
print(f"Dataset original: {df.shape[0]} instancias, {df.shape[1]} colunas")

disponiveis = set(df['track_genre'].unique())
faltando = [g for g in GENEROS if g not in disponiveis]
if faltando:
    raise ValueError(f"Generos nao encontrados no CSV: {faltando}")

df = df[df['track_genre'].isin(GENEROS)].copy()
df = df.dropna(subset=['artists', 'track_name'])

# Remove faixas que aparecem em mais de um genero (rotulo ambiguo) e duplicatas
n_generos = df.groupby('track_id')['track_genre'].nunique()
ambiguos = n_generos[n_generos > 1].index
df = df[~df['track_id'].isin(ambiguos)]
df = df.drop_duplicates(subset='track_id')
df = df.drop_duplicates(subset=['artists', 'track_name'])
df = df.reset_index(drop=True)

print(f"Apos filtro de generos e remocao de duplicatas: {df.shape[0]} instancias")

# ============================================================
# 2. FEATURES E TARGET
# ============================================================
# Apenas caracteristicas de audio/faixa. 'popularity' fica de fora de proposito:
# nao e uma caracteristica sonora e pode variar muito entre generos.
num_cols = ['danceability', 'energy', 'loudness', 'speechiness', 'acousticness',
            'instrumentalness', 'liveness', 'valence', 'tempo', 'duration_ms']
cat_cols = ['key', 'time_signature']      # categoricas -> one-hot
bin_cols = ['mode', 'explicit']           # binarias -> passthrough
feature_cols = num_cols + cat_cols + bin_cols
target_col = 'track_genre'

df['explicit'] = df['explicit'].map({'True': 1, 'False': 0, True: 1, False: 0}).astype(float)

groups = df['artists']   # mesmo artista nunca fica em treino e teste ao mesmo tempo
