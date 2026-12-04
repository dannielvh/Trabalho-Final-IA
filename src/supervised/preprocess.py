"""
Módulo de pré-processamento da Parte 1 (Aprendizado Supervisionado).

Responsável por carregar, limpar e filtrar a base Spotify 114k Tracks,
definir as colunas utilizadas e construir o ColumnTransformer que aplica
StandardScaler, OneHotEncoder e passthrough sem vazamento de dados.
"""

import unicodedata

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

RANDOM_STATE = 42

GENEROS = ['classical', 'hip-hop', 'heavy-metal', 'country', 'techno', 'sleep']

NUM_COLS = [
    'danceability', 'energy', 'loudness', 'speechiness', 'acousticness',
    'instrumentalness', 'liveness', 'valence', 'tempo', 'duration_ms',
]
CAT_COLS = ['key', 'time_signature']
BIN_COLS = ['mode', 'explicit']
FEATURE_COLS = NUM_COLS + CAT_COLS + BIN_COLS
TARGET_COL = 'track_genre'


def slug(texto: str) -> str:
    """Converte um nome em um slug ASCII seguro para arquivos."""
    texto = unicodedata.normalize('NFKD', texto).encode('ascii', 'ignore').decode('ascii')
    return texto.lower().replace(' ', '_')


def load_and_clean_data(csv_path: str) -> pd.DataFrame:
    """Carrega o CSV e aplica a limpeza/filtragem documentada no relatório."""
    df_raw = pd.read_csv(csv_path)
    print(f"  * Dataset original: {df_raw.shape[0]} instâncias, {df_raw.shape[1]} colunas.")

    disponiveis = set(df_raw[TARGET_COL].unique())
    faltando = [g for g in GENEROS if g not in disponiveis]
    if faltando:
        raise ValueError(f"Gêneros não encontrados no CSV: {faltando}")

    df = df_raw[df_raw[TARGET_COL].isin(GENEROS)].copy()
    df = df.dropna(subset=['artists', 'track_name'])

    # Remove faixas que aparecem com múltiplos gêneros (ambiguidade de rótulo)
    n_generos = df.groupby('track_id')[TARGET_COL].nunique()
    ambiguos = n_generos[n_generos > 1].index
    df = df[~df['track_id'].isin(ambiguos)]

    # Remove duplicidades de ID e pares (artista, nome da música)
    df = df.drop_duplicates(subset='track_id')
    df = df.drop_duplicates(subset=['artists', 'track_name'])
    df = df.reset_index(drop=True)

    print(f"  * Após filtragem dos 6 gêneros e desduplicação: {df.shape[0]} instâncias limpas.")
    print("  * Distribuição por gênero:")
    for genre, count in df[TARGET_COL].value_counts().items():
        pct = (count / len(df)) * 100
        print(f"      - {genre:<12}: {count:>4} faixas ({pct:.1f}%)")

    return df


def prepare_features(df: pd.DataFrame):
    """Separa X, y e os grupos (artistas) usados no agrupamento da validação."""
    df = df.copy()
    df['explicit'] = df['explicit'].map({'True': 1, 'False': 0, True: 1, False: 0}).astype(float)
    X = df[FEATURE_COLS].copy()
    y = df[TARGET_COL].copy()
    groups = df['artists'].copy()
    return X, y, groups


def build_preprocessor(with_scaler: bool = True) -> ColumnTransformer:
    """ColumnTransformer ajustado apenas dentro das dobras de treino."""
    numeric = StandardScaler() if with_scaler else 'passthrough'
    return ColumnTransformer(transformers=[
        ('num', numeric, NUM_COLS),
        ('cat', OneHotEncoder(handle_unknown='ignore'), CAT_COLS),
        ('bin', 'passthrough', BIN_COLS),
    ])
