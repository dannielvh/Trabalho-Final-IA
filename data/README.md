# Base de Dados — Parte 1

**Nome:** Spotify Tracks Dataset (114k Tracks)  
**Origem:** Kaggle — `maharshipandya/spotify-tracks-dataset`  
**URL:** https://www.kaggle.com/datasets/maharshipandya/spotify-tracks-dataset  
**Licença:** CC0: Public Domain (os dados derivam da Spotify Web API e seguem os termos de uso da plataforma)

## Arquivo utilizado

- `raw/dataset.csv`: base original com 114.000 faixas e 114 gêneros.
- A Parte 1 filtra seis gêneros (`classical`, `hip-hop`, `heavy-metal`, `country`, `techno` e `sleep`),
  remove duplicatas e mantém 5.045 instâncias após a limpeza.

## Download

O arquivo `raw/dataset.csv` está incluído no repositório, pois a licença CC0 permite redistribuição.
Para recriá-lo a partir da origem, baixe `dataset.csv` no Kaggle e coloque-o em `data/raw/dataset.csv`.
O script `src/supervised/train_models.py` lê exatamente esse caminho.

## Processados

O diretório `processed/` é reservado para versões intermediárias geradas por scripts. Atualmente o
pipeline da Parte 1 faz a limpeza em memória e não persiste arquivos nesse diretório.
