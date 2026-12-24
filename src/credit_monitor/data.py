"""Download, limpeza e divisão do dataset UCI Default of Credit Card Clients."""

import hashlib
import hmac
import io
import os
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from . import config


def download_raw(destination: Path = config.RAW_FILE) -> Path:
    """Baixa a planilha original da UCI, se ela ainda não estiver em disco."""
    if destination.exists():
        return destination
    with urllib.request.urlopen(config.DATA_URL, timeout=120) as response:
        archive = zipfile.ZipFile(io.BytesIO(response.read()))
    name = next(n for n in archive.namelist() if n.lower().endswith(".xls"))
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(archive.read(name))
    return destination


def load_raw(path: Path = config.RAW_FILE) -> pd.DataFrame:
    # A primeira linha da planilha traz X1..X23; os nomes reais estão na segunda.
    return pd.read_excel(path, header=1)


def pseudonymize(ids: pd.Series) -> pd.Series:
    """Troca o identificador por um HMAC (pseudonimização, LGPD, art. 13, § 4º).

    Sem o segredo, não dá para refazer a ligação testando todos os códigos possíveis,
    o que um hash simples permitiria. Em produção, a chave vem de um cofre.
    """
    secret = os.environ.get("CREDIT_MONITOR_HMAC_KEY", "chave-de-demonstracao").encode()
    return ids.map(lambda i: hmac.new(secret, str(i).encode(), hashlib.sha256).hexdigest()[:16])


def clean(raw: pd.DataFrame) -> pd.DataFrame:
    """Gera o dataset limpo que serve de base para o treino e para o contrato."""
    df = raw.rename(columns={"PAY_0": "PAY_1", "default payment next month": config.TARGET})
    df = df.drop_duplicates(subset=[c for c in df.columns if c != "ID"])
    # A UCI não documenta EDUCATION 0, 5 e 6 nem MARRIAGE 0; viram "outros".
    df["EDUCATION"] = df["EDUCATION"].where(df["EDUCATION"].isin([1, 2, 3, 4]), 4)
    df["MARRIAGE"] = df["MARRIAGE"].where(df["MARRIAGE"].isin([1, 2, 3]), 3)
    keys = pseudonymize(df.pop("ID"))
    df = df.astype("int64")
    df.insert(0, config.ID_COLUMN, keys)
    return df.reset_index(drop=True)


def split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Separa a Referência (60%, usada no treino) da base de Produção (40%)."""
    reference, production = train_test_split(
        df, test_size=0.4, stratify=df[config.TARGET], random_state=config.SEED
    )
    return reference.reset_index(drop=True), production.reset_index(drop=True)


def monthly_batches(production: pd.DataFrame) -> list[pd.DataFrame]:
    """Divide a base de produção em lotes mensais de tamanho parecido."""
    count = len(config.BATCH_INTENSITIES)
    return [production.iloc[i::count].reset_index(drop=True) for i in range(count)]
