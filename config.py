"""
CONFIG GLOBAL: paths, seed e logger
"""
import os
from pathlib import Path
import logging

RANDOM_SEED = 42

# paths das pastas de dados construídos a partir da localização deste ficheiro 
# são relativos, funcionam em qualquer máquina (sem paths fixos)
DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
RAW_DIR = os.path.join(DATA_DIR, "raw")              # dados raw
PROCESSED_DIR = os.path.join(DATA_DIR, "processed")  # dados limpos / corrompidos
FEATURES_DIR = os.path.join(DATA_DIR, "features")    # reservado (não usado)

# configura o logging para todo o projeto: 
# nível INFO, com data/hora, nome do módulo e a mensagem
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)


def get_logger(name):
    # cada módulo chama get_logger(__name__) para ter o seu próprio logger
    return logging.getLogger(name)
