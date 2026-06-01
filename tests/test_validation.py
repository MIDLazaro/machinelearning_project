# TESTES AUTOMATICOS DE VALIDAÇAO
# provam que as regras fazem o que digo:
# registos válidos passam, inválidos chumbam, dados limpos passam e corrompidos chumbam
# pytest tests/ -q
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

import pandas as pd
import pytest
from data_validation.schemas import HeartDiseaseRecord
from data_validation.validation import (
    validate_heart_record, validate_heart_data_pandera
)

# um registo de exemplo que cumpre todas as regras (serve de base aos testes)
VALID = dict(age=63, sex=1, cp=1, trestbps=145, chol=233, fbs=1, restecg=2,
             thalach=150, exang=0, oldpeak=2.3, slope=3, ca=0, thal=6)


def test_valid_record_passes():
    # registo bom -> tem de passar, sem erros
    ok, err = validate_heart_record(VALID)
    assert ok and err is None


def test_negative_age_fails():
    # idade negativa viola a regra "must_be_positive" -> tem de chumbar
    bad = {**VALID, "age": -5}
    ok, _ = validate_heart_record(bad)
    assert not ok


def test_non_binary_sex_fails():
    # sex=3 viola a regra "must_be_binary" (só 0 ou 1) -> tem de chumbar
    bad = {**VALID, "sex": 3}
    ok, _ = validate_heart_record(bad)
    assert not ok


def test_clean_dataset_passes_pandera():
    # O dataset limpo tem de passar a validação de dataset
    df = pd.read_csv(Path(__file__).parent.parent / "data/processed/clean_data.csv")
    ok, _ = validate_heart_data_pandera(df)
    assert ok


def test_corrupted_dataset_fails_pandera():
    # um dataset corrompido (com nulls no alvo) tem de chumbar 
    # prova que a validação apanha o problema
    df = pd.read_csv(Path(__file__).parent.parent /
                     "data/processed/corrupted/corrupted_missing_heavy.csv")
    ok, _ = validate_heart_data_pandera(df)
    assert not ok
