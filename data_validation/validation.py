"""
as funções que correm os schemas. schemas.py define as regras, aqui aplicamo-las
"""
import pandas as pd
import pandera.errors
from pydantic import ValidationError

from data_validation.schemas import HeartDiseaseRecord, HeartDiseaseSchema
from config import get_logger

logger = get_logger(__name__)


def validate_heart_record(row: dict):
    """valida um registo com o Pydantic. Devolve True, erro ou None"""
    try:
        # se o registo violar alguma regra, o Pydantic retorna ValidationError
        HeartDiseaseRecord(**row)
        return True, None
    except ValidationError as e:
        return False, str(e)


def validate_heart_data_pandera(df: pd.DataFrame):
    """valida o dataset inteiro com o Pandera."""
    try:
        # lazy=True -> em vez de parar no primeiro erro, junta todos os erros e só depois falha
        # assim vejo tudo o que está mal de uma só vez
        HeartDiseaseSchema.validate(df, lazy=True)
        logger.info(f"Pandera validation passed ({len(df)} rows)")
        return True, None
    except pandera.errors.SchemaErrors as e:
        # e.failure_cases é uma tabela com cada valor que falhou e porquê.
        logger.warning(f"Pandera validation failed:\n{e.failure_cases}")
        return False, e.failure_cases
