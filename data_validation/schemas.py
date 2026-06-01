"""
Schemas Validation — dois níveis, duas ferramentas

- Pydantic: HeartDiseaseRecord -> a nível do REGISTO em si, valida UM registo de cada vez
  (ex. um pedido que chega) verifica tipos e regras, rejeita logo à porta.
- Pandera: HeartDiseaseSchema -> a nível do DATASET, valida o DF inteiro antes do treino: 
colunas certas, tipos, intervalos de valores, sem nulls
"""
from pydantic import BaseModel, field_validator
import pandera.pandas as pa


class HeartDiseaseRecord(BaseModel):
    # o Pydantic vai rejeitar um registo onde, p.ex., 'age' venha como string em vez de float
    age: float
    sex: float
    cp: float
    trestbps: float
    chol: float
    fbs: float
    restecg: float
    thalach: float
    exang: float
    oldpeak: float
    slope: float
    ca: float
    thal: float

    # regra extra: sex/fbs/exang são binárias -> só podem ser 0 ou 1
    @field_validator("sex", "fbs", "exang")
    @classmethod
    def must_be_binary(cls, v):
        if v not in (0.0, 1.0):
            raise ValueError("expected 0 or 1")
        return v

    # Regra extra: estas medições têm de ser positivas 
    # idade, tensão, colesterol e frequência cardíaca não fazem sentido <= 0
    @field_validator("age", "trestbps", "chol", "thalach")
    @classmethod
    def must_be_positive(cls, v):
        if v <= 0:
            raise ValueError("must be positive")
        return v


# verificacao do schema do dataset inteiro. para cada coluna defino o tipo + uma regra:
#   in_range(min, max) -> o valor tem de estar dentro deste intervalo
#   isin([...])        -> só estes valores são aceites (para as categóricas)
#   nullable=False     -> a coluna não pode ter buracos (NaN)
HeartDiseaseSchema = pa.DataFrameSchema(
    {
        "age": pa.Column(float, pa.Check.in_range(18, 100), nullable=False),
        "sex": pa.Column(float, pa.Check.isin([0.0, 1.0])),
        "cp": pa.Column(float, pa.Check.isin([1.0, 2.0, 3.0, 4.0])),   # 4 tipos de dor
        "trestbps": pa.Column(float, pa.Check.in_range(80, 220), nullable=False),
        "chol": pa.Column(float, pa.Check.in_range(100, 600), nullable=False),
        "fbs": pa.Column(float, pa.Check.isin([0.0, 1.0])),
        "restecg": pa.Column(float, pa.Check.isin([0.0, 1.0, 2.0])),
        "thalach": pa.Column(float, pa.Check.in_range(60, 220), nullable=False),
        "exang": pa.Column(float, pa.Check.isin([0.0, 1.0])),
        "oldpeak": pa.Column(float, pa.Check.in_range(0, 10), nullable=False),
        "slope": pa.Column(float, pa.Check.isin([1.0, 2.0, 3.0])),
        "ca": pa.Column(float, pa.Check.isin([0.0, 1.0, 2.0, 3.0])),
        "thal": pa.Column(float, pa.Check.isin([3.0, 6.0, 7.0])),      # valores válidos: 3, 6, 7
        "target": pa.Column(int, pa.Check.isin([0, 1])),               # alvo só 0 ou 1
    },
    strict=False,   # não chumba se houver colunas a mais do que as definidas
    coerce=True,    # tenta converter o tipo automaticamente antes de validar
)
