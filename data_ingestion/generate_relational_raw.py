"""
=============================================================================
 generate_relational_raw.py  —  VERSÃO COMENTADA (só para ESTUDO)
=============================================================================
Este ficheiro foi APAGADO do teu projeto (não é usado pela tua análise).
Está aqui apenas para perceberes o que ele fazia.

O QUE FAZ, em uma frase:
  Pega nos dados limpos (uma tabela única) e parte-os em 3 tabelas separadas
  com IDs — como se viessem de uma base de dados relacional real — e mete-lhes
  imperfeições de propósito (linhas em falta, registos "fantasma", ruído).
  Depois prova, com joins, que consegue voltar a juntar tudo corretamente.

PORQUÊ existe (didática do instrutor):
  Na vida real os dados não vêm numa tabela bonita; vêm em várias tabelas
  (pacientes numa, exames noutra, diagnósticos noutra) que tens de unir por
  uma chave. Este script SIMULA esse cenário para treinar ingestão + joins.
=============================================================================
"""
import pandas as pd
import numpy as np
from pathlib import Path

RAW_DIR = Path(__file__).parent.parent / "data" / "raw"
RELATIONAL_DIR = RAW_DIR / "relational"   # onde as 3 tabelas vão ser gravadas

RANDOM_SEED = 42   # semente fixa -> a "aleatoriedade" é sempre a mesma (reprodutível)

column_names = [
    "age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
    "thalach", "exang", "oldpeak", "slope", "ca", "thal", "num",
]

# As colunas que vão para a tabela "clínica" (resultados de exames).
clinical_cols = [
    "cp", "trestbps", "chol", "fbs", "restecg",
    "thalach", "exang", "oldpeak", "slope", "ca", "thal",
]


def load_and_clean():
    # Exatamente a mesma limpeza do ingestion.py (lê o cru, tira "?", cria target).
    df = pd.read_csv(RAW_DIR / "processed.cleveland.data", header=None, names=column_names)
    df = df.replace("?", pd.NA).dropna().reset_index(drop=True)
    df["ca"] = df["ca"].astype(float)
    df["thal"] = df["thal"].astype(float)
    df["target"] = (df["num"] > 0).astype(int)
    return df


def generate_relational_data():
    RELATIONAL_DIR.mkdir(parents=True, exist_ok=True)

    df = load_and_clean()
    n = len(df)                              # 297 doentes

    rng = np.random.default_rng(RANDOM_SEED) # gerador aleatório reprodutível
    df["sample_id"] = range(1, n + 1)        # dá um ID único a cada doente (1..297)

    # ---- TABELA 1: patient (dados demográficos, TODOS os doentes) ----
    # Fica só com id + idade + sexo. É a tabela "completa", a âncora dos joins.
    patient = df[["sample_id", "age", "sex"]].copy()
    patient.to_csv(RELATIONAL_DIR / "patient.csv", index=False)
    print(f"patient: {len(patient)} rows")

    # ---- TABELA 2: clinical (resultados de exames) ----
    # Fica com id + as colunas clínicas.
    clinical = df[["sample_id"] + clinical_cols].copy()
    # IMPERFEIÇÃO 1: apaga 8 linhas à sorte -> simula exames em falta para alguns
    # doentes (ou seja, nem todos os pacientes têm registo clínico).
    drop_clinical_idx = rng.choice(clinical.index, size=8, replace=False)
    clinical = clinical.drop(drop_clinical_idx)
    # Renomeia a chave para 'clinical_id' (nomes diferentes por tabela, como na vida real).
    clinical = clinical.rename(columns={"sample_id": "clinical_id"})

    # IMPERFEIÇÃO 2: cria 5 registos clínicos "fantasma" com IDs que NÃO existem
    # na tabela patient (ids 298..302). Simula exames órfãos (sem doente associado).
    fake_clinical_ids = range(n + 1, n + 6)
    real_clinical = clinical[clinical_cols]
    # Copia 5 linhas reais à sorte para servirem de base aos fantasmas...
    sample_rows = real_clinical.sample(n=5, replace=True, random_state=rng)
    noise_cat = rng.integers(0, 2, size=(5, 5))      # máscara 0/1 p/ trocar categóricas
    noise_cont = rng.normal(1, 0.03, size=(5, 6))    # fator ~1 +/-3% p/ ruído nas contínuas

    fake_clinical = pd.DataFrame({"clinical_id": list(fake_clinical_ids)})
    # ...e adiciona-lhes ruído: nas 5 primeiras colunas (categóricas) troca alguns
    # valores por outros válidos; nas restantes (contínuas) multiplica por ~1 +/- 3%.
    for i, col in enumerate(clinical_cols[:5]):
        vals = sample_rows[col].values.copy()
        flip = noise_cat[:, i] == 1
        vals[flip] = rng.choice(real_clinical[col].unique(), size=flip.sum())
        fake_clinical[col] = vals
    for i, col in enumerate(clinical_cols[5:]):
        fake_clinical[col] = np.clip(sample_rows[col].values * noise_cont[:, i], 0, None)

    # Junta os reais + os 5 fantasmas e grava.
    clinical = pd.concat([clinical, fake_clinical], ignore_index=True)
    clinical.to_csv(RELATIONAL_DIR / "clinical.csv", index=False)
    print(f"clinical: {len(clinical)} rows (incl. 5 fake)")

    # ---- TABELA 3: outcome (o diagnóstico/alvo) ----
    outcome = df[["sample_id", "target"]].copy()
    # IMPERFEIÇÃO 3: apaga 12 linhas -> alguns doentes sem diagnóstico registado.
    drop_outcome_idx = rng.choice(outcome.index, size=12, replace=False)
    outcome = outcome.drop(drop_outcome_idx)
    outcome = outcome.rename(columns={"sample_id": "outcome_id"})
    # IMPERFEIÇÃO 4: 7 diagnósticos fantasma (ids 303..309) com target aleatório.
    fake_outcome_ids = range(n + 6, n + 13)
    fake_outcome = pd.DataFrame({
        "outcome_id": list(fake_outcome_ids),
        "target": rng.integers(0, 2, size=7).tolist(),
    })
    outcome = pd.concat([outcome, fake_outcome], ignore_index=True)
    outcome.to_csv(RELATIONAL_DIR / "outcome.csv", index=False)
    print(f"outcome: {len(outcome)} rows (incl. 7 fake)")
    print("\nDone. Files saved to:", RELATIONAL_DIR)


def verify_merge_integrity():
    """
    Prova que conseguimos reconstruir os dados a partir das 3 tabelas, e mostra
    a diferença entre LEFT join e INNER join — o ponto pedagógico do exercício.
    """
    original = load_and_clean()
    original["sample_id"] = range(1, len(original) + 1)

    patient = pd.read_csv(RELATIONAL_DIR / "patient.csv")
    clinical = pd.read_csv(RELATIONAL_DIR / "clinical.csv")
    outcome = pd.read_csv(RELATIONAL_DIR / "outcome.csv")

    # A tabela patient tem de ter todos os doentes originais (é a âncora).
    assert len(patient) == len(original)

    # LEFT join a partir de patient: mantém TODOS os doentes, mesmo os que não
    # têm registo clínico/diagnóstico (esses ficam com NaN nessas colunas).
    merged = patient.merge(clinical, left_on="sample_id", right_on="clinical_id", how="left")
    merged = merged.merge(outcome, left_on="sample_id", right_on="outcome_id", how="left")
    assert len(merged) == len(original)   # LEFT preserva todas as linhas

    nan_clinical = merged[clinical_cols].isna().any(axis=1).sum()  # quantos sem clínica
    nan_outcome = merged["target"].isna().sum()                    # quantos sem diagnóstico
    print(f"   Missing clinical: {nan_clinical}, Missing outcome: {nan_outcome}")
    overlap_both = (merged[clinical_cols].isna().any(axis=1) & merged["target"].isna()).sum()

    # INNER join: só fica quem tem registo nas TRÊS tabelas (perde os incompletos
    # e ignora os fantasmas, porque os ids fantasma não existem em patient).
    inner = patient.merge(clinical, left_on="sample_id", right_on="clinical_id", how="inner")
    inner = inner.merge(outcome, left_on="sample_id", right_on="outcome_id", how="inner")
    expected_inner = len(original) - nan_clinical - nan_outcome + overlap_both
    assert len(inner) == expected_inner

    # Verifica que, nas linhas completas, os valores batem certo com o original
    # (ou seja, partir e voltar a juntar não corrompeu nada).
    overlap = merged.dropna(subset=clinical_cols + ["target"]).copy()
    if len(overlap) > 0:
        overlap = overlap.merge(original, on="sample_id", how="inner", suffixes=("_merged", "_orig"))
        for col in clinical_cols:
            assert (np.abs(overlap[f"{col}_merged"] - overlap[f"{col}_orig"]) < 1e-10).all()
        assert (overlap["target_merged"] == overlap["target_orig"]).all()

    print("Merge integrity verificado: as linhas completas batem com o original")
    print(f"   LEFT join: {len(merged)} linhas | INNER join: {len(inner)} linhas")


if __name__ == "__main__":
    generate_relational_data()
    verify_merge_integrity()
