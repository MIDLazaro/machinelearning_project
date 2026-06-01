"""
DATA INGESTION: 
transforma os dados raw (processed.cleveland.data) em um CSV (clean_data.csv) dentro do data/processed que depois é utilizado na analise.
"""
import pandas as pd
from pathlib import Path

# aponta para onde estao os dados raw e para onde vao apos limpeza
RAW_DIR = Path(__file__).parent.parent / "data" / "raw"
PROCESSED_DIR = Path(__file__).parent.parent / "data" / "processed"

# os dados de raw nao tem cabeçalho 
# atribui os nomes das 14 colunas por ordem que aparecem nos dados
# a última coluna ('num') é o alvo original (gravidade 0-4)
column_names = [
    "age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
    "thalach", "exang", "oldpeak", "slope", "ca", "thal", "num",
]

def load_and_clean():
    # 1) LER: o ficheiro raw. sem header;
    #    names=column_names atribui os nomes que definidos acima
    df = pd.read_csv(RAW_DIR / "processed.cleveland.data",
                     header=None, names=column_names)

    # datatype das colunas
    print(df_raw.dtypes)
    # quantos ? por coluna  ca 4  thal 2 
    print((df_raw == "?").sum()[(df_raw == "?").sum() > 0])
    # onde estao as 6 linhas afetadas  
    print(df_raw[df_raw.eq("?").any(axis=1)])

    # 2) LIMPAR: os valores em NULL. no ficheiro raw aparecem como "?"
    #    substitui-se ? por NA (porque pandas) e
    #    removemos essas linhas com dropna()
    #    6 linhas removidas -> de 303 ficamos com 297
    #    reset_index reordena os índices de 0 a 296 depois de apagar linhas
    df = df.replace("?", pd.NA).dropna().reset_index(drop=True)

    # 3) CORRIGIR TIPOS: como 'ca' e 'thal' continham "?", o pandas leu-as como datatype string
    #    agora que estão limpas, converte-se para float
    df["ca"] = df["ca"].astype(float)
    df["thal"] = df["thal"].astype(float)

    # 4) CRIAR O ALVO BINÁRIO: a coluna original 'num' mede gravidade de 0 a 4
    #    (0 = sem doença significativa, 1-4 = doença em nº crescente de vasos)
    #    para classificação binária colapsa-se: qualquer valor > 0 atribui-se 1
    df["target"] = (df["num"] > 0).astype(int)

    # 5) como em 4 criou-se a coluna target com base em 'num', já não precisamos dela e apagamos
    clean = df.drop(columns=["num"])

    # 6) GRAVAR: o resultado 
    #   mkdir(exist_ok=True) cria a pasta se não existir
    #   index=False para não escrever a coluna de índice no CSV
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    clean.to_csv(PROCESSED_DIR / "clean_data.csv", index=False)
    return clean


if __name__ == "__main__":
    df = load_and_clean()
    print(f"Clean data shape: {df.shape}")   # esperado: (297, 14)
    print(df.head())
