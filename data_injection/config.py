"""
criar varias versoes partidas dos dados limpos (clean_data.csv)
em cada versao meio que se faz um estrago random propositado
"""
import numpy as np


# Fixa-se a seed para os resultados serem reprodutíveis e para todos os modelos serem comparados sobre a mesma divisão dos dados 
# sem ela, cada execução dava números ligeiramente diferentes
# 
# sem seed: corro o notebook hoje e pode dar um recall de recall 0.79, corro amanhã e dá 0.81
# porque calhou um split diferente. não da para reproduzir os números
# 
# com seed: dá sempre 0.786 o notebook, o relatório e o repositório batem certo
# 
# como todos os modelos usam a mesma seed, são treinados e testados sobre exatamente a mesma divisão dos dados
# assim, quando se compara logística vs Random Forest compara-se os modelos e não a sorte de cada um ter calhado um split diferente
RANDOM_SEED = 42

# nome da coluna-alvo
TARGET_COL = "target"

# colunas continuas (nºs a serio)
# só faz sentido meter ruído / outliers / bias nestas cols e não numa
# categoria como 'sex' ou 'cp', onde multiplicar por 1.15 não significa nada
NUMERIC_COLS = [
    "age", "trestbps", "chol", "thalach", "oldpeak",
]

# cada chave é um nome, cada valor diz o tipo de estrago e os parametros (quanto e em que colunas)
CORRUPTION_PRESETS = {
    # apaga valores na coluna-alvo -> simula diagnósticos que ficaram por preencher
    # "light" mexe em 5% das linhas, "heavy" em 20%
    "missing_light": {"type": "missing", "ratio": 0.05, "columns": [TARGET_COL]},
    "missing_heavy": {"type": "missing", "ratio": 0.20, "columns": [TARGET_COL]},

    # adiciona ruído aleatório às colunas numéricas -> simula medições imprecisas, sensores com erro
    # o nível é relativo ao desvio de cada coluna (5% = pouco, 15% = bastante).
    "noise_low": {"type": "noise", "noise_level": 0.05, "columns": NUMERIC_COLS},
    "noise_high": {"type": "noise", "noise_level": 0.15, "columns": NUMERIC_COLS},

    # mete picos absurdos: multiplica por 3 algumas linhas seguidas -> simula
    # valores disparatados (ex. um colesterol de 1500)
    # 'days' é o nº de linhas seguidas a afetar (o nome vem de um template de séries temporais, aqui é só "quantas linhas")
    "outliers": {"type": "outliers", "spike_factor": 3.0, "days": 5,
                 "target_cols": NUMERIC_COLS[:5] + [TARGET_COL]},

    # multiplica tudo por 0.7 -> desloca os valores 30% para baixo de forma sistemática
    # simula um instrumento descalibrado
    "bias": {"type": "bias", "bias_factor": 0.7, "columns": NUMERIC_COLS},

    # renomeia a coluna 'target' para outro nome -> simula alguem a mudar o nome de uma coluna sem avisar
    "schema_drift": {"type": "schema_drift", "old_col": TARGET_COL,
                     "new_col": "heart_disease"},

    # duplica linhas -> simula registos repetidos (ex. o mesmo doente importado duas vezes)
    #  5% ou 25% das linhas.
    "duplicates_light": {"type": "duplicates", "ratio": 0.05},
    "duplicates_heavy": {"type": "duplicates", "ratio": 0.25},
}
