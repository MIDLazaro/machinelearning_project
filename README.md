# Heart Disease — Análise de dados e comparação de modelos

Projeto de classificação para prever a presença de doença cardíaca a partir de
13 indicadores clínicos (dataset *Cleveland Heart Disease*, UCI). O foco é o
**raciocínio**: exploração dos dados, validação, comparação rigorosa de modelos,
afinação e justificação da escolha final.

## Problema
- **Tarefa:** classificação binária (`target`: 0 = sem doença, 1 = doença).
- **Métrica principal:** **recall** — num contexto clínico o falso negativo
  (dizer a um doente que está saudável) é o erro mais caro, pelo que se otimiza
  para o minimizar, mesmo com as classes praticamente equilibradas (≈54/46).

## Resultado
No conjunto de teste único, Random Forest e XGBoost lideram; em
**cross-validation** (mais fiável com n=297), a **Regressão Logística** tem o
melhor CV recall (0.79) e CV F1 (0.80).

| Modelo | Accuracy | Recall | F1 | ROC-AUC | CV recall | CV F1 |
|---|---|---|---|---|---|---|
| **Logistic (escolhido)** | 0.83 | 0.79 | 0.82 | 0.95 | **0.79** | **0.80** |
| Random Forest | 0.87 | 0.82 | 0.85 | 0.94 | 0.77 | 0.79 |
| XGBoost | 0.87 | 0.82 | 0.85 | 0.89 | 0.77 | 0.79 |
| SVM | 0.85 | 0.79 | 0.83 | 0.95 | 0.78 | 0.80 |

**Modelo final: Regressão Logística** — melhor em cross-validation, mais simples
e interpretável (coeficientes = odds), e estável. Trade-off assumido: as árvores
superam-na no teste único, mas confio mais na CV num dataset pequeno.

## Estrutura
```
data_ingestion/    geração de dados limpos a partir do raw
data_injection/    geração de datasets corrompidos (para testar a validação)
data_validation/   schemas Pydantic (registo) + Pandera (dataset) e validação
models/            train.py (pipelines scaler+modelo), predict.py
evaluation/        metrics.py (accuracy, precision, recall, F1, ROC-AUC, CV)
scripts/           run_validation.py, run_training.py
notebooks/         heart_disease_analysis.ipynb  <-- a análise principal
tests/             test_validation.py
```

## Como correr
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Validar dados (Pandera)
python scripts/run_validation.py --data-path data/processed/clean_data.csv

# Treinar um modelo e ver métricas
python scripts/run_training.py --model-type logistic

# Testes de validação
pytest tests/ -q

# Análise completa
jupyter notebook notebooks/heart_disease_analysis.ipynb
```

## Decisões-chave
- **Pipeline (scaler + modelo) num só objeto** → o scaler é ajustado só no treino
  de cada fold em cross-validation, evitando data leakage.
- **Validação a dois níveis:** Pydantic (cada registo) e Pandera (dataset inteiro,
  antes do treino) — apanha nulls, schema drift e valores fora dos intervalos.
- **Recall como critério principal**, não accuracy — pelo custo clínico do erro.

## Próximos passos
One-hot encoding das categóricas, seleção de features (`chol`/`fbs` quase não
preveem), e ajuste do limiar de decisão para maximizar recall. (Ver §8 do notebook.)
