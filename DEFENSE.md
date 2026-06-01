# Banco de perguntas de defesa

Treina estas até as conseguires dizer por palavras tuas. As respostas estão
ligadas aos números reais do teu projeto.

---

**1. Porque é que isto é classificação e não regressão?**
Porque o alvo (`target`) é uma categoria — tem doença (1) ou não tem (0) — e não
uma quantidade contínua. É o significado do alvo que decide, não o facto de estar
codificado em 0/1.

**2. Porque é que escolheste o recall como métrica principal e não a accuracy?**
Pelo custo assimétrico dos erros. Num contexto clínico, um falso negativo — dizer
a um doente que está saudável — é muito mais perigoso do que um falso positivo,
que no pior caso leva a exames adicionais. O recall mede precisamente a fração de
doentes reais que apanho, por isso é o que quero maximizar.

**3. (ARMADILHA) Mas as classes estão equilibradas (54/46). Então a accuracy não chega?**
A accuracy não é enganadora *por desequilíbrio* aqui — esse é um ponto justo, e é
por isso que não uso o argumento do desequilíbrio. A razão para priorizar o recall
é outra: o custo dos erros é assimétrico. Mesmo com classes equilibradas, falhar
um doente é pior do que um falso alarme, e a accuracy trata os dois erros como
iguais. Por isso reporto a accuracy mas decido pelo recall/F1.

**4. Escolheste a Regressão Logística, mas o Random Forest e o XGBoost tiveram melhor recall no teste (0.82 vs 0.79). Porquê a logística?**
Porque confio mais na cross-validation do que numa divisão única, e em CV a
logística é a melhor (CV recall 0.79 e CV F1 0.80, contra 0.77 das árvores). Com
só 297 linhas, uma divisão de teste pode favorecer um modelo por sorte; a média de
5 folds é uma estimativa muito mais fiável. Somando a isso a interpretabilidade e
a rapidez, a logística é a escolha mais defensável. Assumo o trade-off: se o
critério fosse só o teste único, escolheria uma das árvores.

**5. O que é cross-validation e porque é mais fiável aqui?**
Parto os dados em 5 fatias, treino em 4 e avalio na que sobra, rodo até cada fatia
ter sido teste uma vez, e tiro a média dos 5 resultados. Dá uma estimativa estável
(não refém de uma divisão sortuda) e mostra-me a variação entre folds. Num dataset
pequeno isso é decisivo.

**6. O que é data leakage e como o evitaste?**
É deixar informação que não estaria disponível no momento da previsão entrar no
treino — por exemplo, ajustar o scaler ao dataset inteiro antes de dividir, o que
faz a média/desvio conterem informação do teste. Evitei-o pondo o scaler dentro de
um Pipeline: em cross-validation ele é re-ajustado só na porção de treino de cada
fold.

**7. Porquê um Pipeline (scaler + modelo) em vez de escalar à parte?**
Duas razões. Em cross-validation, garante que o `fit` do scaler só vê o treino de
cada fold (sem leakage). E em produção, o mesmo objeto aplica o mesmo
pré-processamento que no treino, o que elimina o train-serve skew (a feature ser
calculada de forma diferente nos dois lados).

**8. O que é train-serve skew e como é que o teu design o previne?**
É quando uma feature é processada de uma maneira no treino e de outra em produção,
fazendo o modelo ver dados diferentes dos que aprendeu. Como guardo o Pipeline
inteiro (scaler + modelo) e é esse objeto que serve as previsões na API, o
pré-processamento é literalmente o mesmo código nos dois lados.

**9. Porque é que escalaste os dados? Todos os modelos precisam?**
A Regressão Logística e o SVM são sensíveis à escala (o SVM obrigatoriamente),
porque usam distâncias/magnitudes. As árvores (RF, XGBoost) não precisam, mas
escalar não as prejudica, por isso uso um Pipeline uniforme para todos.

**10. Porque não fizeste imputação de valores em falta?**
O `clean_data.csv` não tem valores em falta, por isso não era necessária. O
pipeline de validação (Pandera) e os datasets corrompidos existem precisamente
para apanhar e tratar esses casos quando aparecem.

**11. O que é overfitting e viste algum aqui?**
É o modelo decorar o treino, indo bem no treino e mal em dados novos. Vi um sinal
suave nas árvores: tiveram melhor desempenho no teste único do que em
cross-validation, o que sugere que beneficiaram daquela divisão específica. A
logística manteve-se estável entre teste e CV.

**12. Qual a diferença entre precision e recall neste problema?**
Recall = dos doentes reais, quantos apanhei (não quero falhar nenhum). Precision =
das vezes que disse "doente", quantas estavam certas (não quero alarmes falsos a
mais). Aqui priorizo o recall porque falhar um doente é o erro caro.

**13. Pydantic e Pandera — o que faz cada um e onde?**
Pydantic valida um registo individual (ex.: um pedido à API), à entrada. Pandera
valida o DataFrame inteiro antes do treino — colunas certas, tipos, intervalos,
sem nulls. Níveis diferentes, momentos diferentes do pipeline.

**14. Porque não usaste uma rede neuronal?**
Com 297 linhas tabulares, uma rede neuronal é overkill: precisa de muitos dados e
afinação, faz overfit com facilidade e é caixa preta. Em dados tabulares deste
tamanho, os ensembles de árvores quase sempre as batem, e nem isso foi preciso.

**15. O que mudou a afinação de hiperparâmetros?**
Pouco. O melhor `C` foi 10, mas o CV recall melhorou só marginalmente (≈0.79).
Reporto isto honestamente: o baseline já estava bem calibrado, e é um modelo
simples sem muito que afinar. Um ganho marginal real vale mais do que um número
inflado.

**16. O que é o ROC-AUC e o que significa 0.95?**
É a capacidade do modelo de ordenar correctamente um caso positivo acima de um
negativo, agregada sobre todos os limiares. 0.5 é aleatório, 1.0 é perfeito; 0.95
indica que o modelo separa muito bem as duas classes, independentemente do limiar
de decisão escolhido.

**17. O que faz o parâmetro `C` na Regressão Logística?**
Controla a regularização — é o inverso da força da penalização. `C` baixo =
regularização forte (pesos mais pequenos, mais simples, mais bias); `C` alto =
regularização fraca (ajusta-se mais aos dados, mais variância).

**18. Se quisesses apanhar ainda mais doentes, o que farias?**
Baixava o limiar de decisão abaixo de 0.5. Isso aumenta o recall (classifico mais
casos como doentes) à custa da precision (mais falsos alarmes) — é uma alavanca
clínica explícita, a decidir consoante a tolerância a falsos positivos.

**19. Quais as principais limitações do teu trabalho?**
Dataset pequeno (métricas com variância — daí pesar a CV), categóricas tratadas
como numéricas (one-hot encoding podia ajudar a logística e o SVM), e features sem
poder preditivo (`chol`, `fbs`) que valeria a pena testar remover. Próximo passo
de operacionalização: registo de modelos em MLflow e monitorização de data drift.
