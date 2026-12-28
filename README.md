# 🔎 Seleção de Características com Métodos Filter

Este projeto apresenta um estudo experimental sobre técnicas de **Seleção de Características (Feature Selection)** da categoria Filter, aplicadas à base de dados Digits, disponibilizada pelo Scikit-learn.

O objetivo é investigar como a redução da dimensionalidade dos dados influencia o desempenho de um classificador, comparando três métodos de seleção de atributos: Variance Threshold, Informação Mútua e ANOVA F-Value.

Os experimentos utilizam o algoritmo **K-Nearest Neighbors (KNN)** para avaliar o impacto das técnicas em relação à acurácia, ao F1-score e aos tempos de processamento.

## 🎯 Objetivos

- Implementar diferentes técnicas de seleção de características da categoria Filter.
- Investigar a redução da dimensionalidade dos dados.
- Comparar o desempenho de modelos com e sem seleção de características.
- Avaliar o impacto da seleção de atributos na acurácia e no F1-score.
- Comparar os custos computacionais envolvidos no processo de seleção e treinamento.

## 📚 Base de dados

O experimento utiliza a base **Digits**, disponibilizada pela biblioteca Scikit-learn.

O conjunto contém imagens de dígitos manuscritos de 0 a 9, representadas por matrizes de 8 × 8 pixels.

| Característica | Valor |
|---|---:|
| Total de imagens | 1.797 |
| Número de classes | 10 |
| Dimensão das imagens | 8 × 8 pixels |
| Atributos por imagem | 64 |
| Conjunto de treinamento | 1.437 imagens |
| Conjunto de teste | 360 imagens |

Cada imagem é representada por um vetor de 64 atributos, em que cada atributo corresponde à intensidade de um pixel.

A base é carregada diretamente pelo Scikit-learn, não sendo necessário realizar download manual de arquivos externos.

## 🧪 Metodologia

O experimento está dividido em quatro etapas principais:

1. Preparação e divisão dos dados.
2. Treinamento de um modelo de referência sem seleção de características.
3. Aplicação das técnicas de seleção de atributos.
4. Comparação dos resultados obtidos.

### 1. Preparação dos dados

Inicialmente, a base Digits é carregada e dividida em conjuntos de treinamento e teste.

A divisão utiliza a proporção de 80% para treinamento e 20% para teste, preservando a distribuição das classes por meio da estratificação.

**Configurações utilizadas:**

- Proporção de treinamento: 80%.
- Proporção de teste: 20%.
- Semente aleatória: 42.
- Número original de atributos: 64.

### 2. Modelo de referência (Baseline)

Como referência para comparação, é treinado um classificador K-Nearest Neighbors (KNN), utilizando todos os 64 atributos originais.

A configuração utilizada é:

```python
KNeighborsClassifier(n_neighbors=5)
```

Esse modelo estabelece o desempenho inicial que será utilizado para avaliar os efeitos das técnicas de seleção de características.

### 3. Técnicas de seleção de características

Foram implementados três métodos pertencentes à categoria Filter.

#### Variance Threshold

O método Variance Threshold elimina atributos que apresentam variância inferior a um determinado limiar.

A técnica permite remover características com pouca variação entre as amostras, identificando atributos que podem não contribuir significativamente para a classificação.

Foram avaliados os seguintes limiares:

```python
thresh_candidates = [
    0.0, 0.5, 1.0, 2.0,
    3.0, 5.0, 7.5, 10.0
]
```

O melhor limiar é selecionado com base na acurácia média obtida na validação cruzada.

#### Informação Mútua (Mutual Information)

A Informação Mútua avalia a dependência estatística entre cada atributo e a variável de saída.

O método permite identificar características com maior capacidade de fornecer informações sobre a classe a ser prevista.

Foi utilizada a função `mutual_info_classif`, associada ao seletor `SelectKBest`.

A quantidade de atributos é escolhida entre os seguintes valores:

```python
k_candidates = list(range(10, 65, 5))
```

#### ANOVA F-Value

O método ANOVA F-Value utiliza uma estatística baseada na relação entre a variabilidade das classes e a variabilidade interna de cada classe.

A técnica permite avaliar a capacidade discriminativa individual dos atributos.

Foi utilizada a função `f_classif`, também associada ao seletor `SelectKBest`.

Assim como na Informação Mútua, a quantidade de atributos é selecionada entre 10 e 60, com intervalos de cinco atributos.

### 4. Classificador

Todas as abordagens utilizam o mesmo algoritmo de classificação:

**K-Nearest Neighbors (KNN)**

| Parâmetro | Valor |
|---|---|
| Algoritmo | KNN |
| Número de vizinhos | 5 |
| Métrica de avaliação | Acurácia e F1-score ponderado |

A utilização de um classificador comum permite comparar o impacto das diferentes técnicas de seleção de características.

### 5. Validação e avaliação

A escolha dos parâmetros das técnicas de seleção utiliza validação cruzada com cinco divisões (5-Fold Cross Validation), aplicada ao conjunto de treinamento.

Após a seleção dos parâmetros, os modelos são treinados e avaliados no conjunto de teste.

Foram utilizadas as seguintes métricas:

- **Accuracy:** proporção de previsões corretas em relação ao total de amostras.
- **F1-Score Weighted:** média ponderada do F1-score das classes, considerando a quantidade de amostras pertencentes a cada classe.
- **Tempo de treinamento:** tempo necessário para ajustar o classificador.
- **Tempo total:** tempo de seleção das características e treinamento do classificador.

## 📊 Resultados experimentais

Os resultados mostram que todas as técnicas conseguiram reduzir a quantidade de atributos sem comprometer o desempenho final do classificador no conjunto de teste.

### Comparação dos resultados

| Abordagem | Atributos | Acurácia | F1-score |
|---|---:|---:|---:|
| Sem seleção | 64 | 98,33% | 98,32% |
| Variance Threshold | 61 | 98,33% | 98,32% |
| Informação Mútua | 50 | 98,33% | 98,32% |
| ANOVA F-Value | 50 | 98,33% | 98,32% |

### Análise da redução de dimensionalidade

- **Variance Threshold:** eliminou 3 atributos, mantendo 61 dos 64 pixels originais.
- **Informação Mútua:** eliminou 14 atributos, mantendo os 50 mais relevantes segundo o critério utilizado.
- **ANOVA F-Value:** também eliminou 14 atributos, mantendo 50 características.

As três abordagens preservaram os mesmos resultados de acurácia e F1-score observados no modelo de referência.

### Comparação dos tempos de processamento

Os tempos registrados pelo notebook foram:

| Abordagem | Tempo de treinamento | Tempo total |
|---|---:|---:|
| Sem seleção | 0,003845 s | 0,003845 s |
| Variance Threshold | 0,001744 s | 0,005973 s |
| Informação Mútua | 0,001053 s | 1,132314 s |
| ANOVA F-Value | 0,001628 s | 0,006383 s |

A Informação Mútua apresentou o maior custo computacional total, devido ao processamento necessário para calcular a dependência estatística entre os atributos e as classes.

Embora todas as técnicas tenham reduzido o tempo de treinamento do KNN nesta execução, o custo adicional de seleção influencia o tempo total do experimento.

**Conclusão:** a ANOVA F-Value e a Variance Threshold conseguiram reduzir a dimensionalidade preservando o desempenho do classificador. Entretanto, a redução de atributos não resultou necessariamente em menor tempo total de processamento.

## 🛠️ Tecnologias utilizadas

| Tecnologia | Aplicação |
|---|---|
| Python | Linguagem de programação |
| NumPy | Operações numéricas |
| Pandas | Organização e comparação dos resultados |
| Scikit-learn | Seleção de características e classificação |
| Matplotlib | Visualização dos resultados |
| Jupyter Notebook | Desenvolvimento e execução do experimento |

## 📁 Estrutura do projeto

```text
projeto/
|
├── .gitignore
|
├── main.ipynb
│
└── README.md
```

## 🚀 Como executar o projeto

### Pré-requisitos

- Python 3.10 ou superior.
- Git.
- Jupyter Notebook ou JupyterLab.

### 1. Clonar o repositório

```bash
git clone https://github.com/Liedsonfsa/Reconhecimento-de-Padroes.git
```

### 2. Acessar o diretório

```bash
cd Reconhecimento-de-Padroes
```

### 3. Criar um ambiente virtual

Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Windows:

```bash
python -m venv .venv
.venv\Scripts\activate
```

### 4. Instalar as dependências

```bash
pip install numpy pandas scikit-learn matplotlib jupyter
```

### 5. Iniciar o Jupyter Notebook

```bash
jupyter notebook
```

Abra o arquivo `main.ipynb` e execute as células sequencialmente.

## 🔬 Replicação do experimento

Esta seção apresenta as configurações e os procedimentos necessários para reproduzir os experimentos descritos neste projeto.

### 1. Carregamento da base

A base Digits é disponibilizada diretamente pelo Scikit-learn:

```python
from sklearn.datasets import load_digits

digits = load_digits()

X, y = digits.data, digits.target
```

A matriz de características possui 1.797 amostras e 64 atributos, enquanto o vetor de saída contém as respectivas classes dos dígitos.

### 2. Divisão dos dados

A divisão entre treinamento e teste utiliza a função `train_test_split`:

```python
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)
```

### 3. Configuração do classificador

O classificador utilizado em todos os experimentos é:

```python
from sklearn.neighbors import KNeighborsClassifier

clf = KNeighborsClassifier(n_neighbors=5)
```

### 4. Configuração da validação cruzada

Para selecionar os parâmetros das técnicas, são utilizadas cinco divisões:

```python
from sklearn.model_selection import cross_val_score

scores = cross_val_score(
    KNeighborsClassifier(n_neighbors=5),
    X_tr_temp,
    y_train,
    cv=5
)
```

A média das acurácias obtidas nas divisões é utilizada para comparar os parâmetros candidatos.

### 5. Reprodução dos experimentos

Os seguintes parâmetros foram identificados na execução registrada:

| Técnica | Parâmetro selecionado | Atributos mantidos |
|---|---:|---:|
| Variance Threshold | 0.0 | 61 |
| Informação Mútua | K = 50 | 50 |
| ANOVA F-Value | K = 50 | 50 |

Para reproduzir a seleção, devem ser mantidas as listas de parâmetros candidatos apresentadas na seção de metodologia.

### 6. Avaliação dos resultados

Após a seleção dos atributos, os dados de treinamento e teste são transformados utilizando o seletor correspondente.

Em seguida, o KNN é treinado e as previsões são realizadas sobre o conjunto de teste.

As métricas são calculadas utilizando:

```python
from sklearn.metrics import accuracy_score, f1_score

accuracy = accuracy_score(y_test, y_pred)

f1 = f1_score(
    y_test,
    y_pred,
    average="weighted"
)
```

### 7. Comparação final

Ao executar todas as células do notebook, será construída uma tabela comparativa contendo:

- Quantidade de atributos utilizados.
- Acurácia no conjunto de teste.
- F1-score ponderado.
- Tempo de treinamento.
- Tempo total de seleção e treinamento.

Para reproduzir os resultados apresentados, é importante manter a mesma semente aleatória, divisão dos dados, parâmetros dos classificadores e listas de candidatos.

**Observação metodológica:** na implementação atual, os seletores são ajustados sobre todo o conjunto de treinamento antes da validação cruzada utilizada para escolher os parâmetros. Isso permite que informações das divisões de validação participem previamente da seleção dos atributos, caracterizando vazamento de dados na etapa de validação cruzada. Para uma avaliação metodologicamente mais rigorosa, recomenda-se colocar a seleção de características e o KNN em um `Pipeline` e realizar a validação cruzada sobre esse pipeline. Essa alteração pode produzir resultados diferentes dos registrados neste notebook.

## 👨‍🎓 Discentes

- Marcos Antônio Gonçalves Barros Brito
- Mislayne Oliveira de Araújo
- Fabrício Liedson dos Santos Anjos

## 📚 Referências

- [Scikit-learn — Digits Dataset](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html)
- [Scikit-learn — Feature Selection](https://scikit-learn.org/stable/modules/feature_selection.html)
- [Scikit-learn — VarianceThreshold](https://scikit-learn.org/stable/modules/generated/sklearn.feature_selection.VarianceThreshold.html)
- [Scikit-learn — SelectKBest](https://scikit-learn.org/stable/modules/generated/sklearn.feature_selection.SelectKBest.html)
- [Scikit-learn — KNeighborsClassifier](https://scikit-learn.org/stable/modules/generated/sklearn.neighbors.KNeighborsClassifier.html)

## 📄 Considerações finais

O experimento demonstra que técnicas de seleção de características podem reduzir a dimensionalidade de conjuntos de dados sem necessariamente comprometer o desempenho preditivo dos classificadores.

A comparação entre Variance Threshold, Informação Mútua e ANOVA F-Value evidencia que diferentes critérios de seleção apresentam custos computacionais distintos, mesmo quando alcançam resultados equivalentes de classificação.

Dessa forma, a escolha de uma técnica de seleção deve considerar não apenas a quantidade de atributos eliminados, mas também o desempenho do modelo e o custo computacional introduzido pelo processo.
