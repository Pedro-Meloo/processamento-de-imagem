# Classificação de Defeitos em Superfícies de Aço com EfficientNetB0 (Fine-Tuning)

Projeto Final da disciplina de Processamento de Imagens (2026/2).

## Equipe

- Pedro Henrique Silva Melo (RA 2648059)
- Danilo AUGUSTO Martins Frazon (RA 2649276)

## Descrição da abordagem

Foi utilizada a **abordagem 2 (CNN pré-treinada com fine-tuning)**.

- **Modelo:** EfficientNetB0 pré-treinada na ImageNet (Keras/TensorFlow).
- **Tarefa:** classificar imagens de defeitos em chapas de aço laminadas a quente em 6 classes: `crazing`, `inclusion`, `patches`, `pitted_surface`, `rolled-in_scale` e `scratches` (inspeção de qualidade).
- **Divisão dos dados:** 70% treino / 15% validação / 15% teste, estratificada por classe (seed 42).
- **Adaptações ao modelo original (fine-tuning):**
  - remoção da camada de classificação original (`include_top=False`);
  - adição de data augmentation, `GlobalAveragePooling2D`, `BatchNormalization`, `Dropout (0.3)`, `Dense(256, ReLU, L2=1e-4)`, `Dropout (0.3)` e `Dense(6, softmax)`;
  - **Fase 1:** base congelada, treino só da nova cabeça (Adam, lr = 1e-3, até 15 épocas);
  - **Fase 2:** descongelamento das últimas 40 camadas da base (BatchNorm mantidas congeladas), Adam com lr = 1e-5, até 25 épocas;
  - `EarlyStopping` e `ReduceLROnPlateau` monitorando a loss de validação.
- **Métricas:** matriz de confusão, precisão, recall, F1-score e acurácia, calculadas no conjunto de teste.
- **Bibliotecas:** TensorFlow/Keras, scikit-learn, NumPy, Matplotlib, Seaborn, kagglehub.

## Resultados

| Métrica (conjunto de teste) | Valor |
|---|---|
| **Acurácia** | **99,63%** (269 de 270 imagens corretas) |
| Precisão (macro) | 0,9964 |
| Recall (macro) | 0,9963 |
| F1-score (macro) | 0,9963 |

Conjunto de teste: 270 imagens (45 por classe). Houve apenas 1 erro: uma imagem de `inclusion` classificada como `scratches`. As demais 5 classes tiveram precisão, recall e F1 de 1,00 (`inclusion` com recall de 0,9778 e `scratches` com precisão de 0,9783).

A matriz de confusão e o relatório por classe estão no notebook.

## Links

- **Repositório (código e vídeo):** https://github.com/Pedro-Meloo/processamento-de-imagem
- **Vídeo de apresentação (até 5 min):** https://youtu.be/8Na-JO60Fow
- **Dataset (NEU Surface Defect Database, Kaggle):** https://www.kaggle.com/datasets/kaustubhdikshit/neu-surface-defect-database

## Instruções de uso

1. Abra `projeto_final_classificacao_neu.ipynb` no Google Colab (File > Upload notebook, ou "Open in Colab" pelo GitHub).
2. Ative a GPU: *Ambiente de execução > Alterar tipo de ambiente de execução > GPU*.
3. Execute todas as células (*Ambiente de execução > Executar tudo*). O dataset é baixado automaticamente do Kaggle pelo `kagglehub`, sem precisar de credenciais, e não está incluído no repositório.
4. Ao final, o notebook mostra as métricas e salva `matriz_confusao.png`, `curvas_treino.png` e `resultados.json`.
