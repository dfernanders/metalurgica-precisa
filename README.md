# Metalúrgica Precisa — Previsão de Defeitos com Machine Learning

Trabalho final da disciplina **Advanced Machine Learning (FGV)**.

O projeto usa leituras de sensores da linha de produção para prever quais peças sairão defeituosas. Com isso, a fábrica pode trocar a política atual de **inspecionar 100% da produção** por uma inspeção direcionada pelo risco estimado de cada peça.

## Resultado principal

| Política (conjunto de teste) | Custo | Peças despachadas sem inspeção | Defeituosas que escapam |
|---|---:|---:|---:|
| Inspecionar tudo (política atual) | 5.073 | 0,0% | 0,00% |
| Regra manual de 3 condições | 1.902 | 52,4% | 2,84% |
| **XGBoost (modelo escolhido)** | **1.318** | **56,9%** | **1,93%** |

O modelo **reduz o custo em cerca de 74%** em relação à política atual e **supera a regra manual** nos dois critérios ao mesmo tempo: despacha mais peças e deixa escapar menos defeituosas.

**Custo adotado:** peça defeituosa despachada (falso negativo) = 10; inspeção desnecessária (falso positivo) = 1.

## Principais achados

- **O protótipo da empresa não falhou por falta de dados.** Uma regressão logística sobre os valores brutos tem AUC de 0,50, equivalente a cara ou coroa. Isso acontece porque pressão e folga funcionam por **janela de tolerância**: o defeito aparece quando a leitura se afasta do centro, para cima ou para baixo, e um coeficiente linear não capta isso. Medida como distância ao centro, cada uma dessas variáveis já chega a AUC de ~0,75.
- **A temperatura importa, mas só em conjunto.** Sozinha, ela não tem sinal nenhum. Na faixa de fronteira, porém, inverte o efeito da combinação pressão × folga. Por ser uma interação de **três variáveis**, ela é invisível para análises de uma ou duas variáveis por vez e para a logística com termos quadráticos (AUC 0,922). Os modelos de árvore conseguem capturá-la (AUC 0,983).
- **As falhas de leitura não carregam informação sobre defeito.** Encontrei pressão zerada, folga negativa, vibração travada em 2,24 kHz e umidade ausente (que ocorre só no 3º turno). Nenhum desses casos se relaciona com o defeito, e a importância por permutação dessas variáveis é ≈ 0.
- **Os erros do modelo se concentram na fronteira da janela de tolerância**, onde um inspetor humano também hesitaria. Fora dela, o modelo praticamente não erra.

## Comparação de modelos (teste, 7.505 peças)

| Modelo | AUC teste | IC 95% (bootstrap) |
|---|---:|---|
| **XGBoost** | **0,9834** | [0,9811 ; 0,9854] |
| Random Forest | 0,9830 | [0,9807 ; 0,9851] |
| Árvore de decisão (profundidade 8) | 0,9387 | [0,9323 ; 0,9453] |
| Logística quadrática | 0,9222 | [0,9160 ; 0,9279] |
| Logística crua (protótipo) | 0,4956 | [0,4809 ; 0,5106] |

XGBoost e Random Forest ficaram em empate técnico (diferença pareada de +0,0004, IC inclui zero). O XGBoost foi escolhido por ter o menor tempo de ajuste.

## Metodologia

1. **Diagnóstico dos dados:** 30.000 peças, 730 dias, 6 máquinas, 3 turnos e 8 sensores. Investiguei leituras inválidas, o mecanismo da falta de umidade e um possível efeito de lote (não encontrado).
2. **Split temporal:** treino nos dias 1–547 (75%) e teste nos dias 548–730 (25%). Isso simula o uso real, em que o modelo é treinado no passado e aplicado no futuro.
3. **Validação cruzada estratificada (5 folds)** no treino, usada para todas as escolhas: pré-processamento, modelo, hiperparâmetros e limiar. O conjunto de teste só foi usado na avaliação final.
4. **Pipelines do scikit-learn:** imputação pela mediana, padronização e one-hot. Há uma variante com termos polinomiais de grau 2 para a logística.
5. **Limiar de decisão** escolhido para minimizar o custo esperado sobre probabilidades fora da amostra, em vez de usar o limiar padrão de 0,50.
6. **Avaliação:** AUC com bootstrap pareado (2.000 reamostragens), curva de custo, matriz de confusão, análise de erros por faixa, máquina e turno, e importância por permutação.

## Estrutura do repositório

```
├── Met_Precisa_Diego_F.ipynb                  # notebook com toda a análise
├── Relatorio_Metalurgica_Precisa_Diego_F.pdf  # relatório para a diretoria
├── Apendice_A_Diego_F.pdf                     # apêndice técnico
└── DS/
    └── D_sensores.parquet                     # base de dados dos sensores
```

## Como executar

```bash
pip install pandas numpy scikit-learn xgboost matplotlib pyarrow jupyter
```

No notebook, ajuste a variável `CAMINHO` (2ª célula) para o local do arquivo de dados, por exemplo:

```python
CAMINHO = "DS/D_sensores.parquet"
```

## Autor

Diego F. Reis
