# Monitoramento de um modelo de credit scoring

Uma fintech tem um modelo de crédito em produção. A economia mudou, e a diretoria suspeita que ele está errando sem ninguém perceber. Este projeto constrói a camada que responde a essa suspeita: barra dados ruins, detecta mudanças nos dados e no comportamento dos clientes, gera alertas e documenta as regras de privacidade.

Tech Challenge da Fase 4 (Model Monitoring and Security) da pós em Machine Learning Engineering da FIAP.

**Vídeo (método STAR):** _link a incluir após a gravação_

![Painel de monitoramento](docs/img/painel.png)

## O que aconteceu na simulação

- **O modelo perdeu poder de separação.** O AUC caiu de 0,782 na referência para 0,600 no mês 6.
- **O prejuízo apareceu entre os aprovados.** A inadimplência desse grupo foi de 11,6% para 30,2%.
- **O lote com erros não chegou ao modelo.** O contrato bloqueou 2.037 registros, dos quais 234 tinham algum problema, e nenhuma predição foi feita.
- **O maior PSI não era o maior problema.** O limite de crédito teve o PSI mais alto (0,91) e quase não afetou o AUC. O estrago veio da mudança no comportamento dos clientes, que o PSI não enxerga.

O drift é simulado. Os números medem a resposta do monitoramento a um choque conhecido e não preveem inadimplência real.

## Como executar

Requer Python 3.11 ou mais recente.

```bash
python -m venv .venv
source .venv/bin/activate        # no Windows: .venv\Scripts\activate
pip install -e ".[dev]"
python -m credit_monitor         # baixa os dados e gera tudo, em cerca de 1 minuto
pytest                           # testes
```

Para abrir o rastreamento no MLflow:

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

## O que é gerado

| Arquivo | Conteúdo |
|---|---|
| [`reports/painel.html`](reports/painel.html) | Painel de saúde: lotes, AUC, PSI, alertas, tarefas e infraestrutura |
| [`reports/evidently_mes_6.html`](reports/evidently_mes_6.html) | Relatório do Evidently no mês com mais drift |
| [`reports/evidently_mes_1.html`](reports/evidently_mes_1.html) | O mesmo relatório em um mês estável, para comparação |
| [`reports/drift_mes_6.csv`](reports/drift_mes_6.csv) | PSI, KS e situação de cada variável |
| [`reports/violacoes_do_contrato.csv`](reports/violacoes_do_contrato.csv) | Regras violadas pelo lote corrompido |
| [`reports/analise_causal.csv`](reports/analise_causal.csv) | Efeito de cada intervenção no desempenho |
| [`reports/vieses_por_grupo.csv`](reports/vieses_por_grupo.csv) | Taxas de aprovação por grupo |

O GitHub mostra o código dos arquivos HTML. Para ver as páginas, baixe o arquivo e abra no navegador.

## Dados

O dataset é o [Default of Credit Card Clients](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients), da UCI: 30.000 clientes de cartão de crédito em Taiwan, em 2005, com a indicação de quem deixou de pagar no mês seguinte. A licença é CC BY 4.0. A planilha não fica no repositório; o pipeline baixa a original.

A limpeza remove 35 registros repetidos e reúne em "outros" os códigos de escolaridade e estado civil que a UCI não documenta.

| Conjunto | Clientes | Uso |
|---|---|---|
| Referência | 17.979 (60%) | Treino do modelo e base de comparação do drift |
| Produção | 11.986 (40%) | Seis lotes mensais que o modelo nunca viu |

A linha de base usa validação cruzada em 5 partes. Se o modelo escorasse os mesmos dados do treino, a referência pareceria melhor do que é e todo lote pareceria degradado.

O modelo é um `HistGradientBoostingClassifier` do scikit-learn. Um pedido é recusado quando a probabilidade de inadimplência chega a 25%. Esse corte vem de uma premissa ilustrativa: aprovar um mau pagador custa três vezes o que se perde ao recusar um bom.

## Etapa 1: contrato de dados

O contrato está em [`contract.py`](src/credit_monitor/contract.py) e usa Pandera. Ele roda antes do treino e antes de cada lote. Uma única violação bloqueia o lote inteiro.

| Regra | O que verifica |
|---|---|
| Sem nulos | Todas as colunas são obrigatórias, inclusive o limite de crédito |
| Sem duplicatas | Cada cliente aparece uma vez por lote |
| Idade | De 18 a 100 anos |
| Limite de crédito | Maior que zero e até 5 milhões |
| Atraso | De -2 a 9 meses, a escala do dataset |
| Pagamentos | Nunca negativos |
| Categorias | Só os códigos documentados |
| Estrutura | Tipos exatos, sem coluna a mais nem a menos |

O dataset não tem renda. O limite de crédito é a variável mais próxima e recebe as regras que valeriam para ela.

Para demonstrar o bloqueio, [`simulate.py`](src/credit_monitor/simulate.py) insere seis tipos de erro em um lote. O registro mostra a coluna, a regra e a contagem, sem expor valores de clientes.

## Etapa 2: simulação e detecção de drift

Os dois primeiros meses não têm alteração. Do mês 3 ao 6, o choque cresce de 25% a 100%.

| Tipo | O que muda na simulação, na intensidade máxima |
|---|---|
| Data drift | 45% dos clientes atrasam mais um ou dois meses (`PAY_1`); o limite cai até 50% (`LIMIT_BAL`); o último pagamento cai até 60% (`PAY_AMT1`) |
| Concept drift | 20% dos bons pagadores sem atraso ficam inadimplentes, sem nenhuma mudança nas variáveis de entrada |

`PAY_1` e `LIMIT_BAL` são as duas variáveis mais importantes do modelo, segundo a [importância por permutação](reports/importancia.csv).

O Evidently calcula dois testes por variável:

- **PSI** mede o tamanho da mudança. Até 0,10 é estável, de 0,10 a 0,25 pede atenção e a partir de 0,25 é drift.
- **Kolmogorov-Smirnov** testa se as distribuições diferem, com correção de Bonferroni. Se ele acusa diferença e o PSI está baixo, a variável fica em atenção.

Resultado no mês 6:

| Variável | PSI | KS significativo | Situação |
|---|---|---|---|
| `LIMIT_BAL` | 0,910 | sim | drift |
| `PAY_1` | 0,525 | sim | drift |
| `PAY_AMT1` | 0,033 | sim | atenção |
| Outras 16 | até 0,020 | não | estável |

O monitor apontou as três variáveis alteradas e nenhuma outra. O caso de `PAY_AMT1` mostra por que há dois testes: quase todos os valores caem na mesma faixa do histograma, e o PSI sozinho deixaria passar um corte de até 60%.

![Relatório do Evidently no mês 6](docs/img/evidently_mes_6.png)

## Etapa 3: observabilidade

- **Logs:** cada tarefa grava uma linha JSON em `logs/pipeline.jsonl`, com nível, duração, volume e erro. Um `trace_id` liga todos os eventos da execução.
- **MLflow:** guarda parâmetros, métricas e versão do modelo, além de uma execução por lote com o PSI de cada variável. O lote bloqueado aparece como falha.
- **Painel:** reúne pipeline, modelo e infraestrutura em um arquivo HTML.

![Execuções no MLflow](docs/img/mlflow.png)

### Métricas de saúde

| Métrica | Por que importa | Alerta | Crítico |
|---|---|---|---|
| Contrato de dados | Dado inválido gera decisão inválida | – | qualquer violação |
| Queda de AUC | Mede a perda de capacidade do modelo | 0,03 | 0,05 |
| PSI do score | Percebe mudanças antes de o rótulo chegar | 0,10 | 0,25 |
| Variáveis com drift | Mostra onde investigar | em atenção | em drift |
| Variação da aprovação | Traduz o drift em impacto no negócio | 5 p.p. | 10 p.p. |
| Razão de aprovação entre grupos | Aponta possível viés | abaixo de 0,90 | abaixo de 0,80 |
| Latência da escoragem | Indica problema de infraestrutura | 500 ms | 2 s |
| Memória do processo | Indica problema de infraestrutura | 1,5 GB | 3 GB |

Status das tarefas e volume de linhas também ficam nos logs e no painel.

O mês 2 gerou dois alertas sem nenhuma alteração nos dados. Com cerca de 2.000 clientes por lote, o AUC oscila só pela amostra. Por isso, "alerta" pede acompanhamento e só "crítico" pede ação.

### Resposta a um alerta crítico

1. **Contrato violado:** o lote não é escorado. O responsável pela fonte corrige e reenvia.
2. **Drift sem queda de desempenho:** investigar a origem e acompanhar o próximo lote.
3. **Queda de desempenho:** enviar os pedidos perto do corte para análise humana, retreinar com dados recentes e comparar os dois modelos, inclusive por grupo, antes de trocar.

No mundo real, a inadimplência só é conhecida semanas depois. Até lá, os sinais disponíveis são o contrato, o PSI das variáveis e o PSI do score.

## Etapa 4: governança e LGPD

Este plano foi escrito como se a fintech operasse no Brasil. É um exercício acadêmico e precisaria de revisão jurídica antes de um uso real.

### Tratamento dos dados pessoais

O dataset não traz nome, documento nem contato. Ainda assim, cada linha descreve uma pessoa, e o projeto trata tudo como dado pessoal.

| Dado | Classificação | Tratamento |
|---|---|---|
| Identificador do cliente | Pessoal | Substituído por um HMAC-SHA256 com chave secreta |
| Limite, faturas, pagamentos e atrasos | Pessoal, financeiro | Únicas entradas do modelo |
| Sexo, idade, escolaridade e estado civil | Pessoal, com risco de discriminação | Fora do modelo; usados só na auditoria de vieses |

Nenhuma dessas colunas está na lista de dados sensíveis da LGPD ([art. 5º, II](https://planalto.gov.br/ccivil_03/_ato2015-2018/2018/lei/L13709compilado.htm)), que abrange origem racial, religião, saúde e biometria, entre outros. O projeto adota o mesmo cuidado, porque os atributos pessoais permitem discriminar.

O HMAC é pseudonimização, não anonimização: quem tem a chave refaz a ligação, e a LGPD continua valendo. A chave vem da variável `CREDIT_MONITOR_HMAC_KEY`. O valor padrão serve só para demonstração.

Outras medidas de privacidade desde a concepção:

- Logs, painel e alertas têm apenas contagens e métricas.
- O contrato rejeita qualquer coluna não prevista, como um CPF enviado por engano.
- A auditoria ignora grupos com menos de 100 pessoas, para reduzir o risco de reidentificação.
- A planilha original, o modelo e os logs não vão para o repositório.

### Base legal

A base principal é a **proteção do crédito** (LGPD, art. 7º, X). A análise de um pedido feito pelo próprio cliente também se apoia nos **procedimentos preliminares a um contrato** (art. 7º, V).

O consentimento não é a base adequada, porque o cliente não teria escolha real: sem a análise, não há crédito. A [Súmula 550 do STJ](https://scon.stj.jus.br/SCON/sumstj/toc.jsp?sumula=550.num.) dispensa o consentimento no credit scoring e garante ao consumidor o direito a esclarecimentos.

### Direitos do cliente

- **Revisão:** quem for recusado por decisão automatizada pode pedir revisão (LGPD, art. 20). O projeto propõe que ela seja feita por uma pessoa.
- **Explicação:** a empresa deve informar os critérios da decisão. As variáveis usadas e o corte estão documentados aqui.
- **Correção:** um dado contestado deve ser corrigido, e o pedido, reavaliado.

### Plano de retenção

| Dado | Prazo proposto | Motivo |
|---|---|---|
| Lote bruto recebido | 90 dias | Permite corrigir e reprocessar |
| Lote bloqueado | 30 dias | Permite investigar o erro |
| Dados e decisões de crédito | 5 anos após o fim da relação | Defesa em eventuais processos |
| Registros de atraso | Até 5 anos | Limite para informação negativa em cadastros (CDC, art. 43, § 1º) |
| Histórico de bons pagamentos | Até 15 anos | Limite da [Lei do Cadastro Positivo](https://planalto.gov.br/ccivil_03/_ato2011-2014/2011/lei/l12414.htm), art. 14 |
| Logs e métricas agregadas | 2 anos | Auditoria do modelo, sem dados pessoais |
| Versões do modelo | Enquanto houver decisões guardadas | Permite explicar decisões antigas |

Ao fim do prazo, os dados são eliminados ou anonimizados (LGPD, arts. 15 e 16). Destruir a chave do HMAC ajuda, mas não basta, porque o histórico financeiro ainda pode identificar alguém.

### Mitigação de vieses

**O que foi feito.** Sexo, idade, escolaridade e estado civil ficaram fora do modelo. A Lei do Cadastro Positivo também proíbe usar o sexo na composição da nota de crédito (art. 7º-A, I). O teste compara os dois modelos pela razão entre a menor e a maior taxa de aprovação dos grupos, em que 1 é igualdade:

| Modelo | AUC | Idade | Escolaridade | Estado civil | Sexo |
|---|---|---|---|---|---|
| Sem atributos pessoais (adotado) | 0,782 | 0,866 | 0,770 | 0,885 | 0,958 |
| Com atributos pessoais | 0,783 | 0,857 | 0,705 | 0,866 | 0,941 |

Retirar os atributos aproximou os grupos em todos os casos e quase não custou desempenho.

**O que continua em aberto.** A escolaridade segue abaixo de 0,80, o limite crítico do projeto. O grupo "outros" puxa o resultado: tem 285 clientes, inadimplência de 6,3% e aprovação de 86,7%. Sem ele, a razão sobe para 0,89.

Entre os bons pagadores, os jovens de 18 a 25 anos são aprovados em 76,1% dos casos, contra 83,1% na faixa de 26 a 40. Excluir a idade não resolve, porque limite e histórico carregam parte dessa informação. A razão entre grupos é verificada em todo lote, e a revisão humana é a proteção para casos individuais.

### Análise causal

O PSI mostra que uma variável mudou, mas não que ela causou a queda do modelo. Em dados reais, crise, corte de limite e atraso acontecem juntos, e a correlação não separa um do outro:

```mermaid
graph LR
  C[Crise econômica] --> R[Perda de renda]
  C --> P[Banco corta limites]
  R --> A[Atrasos e pagamentos menores]
  R --> Y[Inadimplência]
  A --> M[Score do modelo]
  P --> M
  M --> D[Decisão de crédito]
```

Na simulação, a causa é conhecida, porque o choque é aplicado por nós. Cada cenário altera um fator nas mesmas 11.986 linhas. A diferença para o cenário sem intervenção é o efeito daquele fator:

| Intervenção | AUC | Efeito no AUC | Inadimplência dos aprovados |
|---|---|---|---|
| Nenhuma | 0,777 | – | 12,3% |
| Só `PAY_1` | 0,715 | -0,062 | 12,2% |
| Só `LIMIT_BAL` | 0,773 | -0,003 | 12,2% |
| Só `PAY_AMT1` | 0,777 | +0,001 | 12,2% |
| Data drift, as três juntas | 0,710 | -0,067 | 11,9% |
| Concept drift | 0,636 | -0,141 | 29,3% |
| Data drift e concept drift | 0,607 | -0,169 | 29,2% |

Três conclusões:

1. **O tamanho do drift não indica o tamanho do dano.** `LIMIT_BAL` tem o maior PSI e efeito quase nulo.
2. **Os dois tipos de drift prejudicam de formas diferentes.** O data drift faz o modelo recusar mais clientes. O concept drift faz o modelo aprovar quem não vai pagar.
3. **Monitorar só as entradas não basta.** O concept drift não altera nenhuma variável, logo só aparece quando os rótulos chegam. No mês 3, o PSI do score ainda era 0,025 e o AUC já estava em nível crítico.

O corte de limite também pede cuidado na leitura. O banco reduz o limite de quem já considera arriscado, então limite baixo e inadimplência andam juntos sem que um cause o outro.

## Limitações

- O choque é artificial, e a simulação não reproduz uma crise real.
- Os dados são de Taiwan, em 2005, e não representam clientes brasileiros.
- Só há clientes que já tinham cartão. Pedidos recusados não aparecem, e o modelo não aprende com eles.
- Os limites de alerta são pontos de partida e devem ser calibrados com o histórico da operação.

## Organização do código

| Módulo | Função |
|---|---|
| [`data.py`](src/credit_monitor/data.py) | Download, limpeza, pseudonimização e divisão |
| [`contract.py`](src/credit_monitor/contract.py) | Contrato de dados |
| [`model.py`](src/credit_monitor/model.py) | Treino, escoragem e desempenho |
| [`simulate.py`](src/credit_monitor/simulate.py) | Data drift, concept drift e lote corrompido |
| [`drift.py`](src/credit_monitor/drift.py) | Comparação com o Evidently |
| [`observability.py`](src/credit_monitor/observability.py) | Logs, limites e alertas |
| [`fairness.py`](src/credit_monitor/fairness.py) | Auditoria de vieses |
| [`causal.py`](src/credit_monitor/causal.py) | Análise causal |
| [`dashboard.py`](src/credit_monitor/dashboard.py) | Painel HTML |
| [`pipeline.py`](src/credit_monitor/pipeline.py) | Execução de ponta a ponta |

Dataset: Yeh, I. (2009). *Default of Credit Card Clients*. UCI Machine Learning Repository. https://doi.org/10.24432/C55S3H
