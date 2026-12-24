# Roteiro do vídeo (método STAR, até 5 minutos)

As falas somam cerca de 3 minutos em ritmo normal. O resto do tempo é para navegar pelas telas. Antes de gravar, rode `python -m credit_monitor` e deixe abertos o painel, o relatório do Evidently do mês 6, o MLflow e o README no GitHub.

## Situation (0:00 a 0:40)

**Na tela:** topo do README.

> Uma fintech usa um modelo de machine learning para decidir quem recebe crédito. A economia mudou, e o modelo continua respondendo como se nada tivesse acontecido. Ele não trava e não dá erro. Só passa a aprovar as pessoas erradas. Isso é degradação silenciosa, e quando aparece no balanço, o prejuízo já aconteceu.

## Task (0:40 a 1:10)

**Na tela:** tabela "O que é gerado", no README.

> A tarefa era construir a camada de confiabilidade em volta desse modelo. Ela precisa fazer três coisas: impedir que dados ruins cheguem ao modelo, detectar quando os dados ou o comportamento dos clientes mudam, e garantir que tudo respeite a LGPD.

## Action (1:10 a 2:50)

**Na tela:** `contract.py` e depois `violacoes_do_contrato.csv`.

> Usei um dataset público com 30 mil clientes de cartão de crédito. O contrato de dados foi feito com Pandera e verifica nulos, duplicatas, idade, limite e estrutura. Para testar, criei um lote com erros de propósito. O contrato bloqueou o lote inteiro, e nenhuma predição foi feita.

**Na tela:** `simulate.py`.

> Depois simulei seis meses de produção. A partir do terceiro, os clientes atrasam mais, o banco corta limites e os pagamentos caem. Isso é data drift. Também simulei concept drift: bons pagadores que passam a não pagar, sem nenhuma mudança nos dados de entrada.

**Na tela:** MLflow, com a lista de execuções.

> Cada lote é comparado com a referência pelo Evidently, com PSI e Kolmogorov-Smirnov. Os resultados vão para o MLflow, os logs saem em JSON e um painel reúne tudo.

**Na tela:** seção de LGPD do README.

> Na governança, o identificador do cliente é pseudonimizado. Sexo, idade, escolaridade e estado civil ficam fora do modelo e servem só para auditar vieses. A base legal é a proteção do crédito.

## Result (2:50 a 4:30)

**Na tela:** relatório do Evidently do mês 6.

> No mês 6, o Evidently aponta drift no limite de crédito e no atraso, que são justamente as variáveis que alterei.

**Na tela:** painel, gráficos de AUC e de alertas.

> O AUC caiu de 0,78 para 0,60. Entre os clientes aprovados, a inadimplência foi de 12% para 30%. O alerta crítico disparou já no terceiro mês.

**Na tela:** gráfico "O que causou a perda de AUC".

> Aqui está a principal lição. O limite de crédito teve o maior drift de todos e quase não afetou o modelo. O maior dano veio do concept drift, que não aparece em nenhum teste sobre os dados de entrada. Por isso, monitorar só as entradas não basta: é preciso acompanhar também o desempenho, assim que os resultados reais chegam.

> Também aprendi que retirar os atributos pessoais reduz o viés, mas não elimina. Por isso, a auditoria roda em todos os lotes e a proposta inclui revisão humana.

## Fechamento (4:30 a 4:45)

**Na tela:** endereço do repositório.

> O código, os relatórios e a documentação estão no repositório. Obrigado.
