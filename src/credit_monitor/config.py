"""Parâmetros do projeto em um único lugar."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW_FILE = ROOT / "data" / "raw" / "default_of_credit_card_clients.xls"
MLFLOW_EXPERIMENT = "credit-scoring-monitoring"
MODEL_NAME = "credit-scoring-baseline"

DATA_URL = "https://archive.ics.uci.edu/static/public/350/default+of+credit+card+clients.zip"

SEED = 42
TARGET = "DEFAULT"
ID_COLUMN = "CLIENT_KEY"

# Usados só na auditoria de vieses. Nunca entram no modelo.
AUDIT_COLUMNS = ["SEX", "EDUCATION", "MARRIAGE", "AGE"]

PAY_COLUMNS = ["PAY_1", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]
BILL_COLUMNS = [f"BILL_AMT{i}" for i in range(1, 7)]
PAID_COLUMNS = [f"PAY_AMT{i}" for i in range(1, 7)]
FEATURES = ["LIMIT_BAL", *PAY_COLUMNS, *BILL_COLUMNS, *PAID_COLUMNS]

# Premissa de negócio ilustrativa: aprovar um mau pagador custa 3 vezes o que se
# perde ao recusar um bom. O corte ótimo é custo_FP / (custo_FP + custo_FN).
COST_FALSE_NEGATIVE = 3.0
COST_FALSE_POSITIVE = 1.0
DECISION_THRESHOLD = COST_FALSE_POSITIVE / (COST_FALSE_POSITIVE + COST_FALSE_NEGATIVE)

# Faixas de PSI: até 0,10 estável; de 0,10 a 0,25 atenção; a partir de 0,25 drift.
PSI_WARNING = 0.10
PSI_DRIFT = 0.25
KS_ALPHA = 0.05
# Fração de colunas em drift que põe o dataset inteiro em drift no relatório do Evidently.
# O padrão, 50%, ignoraria um choque concentrado nas variáveis que mais pesam no modelo.
DATASET_DRIFT_SHARE = 0.1

# Intensidade do choque econômico em cada lote mensal simulado (0 = sem choque).
BATCH_INTENSITIES = [0.0, 0.0, 0.25, 0.5, 0.75, 1.0]

# Limites de saúde. O primeiro valor gera ALERTA e o segundo, CRÍTICO.
AUC_DROP_LIMITS = (0.03, 0.05)
SCORE_PSI_LIMITS = (PSI_WARNING, PSI_DRIFT)
APPROVAL_CHANGE_LIMITS = (0.05, 0.10)
# "Regra dos quatro quintos": razão mínima entre as taxas de aprovação dos grupos.
DISPARATE_IMPACT_LIMITS = (0.90, 0.80)
LATENCY_LIMITS_MS = (500.0, 2_000.0)  # escoragem do lote inteiro
MEMORY_LIMITS_MB = (1_500.0, 3_000.0)
