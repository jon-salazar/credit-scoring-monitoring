"""Painel de monitoramento em um único HTML, sem servidor nem dependências externas."""

from html import escape
from pathlib import Path

from . import config
from .causal import PURE_SHIFT
from .simulate import SHOCKED_COLUMNS

ICONS = {"OK": "✓", "ALERTA": "!", "CRÍTICO": "✕"}
CLASSES = {"OK": "good", "ALERTA": "warning", "CRÍTICO": "critical"}
WIDTH, HEIGHT = 520, 240
LEFT, RIGHT, TOP, BOTTOM = 48, 96, 14, 28

STYLE = """
:root{color-scheme:light;--bg:#f6f6f5;--surface:#fff;--ink:#191919;--ink2:#666;--grid:#e6e6e4;
--s1:#257de0;--s2:#f47230;--s3:#00b894;--good:#0aac23;--warning:#fbb315;--critical:#dc3c3d}
@media(prefers-color-scheme:dark){:root{color-scheme:dark;--bg:#101010;--surface:#191919;
--ink:#efefef;--ink2:#9c9c9c;--grid:#333;--s1:#338ced;--s2:#e76624;--s3:#00a888}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);
font:15px/1.5 system-ui,sans-serif}main{max-width:1160px;margin:auto;padding:28px 20px}
h1{font-size:24px;margin:0 0 4px}
h2{font-size:16px;margin:0 0 2px}p{margin:0 0 12px;color:var(--ink2)}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,480px),1fr));gap:16px}
section{background:var(--surface);border-radius:10px;padding:18px;min-width:0}
.wide{grid-column:1/-1}.scroll{overflow-x:auto}
table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}
th,td{text-align:left;padding:7px 10px;border-bottom:1px solid var(--grid)}
th{color:var(--ink2);font-weight:500;font-size:13px}td.n,th.n{text-align:right}
.status{display:inline-flex;gap:6px;align-items:center;white-space:nowrap}
.status i{font-style:normal;font-weight:700;font-size:11px;width:17px;height:17px;line-height:17px;
text-align:center;border-radius:50%;color:#fff}.good i{background:var(--good)}
.warning i{background:var(--warning);color:#191919}.critical i{background:var(--critical)}
svg{width:100%;height:auto;display:block}svg text{fill:var(--ink2);font-size:12px}
.legend{display:flex;gap:16px;flex-wrap:wrap;font-size:13px;color:var(--ink2);margin-bottom:6px}
.legend b{display:inline-block;width:14px;height:3px;vertical-align:middle;margin-right:6px}
#tip{position:fixed;pointer-events:none;background:var(--ink);color:var(--bg);padding:6px 9px;
border-radius:6px;font-size:13px;white-space:pre;display:none;z-index:2}
"""

SCRIPT = """
const tip=document.getElementById('tip');
document.querySelectorAll('[data-tip]').forEach(el=>{
 const show=(x,y)=>{tip.textContent=el.dataset.tip;tip.style.display='block';
  tip.style.left=Math.min(x+12,innerWidth-tip.offsetWidth-8)+'px';tip.style.top=(y+14)+'px'};
 el.addEventListener('mousemove',e=>show(e.clientX,e.clientY));
 el.addEventListener('mouseleave',()=>tip.style.display='none');
 el.addEventListener('focus',()=>{const r=el.getBoundingClientRect();show(r.x,r.y)});
 el.addEventListener('blur',()=>tip.style.display='none');
});
"""


def _number(value: float, digits: int = 3) -> str:
    return f"{value:.{digits}f}".replace(".", ",")


def _percent(value: float) -> str:
    return _number(value * 100, 1) + "%"


def _status(level: str) -> str:
    return f'<span class="status {CLASSES[level]}"><i>{ICONS[level]}</i>{level}</span>'


def _line_chart(labels, series, low, high, formatter, threshold=None) -> str:
    """Gráfico de linhas. `series` é uma lista de (nome, valores), na ordem das cores."""
    plot_width, plot_height = WIDTH - LEFT - RIGHT, HEIGHT - TOP - BOTTOM

    def x(i):
        return LEFT + plot_width * i / (len(labels) - 1)

    def y(value):
        return TOP + plot_height * (1 - (value - low) / (high - low))

    parts = [f'<svg viewBox="0 0 {WIDTH} {HEIGHT}" role="img">']
    for step in range(5):
        tick = low + (high - low) * step / 4
        parts.append(
            f'<line x1="{LEFT}" x2="{WIDTH - RIGHT}" y1="{y(tick):.1f}" y2="{y(tick):.1f}" '
            f'stroke="var(--grid)"/><text x="{LEFT - 7}" y="{y(tick) + 4:.1f}" '
            f'text-anchor="end">{formatter(tick)}</text>'
        )
    if threshold:
        value, name = threshold
        parts.append(
            f'<line x1="{LEFT}" x2="{WIDTH - RIGHT}" y1="{y(value):.1f}" y2="{y(value):.1f}" '
            f'stroke="var(--ink2)" stroke-dasharray="5 4"/>'
            f'<text x="{WIDTH - RIGHT + 10}" y="{y(value) + 4:.1f}">{escape(name)}</text>'
        )
    # Rótulos no fim das linhas, afastados para não se sobreporem.
    ends = sorted((y(values[-1]), i) for i, (_, values) in enumerate(series))
    label_y, previous = {}, -99.0
    for position, i in ends:
        previous = max(position, previous + 14)
        label_y[i] = previous
    for i, (name, values) in enumerate(series):
        color = f"var(--s{i + 1})"
        points = " ".join(f"{x(j):.1f},{y(v):.1f}" for j, v in enumerate(values))
        parts.append(f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="2"/>')
        parts.extend(
            f'<circle cx="{x(j):.1f}" cy="{y(v):.1f}" r="4" fill="{color}" '
            f'stroke="var(--surface)" stroke-width="2"/>'
            for j, v in enumerate(values)
        )
        parts.append(
            f'<text x="{WIDTH - RIGHT + 10}" y="{label_y[i] + 4:.1f}">{escape(name)}</text>'
        )
    for j, label in enumerate(labels):
        parts.append(
            f'<text x="{x(j):.1f}" y="{HEIGHT - 8}" text-anchor="middle">{escape(label)}</text>'
        )
        lines = [f"{name}: {formatter(values[j])}" for name, values in series]
        band = plot_width / (len(labels) - 1)
        parts.append(
            f'<rect x="{x(j) - band / 2:.1f}" y="{TOP}" width="{band:.1f}" '
            f'height="{plot_height}" fill="transparent" tabindex="0" '
            f'data-tip="{escape(chr(10).join([label, *lines]))}"/>'
        )
    return "".join(parts) + "</svg>"


def _legend(names) -> str:
    items = "".join(
        f'<span><b style="background:var(--s{i + 1})"></b>{escape(n)}</span>'
        for i, n in enumerate(names)
    )
    return f'<div class="legend">{items}</div>'


def _bars(rows) -> str:
    """Barras horizontais com a perda de AUC de cada intervenção."""
    row_height, start, end = 34, 190, 60
    height = row_height * len(rows) + 6
    largest = max(max(value for _, value in rows), 1e-9)
    parts = [f'<svg viewBox="0 0 {WIDTH} {height}" role="img">']
    for i, (name, value) in enumerate(rows):
        top = 3 + i * row_height
        width = max((WIDTH - start - end) * max(value, 0) / largest, 1)
        label = _number(value)
        parts.append(
            f'<text x="{start - 10}" y="{top + 19}" text-anchor="end">{escape(name)}</text>'
            f'<path d="M{start},{top + 5}h{max(width - 4, 0):.1f}q4,0 4,4v12q0,4 -4,4'
            f'h-{max(width - 4, 0):.1f}z" fill="var(--s1)" tabindex="0" '
            f'data-tip="{escape(name)}: perda de {label} no AUC"/>'
            f'<text x="{start + width + 8:.1f}" y="{top + 19}">{label}</text>'
        )
    return "".join(parts) + "</svg>"


def _table(headers, rows, numeric=()) -> str:
    def cell(tag, i, value):
        css = ' class="n"' if i in numeric else ""
        return f"<{tag}{css}>{value}</{tag}>"

    head = "".join(cell("th", i, h) for i, h in enumerate(headers))
    body = "".join(
        "<tr>" + "".join(cell("td", i, v) for i, v in enumerate(row)) + "</tr>" for row in rows
    )
    return f'<div class="scroll"><table><tr>{head}</tr>{body}</table></div>'


def _batches_table(result) -> str:
    rows = []
    for item in [*result["meses"], result["bloqueado"]]:
        metrics = item.get("metricas")
        rows.append(
            [
                item["lote"],
                _status(item["status"]),
                item["situacao"].capitalize(),
                f"{item['linhas_recebidas']:,}".replace(",", "."),
                f"{item['linhas_escoradas']:,}".replace(",", "."),
                item["linhas_invalidas"],
                _number(metrics["auc"]) if metrics else "–",
                _number(metrics["psi_score"]) if metrics else "–",
                _percent(metrics["taxa_aprovacao"]) if metrics else "–",
                _percent(metrics["inadimplencia_aprovados"]) if metrics else "–",
                len(item["alertas"]),
            ]
        )
    headers = ["Lote", "Saúde", "Execução", "Recebidas", "Escoradas", "Inválidas", "AUC"]
    headers += ["PSI do score", "Aprovação", "Inadimplência dos aprovados", "Alertas"]
    return _table(headers, rows, numeric=range(3, 11))


def _alerts_table(result) -> str:
    names = {
        "queda_auc": "Queda de AUC",
        "psi_score": "PSI do score",
        "variacao_aprovacao": "Variação da taxa de aprovação",
        "impacto_desigual": "Razão de aprovação entre grupos",
        "latencia_ms": "Latência da escoragem (ms)",
        "memoria_mb": "Memória (MB)",
        "variaveis_com_drift": "Variáveis com drift",
        "variaveis_em_atencao": "Variáveis em atenção",
        "contrato_de_dados": "Contrato de dados",
    }
    rows = [
        [
            item["lote"],
            _status(alert["nivel"]),
            names[alert["metrica"]],
            escape(alert.get("detalhe") or _number(alert["valor"])),
        ]
        for item in [result["bloqueado"], *reversed(result["meses"])]
        for alert in item["alertas"]
    ]
    return _table(["Lote", "Nível", "Regra", "Valor"], rows)


def _omitted_table(result) -> str:
    names = {"SEX": "Sexo", "EDUCATION": "Escolaridade", "MARRIAGE": "Estado civil", "AGE": "Idade"}
    rows = []
    for item in result["meses"]:
        groups = [group.split(": ", 1) for group in item["grupos_nao_avaliados"]]
        text = "; ".join(f"{names[attribute]}: {group}" for attribute, group in groups)
        rows.append([item["lote"], escape(text) or "nenhum"])
    return _table(["Lote", "Grupos com menos de 100 clientes"], rows)


def _tasks_table(result) -> str:
    grouped = {}
    for task in result["tarefas"]:
        entry = grouped.setdefault(task["task"], {"ok": 0, "failed": 0, "rows": 0, "ms": []})
        entry["ok" if task["event"] == "task_succeeded" else "failed"] += 1
        entry["rows"] += task.get("linhas", 0)
        entry["ms"].append(task["latency_ms"])
    rows = [
        [
            name,
            entry["ok"],
            entry["failed"],
            f"{entry['rows']:,}".replace(",", "."),
            _number(sum(entry["ms"]) / len(entry["ms"]), 0),
            _number(max(entry["ms"]), 0),
        ]
        for name, entry in grouped.items()
    ]
    headers = ["Tarefa", "Sucessos", "Falhas", "Linhas", "Média (ms)", "Máxima (ms)"]
    return _table(headers, rows, numeric=range(1, 6))


def _psi_axis(values) -> float:
    """Topo do eixo de PSI, arredondado para cima em passos de 0,4."""
    return 0.4 * (int(max(*values, config.PSI_DRIFT) / 0.4) + 1)


def write(result: dict, path: Path) -> None:
    months = result["meses"]
    labels = [m["lote"] for m in months]
    metrics = [m["metricas"] for m in months]
    baseline = result["linha_de_base"]
    last = months[-1]
    psi = [(column, [m["psi"][column] for m in months]) for column in SHOCKED_COLUMNS]
    psi_top = _psi_axis([v for _, values in psi for v in values])
    approval = [
        ("Aprovação", [m["taxa_aprovacao"] for m in metrics]),
        ("Inadimplência", [m["inadimplencia_real"] for m in metrics]),
    ]
    scenarios = {r["cenario"]: r for r in result["analise_causal"]}
    pure = scenarios.pop(PURE_SHIFT)
    causal = [(name, -r["efeito_auc"]) for name, r in list(scenarios.items())[1:]]
    auc = [m["auc"] for m in metrics]
    auc_low = min(0.5, int(min(auc) * 10) / 10)
    memory = max(m["memoria_mb"] for m in metrics)
    latency = max(m["latencia_ms"] for m in metrics)
    count = f"{result['linhas_referencia']:,}".replace(",", ".")

    sections = [
        f"""<section class="wide"><h2>Saúde por lote</h2>
<p>Referência com {count} clientes e AUC de {_number(baseline["auc"])}.
O drift é simulado e cresce a partir do mês 3. O AUC supõe que o resultado de cada cliente já é
conhecido; na prática, ele chega semanas depois.</p>{_batches_table(result)}</section>""",
        f"""<section><h2>AUC do modelo</h2><p>A linha tracejada é o limite crítico: 0,05 abaixo
da referência.</p>{
            _line_chart(
                labels,
                [("AUC", auc)],
                auc_low,
                0.9,
                lambda v: _number(v, 2),
                (baseline["auc"] - config.AUC_DROP_LIMITS[1], "limite crítico"),
            )
        }</section>""",
        f"""<section><h2>PSI das variáveis alteradas</h2><p>A partir de 0,25, a variável é
considerada em drift.</p>{_legend([n for n, _ in psi])}{
            _line_chart(
                labels,
                psi,
                0,
                psi_top,
                lambda v: _number(v, 2),
                (config.PSI_DRIFT, "limite de drift"),
            )
        }</section>""",
        f"""<section><h2>Aprovação e inadimplência real</h2><p>Na referência, o modelo aprova
{_percent(baseline["taxa_aprovacao"])} e a inadimplência é de
{_percent(baseline["inadimplencia_real"])}.</p>{_legend([n for n, _ in approval])}{
            _line_chart(labels, approval, 0, 1, lambda v: _number(v * 100, 0) + "%")
        }</section>""",
        f"""<section><h2>Perda de AUC por intervenção simulada</h2><p>Cada barra é um cenário nas
mesmas {
            f"{result['linhas_producao']:,}".replace(",", ".")
        } linhas de produção. O tamanho depende da intensidade escolhida.</p>{_bars(causal)}
<p>Com data drift puro em PAY_1, sem mudar o comportamento dos clientes, o AUC vai de
{_number(result["analise_causal"][0]["auc"])} para {_number(pure["auc"])}.</p></section>""",
        f"""<section class="wide"><h2>Alertas</h2><p>Primeiro o lote bloqueado, depois os meses,
do mais recente ao mais antigo.</p>{_alerts_table(result)}</section>""",
        f"""<section class="wide"><h2>Viés: grupos não avaliados</h2><p>Grupos pequenos ficam
fora da razão de aprovação. Isso não significa ausência de viés.</p>{
            _omitted_table(result)
        }</section>""",
        f"""<section class="wide"><h2>Pipeline e infraestrutura</h2><p>Pico de
{_number(memory, 0)} MB de memória. Escoragem mais lenta em {_number(latency, 0)} ms por lote.
Trace {result["trace_id"][:8]}.</p>{_tasks_table(result)}</section>""",
    ]
    html = f"""<!DOCTYPE html>
<html lang="pt-BR"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Monitoramento do modelo de crédito</title><style>{STYLE}</style></head><body><main>
<h1>Monitoramento do modelo de crédito</h1>
<p>Situação no {last["lote"]}: {_status(last["status"])}</p>
<div class="grid">{"".join(sections)}</div></main><div id="tip"></div>
<script>{SCRIPT}</script></body></html>"""
    path.write_text(html, encoding="utf-8")
