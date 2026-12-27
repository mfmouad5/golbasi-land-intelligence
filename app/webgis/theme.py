"""One theme token system for Streamlit and analytical map chrome."""

LIGHT=("#F4F7FA","#FFFFFF","#E8EFF4","#172B3A","#64748B","#0F766E","#D4E0EA")
DARK=("#0B1220","#111C2D","#182639","#F1F5F9","#94A3B8","#2DD4BF","#30445E")


def css(mode):
    def tokens(vals):
        names=("bg","panel","nav","ink","muted","accent","border")
        return ":root{"+ "".join(f"--gi-{k}:{v};" for k,v in zip(names,vals))+"}"
    colors=tokens(DARK if mode=="Dark" else LIGHT)
    if mode=="System":
        colors+="@media(prefers-color-scheme:dark){"+tokens(DARK)+"}"
    return """<style>""" + colors + """
    [data-testid=stAppViewContainer],[data-testid=stHeader]{background:var(--gi-bg);color:var(--gi-ink)}
    [data-testid=stSidebar]{background:var(--gi-nav);border-right:1px solid var(--gi-border)}
    [data-testid=stAppDeployButton]{display:none}
    [data-testid=stAppViewContainer] .block-container{padding-top:2rem;padding-bottom:2rem}
    .gi-identity{background:#142740;border-left:4px solid #2DD4BF;color:#F1F5F9;border-radius:12px;padding:16px 24px;margin-bottom:16px}
    .gi-identity strong{font-size:1.35rem}.gi-identity p{margin:5px 0;color:#c8dee3!important;font-size:.87rem}
    .gi-legend,[data-testid=stMetric],[data-testid=stExpander]{background:var(--gi-panel);border:1px solid var(--gi-border);border-radius:9px}
    .gi-legend{padding:8px 12px;color:var(--gi-ink);font-size:.9rem}
    .gi-chip{display:inline-block;margin-right:12px;white-space:nowrap}
    .gi-dot{width:.72em;height:.72em;display:inline-block;border:1px solid var(--gi-border);border-radius:2px;margin-right:4px}
    h1,h2,h3,[data-testid=stMarkdownContainer] p,[data-testid=stWidgetLabel] p,
    [data-testid=stMetric] label,[data-testid=stMetricValue],[data-testid=stRadio] label,
    [data-testid=stCaptionContainer] p{color:var(--gi-ink)}
    input,[data-baseweb=select]>div,[data-baseweb=popover] li,button[kind=secondary]{background:var(--gi-panel)!important;color:var(--gi-ink)!important}
    [data-testid=stHeading] h3,[data-testid=stSidebar] h3{color:var(--gi-ink)!important}
    [data-testid=stDataFrame]{--gdg-bg-cell:var(--gi-panel);--gdg-text-dark:var(--gi-ink)}
    @media(max-width:720px){.gi-identity{padding:12px 16px}.gi-identity strong{font-size:1.08rem}
      [data-testid=stAppViewContainer] .block-container{padding-left:1rem;padding-right:1rem}}
    </style>"""
