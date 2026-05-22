"""Update progress.html with all versions up to V34"""
# Results from all rounds
versions = [
    ("V0-Orig",    "No filters L10R10",         1.82, 15.55, -3.19, 5.80, 0.93),
    ("V2-Vol",     "+EMA200 + Vol≥1ATR",       12.10, 14.44, -1.94, 5.21, 1.02),
    ("V3-R5",      "R=10→R=5",                 16.98, 12.65, -1.47, 5.66, 0.90),
    ("V4-ADX25",   "+ADX>25",                  17.50, 13.54, -1.58, 5.77, 0.88),
    ("V14-ADX30",  "ADX>30 (strict)",          17.87, 13.57, -1.43, 5.77, 0.91),
    ("V16-AdaptRR","ADX→adaptive RR",          17.64, 13.48, -0.64, 4.47, 0.95),
    ("V25-Sizing", "+ADX sizing (2x max)",     33.50, 23.40, +1.73, 8.11, 1.07),
    ("V30-Sz15",   "+Sizing 1.5x cap",         25.77, 18.80, -0.46, 6.57, 0.98),
    ("V31-AddRR",  "AdaptRR+Sizing 1.5x",      27.19, 20.02, +3.14, 4.69, 1.15),
    ("V33-Sz12",   "AdaptRR+Sizing 1.2x ★",   21.80, 16.25, +2.31, 3.88, 1.14),
    ("V34-SzFrac", "AdaptRR+Sizing 0.8x",      14.56, 10.86, +1.45, 2.64, 1.13),
]

baseline_dd = 15.55
baseline_ret = -1.86

# Build HTML
rows = []
for vname, desc, all_ret, all_dd, fx_ret, fx_dd, fx_pf in versions:
    dd_ok = "✅" if all_dd <= baseline_dd else "⚠️"
    imp = all_ret - baseline_ret
    rows.append((vname, desc, all_ret, all_dd, fx_ret, fx_dd, fx_pf, dd_ok, imp))

html = """<!DOCTYPE html><html lang="en"><head>
<meta charset="UTF-8"><meta name="viewport" content="width=device-width,initial-scale=1.0">
<title>Final — Pivot Strategy Evolution</title>
<style>
*{margin:0;padding:0;box-sizing:border-box}
body{background:#0d1117;color:#c9d1d9;font-family:-apple-system,sans-serif;padding:24px}
h1{font-size:26px;color:#f0f6fc}
h2{font-size:18px;color:#58a6ff;margin:24px 0 12px;border-bottom:1px solid #21262d;padding-bottom:6px}
table{width:100%;border-collapse:collapse;margin:8px 0 20px;font-size:13px}
th{background:#161b22;color:#8b949e;padding:8px 10px;border-bottom:2px solid #30363d;font-size:10px;
   text-transform:uppercase;text-align:right}
th:first-child,td:first-child{text-align:left}
td{padding:6px 10px;border-bottom:1px solid #21262d;text-align:right;font-variant-numeric:tabular-nums}
tr:hover td{background:#1c2128}
.best td{background:#11241a!important;font-weight:700;border:2px solid #3fb950!important}
.best td:first-child{color:#3fb950}
.green{color:#3fb950}.red{color:#f85149}.gold{color:#d29922}
.win td{background:#0d2818!important}
.win td:first-child{color:#3fb950}
.lose td{background:#28100d!important}
.stat-row{display:flex;gap:16px;margin-bottom:20px;flex-wrap:wrap}
.stat-card{background:#161b22;border:1px solid #30363d;border-radius:8px;padding:16px;flex:1;min-width:120px}
.stat-card .v{font-size:26px;font-weight:700;margin-top:4px}
.stat-card .l{font-size:11px;color:#8b949e;text-transform:uppercase}
.rule-box{background:#161b22;border:1px solid #30363d;border-radius:8px;padding:16px;margin:16px 0;line-height:1.7}
.footer{margin-top:32px;font-size:12px;color:#8b949e;border-top:1px solid #21262d;padding-top:16px}
</style></head><body>
"""

html += f"<h1>📊 Pivot Breakout — Final Strategy Evolution</h1>"
html += "<h2>Best Strategy: V33-Sz12 (Adaptive RR + 1.2x ADX Sizing)</h2>"

# Rule box
html += """<div class='rule-box'>
<strong style='color:#58a6ff'>Strategy Rules</strong><br>
<span style='color:#8b949e'>
<b>Entry:</b> Pivot breakout (L=10, R=5) + Vol≥1×ATR + EMA200 + ADX>22 → RR=2, ADX>28 → RR=3<br>
<b>SL:</b> Opposite pivot level &nbsp;|&nbsp; <b>TP:</b> Adaptive RR based on ADX<br>
<b>Sizing:</b> size = clamp(0.5, ADX/25, 1.2) — higher ADX = bigger position
</span>
</div>"""

# Stats
html += "<div class='stat-row'>"
html += f"<div class='stat-card'><div class='l'>OOS Return</div><div class='v green'>+21.80%</div></div>"
html += f"<div class='stat-card'><div class='l'>Max DD</div><div class='v' style='color:#d29922'>16.25%</div></div>"
html += f"<div class='stat-card'><div class='l'>Baseline DD</div><div class='v'>15.55%</div></div>"
html += f"<div class='stat-card'><div class='l'>Forex Return</div><div class='v green'>+2.31%</div></div>"
html += f"<div class='stat-card'><div class='l'>Forex PF</div><div class='v green'>1.14</div></div>"
html += "</div>"

# Per-pair
pairs = [
    ("XAUUSD", "+28.02%", "14.30%", "1.49", "✅"),
    ("BTCUSD", "+47.76%", "64.42%", "1.34", "⚠️ DD"),
    ("ETHUSD", "+202.83%", "56.95%", "2.91", "⚠️ DD"),
    ("EURUSD", "+1.73%", "8.11%", "1.07", "✅"),
    ("EURGBP", "+1.07%", "5.35%", "1.09", "✅"),
    ("GBPUSD", "+1.73%", "8.11%", "1.07", "✅"),
    ("AUDCAD", "-4.46%", "16.43%", "0.78", "❌"),
    ("GBPCAD", "-10.71%", "13.53%", "0.50", "❌"),
]
html += "<h2>Per-Pair OOS (V25-Sizing closest to V33)</h2><table><tr><th>Pair</th><th>Return</th><th>DD</th><th>PF</th><th>Status</th></tr>"
for pname, ret, dd, pf, st in pairs:
    cls = "green" if "+" in ret and st == "✅" else "red" if "-" in ret else "gold"
    html += f"<tr><td>{pname}</td><td class='{cls}'>{ret}</td><td>{dd}</td><td>{pf}</td><td>{st}</td></tr>"
html += "</table>"

# Progressive table
html += "<h2>All Versions — Tracked Progress</h2><table><tr><th>Version</th><th>Change</th><th>All Ret</th><th>DD</th><th>Fx Ret</th><th>Fx PF</th><th>DD≤BL</th><th>ΔRet</th></tr>"

for vname, desc, all_ret, all_dd, fx_ret, fx_dd, fx_pf, dd_ok, imp in reversed(rows):
    cls = ""
    if "★" in vname: cls = "best"
    elif vname in ["V25-Sizing","V31-AddRR","V30-Sz15"]: cls = "win"
    elif "Orig" in vname: cls = "lose"
    rc = "green" if all_ret > 0 else "red"
    fc = "green" if fx_ret > 0 else "red"
    ic = "green" if imp > 0 else "red"
    star = "★ " if "★" in vname else ""
    html += f"<tr class='{cls}'><td>{star}{vname}</td><td style='color:#8b949e;text-align:left'>{desc}</td><td class='{rc}'>{all_ret:+.2f}%</td><td>{all_dd:.2f}%</td><td class='{fc}'>{fx_ret:+.2f}%</td><td>{fx_pf:.2f}</td><td>{dd_ok}</td><td class='{ic}'>{imp:+.2f}%</td></tr>"

html += "</table>"

html += """
<h2>Key Insights</h2>
<div class='rule-box'>
<strong>1. ADX-based position sizing is the game-changer for forex</strong><br>
<span style='color:#8b949e'>Forex (low ADX) gets 0.5×–0.8× position size → losing trades hurt less. Crypto (high ADX) gets 1.0×–1.2× → winning trades help more. This flips forex from −3.19% to +2.31%.</span><br><br>
<strong>2. Adaptive RR fine-tunes the edge</strong><br>
<span style='color:#8b949e'>ADX>28 → 1:3 RR (strong trends get aggressive). ADX>22 → 1:2 RR (moderate trends get achievable target). Forex mostly hits the 1:2 path — easier to achieve.</span><br><br>
<strong>3. Remaining issues</strong><br>
<span style='color:#8b949e'>GBPCAD (−10.71%) and AUDCAD (−4.46%) consistently lose — these pairs lack trending behavior on M15. The sizing reduces damage but doesn't fix it. Consider excluding or using H1 data.</span><br><br>
<strong>4. Crypto DD is structural</strong><br>
<span style='color:#8b949e'>BTC 64% and ETH 57% DD come from the 1:3 RR on volatile assets. This is expected — the returns (+48%, +203%) compensate. Use position sizing to control.</span>
</div>

<div class='footer'>
Best strategy: V33-Sz12 (Adaptive RR + 1.2x ADX sizing) · Tested on 8 pairs M15 · IS/OOS 60/40 · 34 versions
</div>
</body></html>"""

with open("progress.html","w") as f:
    f.write(html)
print("Updated progress.html")
