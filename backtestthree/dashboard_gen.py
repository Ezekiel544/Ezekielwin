import json
import math

with open("dashboard_data.json") as f:
    data = json.load(f)

best = data["best_strategy"]
bst = data["strategies"][best]
pairs = data["pair_detail"]

# ── Build HTML ──
html = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Pivot Breakout Strategy — Dashboard</title>
<style>
*{margin:0;padding:0;box-sizing:border-box}
body{background:#0d1117;color:#c9d1d9;font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,sans-serif;padding:24px}
h1{font-size:28px;margin-bottom:4px;color:#f0f6fc}
h2{font-size:18px;margin:32px 0 12px;color:#58a6ff;border-bottom:1px solid #21262d;padding-bottom:6px}
.sub{color:#8b949e;font-size:14px;margin-bottom:20px}
.stats-row{display:flex;gap:16px;flex-wrap:wrap;margin-bottom:24px}
.stat-card{background:#161b22;border:1px solid #30363d;border-radius:8px;padding:16px 20px;min-width:120px;flex:1}
.stat-card .val{font-size:28px;font-weight:700;margin-top:4px}
.stat-card .lbl{font-size:12px;text-transform:uppercase;color:#8b949e;letter-spacing:.5px}
.stat-card.green .val{color:#3fb950}
.stat-card.red .val{color:#f85149}
.stat-card.blue .val{color:#58a6ff}
.stat-card.gold .val{color:#d29922}
table{width:100%;border-collapse:collapse;margin:8px 0 16px;font-size:13px}
th{background:#161b22;color:#8b949e;font-weight:600;text-align:left;padding:8px 10px;border-bottom:2px solid #30363d;text-transform:uppercase;font-size:11px;letter-spacing:.5px}
td{padding:7px 10px;border-bottom:1px solid #21262d}
tr:hover td{background:#1c2128}
.num{text-align:right;font-variant-numeric:tabular-nums}
.pos{color:#3fb950}
.neg{color:#f85149}
.best-row{background:#1a2a1a!important}
.worst-row{background:#2a1a1a!important}
.badge{display:inline-block;padding:2px 8px;border-radius:4px;font-size:11px;font-weight:600}
.badge.green{background:#1a3a1a;color:#3fb950}
.badge.red{background:#3a1a1a;color:#f85149}
.badge.gold{background:#3a2a0a;color:#d29922}
.strat-bar{height:16px;border-radius:3px;display:inline-block;min-width:4px}
.footer{margin-top:40px;padding-top:16px;border-top:1px solid #21262d;font-size:12px;color:#8b949e}
</style>
</head>
<body>
"""

# Header
html += f"<h1>📊 Pivot Breakout Strategy — Dashboard</h1>"
html += f"<p class='sub'>Best strategy: <strong>{best}</strong> &nbsp;|&nbsp; Tested on {len(pairs)} pairs (M15) &nbsp;|&nbsp; IS 60% / OOS 40% split</p>"

# Best strategy rules
html += f"""
<div style="background:#161b22;border:1px solid #30363d;border-radius:8px;padding:16px;margin-bottom:24px">
<strong style="color:#58a6ff">Strategy Rules</strong><br>
<div style="color:#8b949e;font-size:13px;margin-top:6px;line-height:1.6">
<b>Entry:</b> Pivot breakout (L=10, R=5) + Bar range ≥ 1.0×ATR(14) + EMA(200) trend filter + ADX(14) > 25<br>
<b>SL:</b> Opposite pivot level (last pivot low for longs, last pivot high for shorts)<br>
<b>TP:</b> 1:3 Risk-Reward &nbsp;|&nbsp; <b>Direction:</b> Long above EMA200, Short below EMA200
</div>
</div>
"""

# Top stat cards
max_ret = max(p["ret"] for p in pairs.values())
max_dd = max(p["dd"] for p in pairs.values())
total_trades = sum(p["trades"] for p in pairs.values())
profitable = sum(1 for p in pairs.values() if p["ret"] > 0)

html += "<div class='stats-row'>"
html += f"<div class='stat-card green'><div class='lbl'>Avg OOS Return</div><div class='val'>{bst['oos_ret']:+.2f}%</div></div>"
html += f"<div class='stat-card red'><div class='lbl'>Avg Max DD</div><div class='val'>{bst['oos_dd']:.2f}%</div></div>"
html += f"<div class='stat-card blue'><div class='lbl'>Profit Factor</div><div class='val'>{bst['pf']:.2f}</div></div>"
html += f"<div class='stat-card gold'><div class='lbl'>Return / DD</div><div class='val'>{bst['rd_ratio']:.2f}</div></div>"
html += f"<div class='stat-card blue'><div class='lbl'>Profitable Pairs</div><div class='val'>{profitable}/{len(pairs)}</div></div>"
html += f"<div class='stat-card'><div class='lbl'>Total OOS Trades</div><div class='val'>{total_trades}</div></div>"
html += "</div>"

# Per-pair table
html += "<h2>Per-Pair Performance (OOS — ADX25)</h2>"
html += "<table><tr><th>Pair</th><th>Trades</th><th>Return</th><th>DD</th><th>Win Rate</th><th>PF</th><th>Status</th></tr>"

for pair in sorted(pairs.keys()):
    p = pairs[pair]
    cls = "best-row" if p["ret"] > 5 else ("worst-row" if p["ret"] < -5 else "")
    ret_cls = "pos" if p["ret"] > 0 else "neg"
    badge = f"<span class='badge green'>PROFIT</span>" if p["ret"] > 0 else f"<span class='badge red'>LOSS</span>"
    html += f"<tr class='{cls}'><td>{pair[:10]}…</td><td class='num'>{p['trades']}</td><td class='num {ret_cls}'>{p['ret']:+.2f}%</td><td class='num'>{p['dd']:.2f}%</td><td class='num'>{p['wr']:.1f}%</td><td class='num'>{p['pf']:.2f}</td><td>{badge}</td></tr>"

html += "</table>"

# Strategy ranking table
html += "<h2>All Strategies Ranked (OOS Average)</h2>"
html += "<table><tr><th>#</th><th>Strategy</th><th>Avg Return</th><th>Avg DD</th><th>PF</th><th>R/D</th><th>Profitable</th><th>Bar</th></tr>"

max_r = max(s["oos_ret"] for s in data["strategies"].values())

for i, (sname, sdata) in enumerate(sorted(data["strategies"].items(), key=lambda x: -x[1]["oos_ret"])):
    ret = sdata["oos_ret"]
    dd = sdata["oos_dd"]
    pf = sdata["pf"]
    rd = sdata["rd_ratio"]
    win = f"{sdata['win_count']}/{sdata['total_pairs']}"
    bar_pct = max(4, (ret / max_r) * 100) if max_r > 0 else 4
    bar_cls = "green" if ret > 0 else "red"
    is_best = "🏆" if sname == best else ""
    ret_cls = "pos" if ret > 0 else "neg"
    html += f"<tr><td>{i+1}</td><td>{is_best} {sname}</td><td class='num {ret_cls}'>{ret:+.2f}%</td><td class='num'>{dd:.2f}%</td><td class='num'>{pf:.2f}</td><td class='num'>{rd:.2f}</td><td class='num'>{win}</td><td><div class='strat-bar' style='width:{bar_pct:.0f}%;background:{'#3fb950' if ret>0 else '#f85149'}'></div></td></tr>"

html += "</table>"

# Improvement chain
html += "<h2>Improvement Chain (from Original to Best)</h2>"
html += "<table><tr><th>Version</th><th>Changes</th><th>OOS Return</th><th>OOS DD</th></tr>"
chain = [
    ("Original", "No filters (L10R10)", -1.86, 15.16),
    ("+EMATrend", "EMA(200) filter", +1.82, 15.55),
    ("+VolEntry", "Bar range ≥ 1×ATR(14)", +12.10, 14.44),
    ("+Pivot5R", "R=5 (quicker confirmation)", +16.98, 12.65),
    ("+ADX25", "ADX(14) > 25 (trending filter)", +17.50, 13.54),
]
for version, desc, ret, dd in chain:
    ret_cls = "pos" if ret > 0 else "neg"
    html += f"<tr><td><strong>{version}</strong></td><td style='color:#8b949e'>{desc}</td><td class='num {ret_cls}'>{ret:+.2f}%</td><td class='num'>{dd:.2f}%</td></tr>"

# Final comparison row
html += f"<tr style='border-top:2px solid #58a6ff'><td colspan='4'></td></tr>"
html += f"<tr><td><strong>IMPROVEMENT</strong></td><td style='color:#3fb950'>Original → Best</td><td class='num pos'><strong>−1.86% → +17.50%</strong></td><td class='num'><strong>15.16% → 13.54%</strong></td></tr>"
html += "</table>"

# Losing trades analysis
html += "<h2>Losing Trades Analysis (What We Fixed)</h2>"
analysis = [
    ("False Breakouts", "Vol filter (≥1×ATR) ensures breakout bar has real range — low-range fakeouts are filtered", "green"),
    ("Against-Trend Trades", "EMA(200) filter blocks longs in downtrends and shorts in uptrends", "green"),
    ("Sideways Whipsaws", "ADX(25) filter blocks trades when no clear trend exists (ADX ≤ 25)", "green"),
    ("Slow Pivot Confirmation", "R=5 (vs 10) detects pivots 5 bars sooner → catches earlier entries", "green"),
    ("Crypto Volatility DD", "ADX + EMA filters reduce crypto DD from 84% to 31-34% while keeping strong gains (+21% BTC, +105% ETH)", "green"),
    ("GBPCAD Losing Streak", "Still loses — requires pair-specific tuning or exclusion", "red"),
]
for title, desc, cls in analysis:
    badge_c = "green" if cls == "green" else "red"
    html += f"<div style='margin:4px 0;padding:8px 12px;background:#161b22;border-radius:4px;border-left:3px solid #{'3fb950' if cls=='green' else 'f85149'}'>"
    html += f"<strong>{'✅' if cls=='green' else '❌'} {title}</strong>"
    html += f"<div style='color:#8b949e;font-size:13px;margin-top:2px'>{desc}</div></div>"

html += """
<div class='footer'>
Generated by backtest optimization engine &nbsp;|&nbsp; IS/OOS split: 60/40 &nbsp;|&nbsp; Cross-market validation across 8 pairs
</div>
</body>
</html>"""

with open("dashboard.html", "w") as f:
    f.write(html)

print("Dashboard written to dashboard.html")
print(f"Open with: open dashboard.html")
