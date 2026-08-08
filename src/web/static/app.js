/* BTC 5m 终端前端：无框架单页。参数改动只存本地（localStorage + 服务端 settings），
   绝不触发整页刷新；重计算全部走服务端后台任务 + 状态轮询。 */
"use strict";

const $ = (id) => document.getElementById(id);
const LS_KEY = "btc_terminal_settings_v1";

/* ------------------------------- 基础工具 ------------------------------- */
function escapeHtml(s) {
  return String(s ?? "").replace(/[&<>"']/g, (c) => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
  }[c]));
}
function fmt(v, digits = 2) {
  if (v === null || v === undefined || v === "" || Number.isNaN(Number(v))) return "—";
  return Number(v).toLocaleString("en-US", { maximumFractionDigits: digits });
}
function toast(msg, ms = 3500) {
  const t = $("toast");
  t.textContent = msg;
  t.classList.remove("hidden");
  clearTimeout(t._timer);
  t._timer = setTimeout(() => t.classList.add("hidden"), ms);
}
async function api(path, opts = {}) {
  const res = await fetch(path, {
    headers: { "Content-Type": "application/json" },
    ...opts,
  });
  if (!res.ok) {
    let detail = res.statusText;
    try { detail = (await res.json()).detail || detail; } catch (_) {}
    throw new Error(`${res.status} ${detail}`);
  }
  return res.json();
}
function renderTable(el, rows, maxRows = 200) {
  if (!rows || !rows.length) { el.innerHTML = "<tbody><tr><td class='hint'>暂无数据</td></tr></tbody>"; return; }
  const cols = Object.keys(rows[0]);
  const head = "<thead><tr>" + cols.map((c) => `<th>${escapeHtml(c)}</th>`).join("") + "</tr></thead>";
  const body = rows.slice(0, maxRows).map((r) =>
    "<tr>" + cols.map((c) => `<td>${escapeHtml(r[c])}</td>`).join("") + "</tr>"
  ).join("");
  el.innerHTML = head + "<tbody>" + body + "</tbody>";
}

/* ------------------------- 本地设置（localStorage） ------------------------- */
const Settings = {
  cache: {},
  pending: {},
  load() {
    let ls = {};
    try { ls = JSON.parse(localStorage.getItem(LS_KEY) || "{}"); } catch (_) {}
    return api("/api/settings").then((srv) => {
      this.cache = { ...srv, ...ls };   // 本机浏览器里的改动优先
      this.apply();
      this.pushAll();
    }).catch(() => {
      this.cache = ls;
      this.apply();
    });
  },
  get(key, dflt) { return key in this.cache ? this.cache[key] : dflt; },
  set(key, value) {
    this.cache[key] = value;
    localStorage.setItem(LS_KEY, JSON.stringify(this.cache));
    this.pending[key] = value;
    this.debouncePush();
  },
  debouncePush() {
    clearTimeout(this._t);
    this._t = setTimeout(() => this.pushAll(), 500);
  },
  pushAll() {
    const patch = { ...this.pending };
    this.pending = {};
    if (!Object.keys(patch).length) return;
    api("/api/settings", { method: "PUT", body: JSON.stringify({ patch }) }).catch((e) => toast("设置同步失败: " + e.message));
  },
  apply() {
    // 通用设置页
    $("set-sync-sec").value = this.get("market_sync_seconds", 90);
    $("set-fast-poll").value = this.get("fast_poll_seconds", 15);
    $("set-retrain-bars").value = this.get("retrain_every_bars", 48);
    $("set-auto-loop").checked = !!this.get("auto_market_loop", true);
    $("set-auto-retrain").checked = !!this.get("auto_retrain", false);
    $("set-use-1m").checked = !!this.get("use_1m_compose", false);
    $("set-show-engines").checked = !!this.get("show_dual_engines", true);
    // 主盘
    // 训练
    $("train-model").value = this.get("train_model", "ensemble");
    $("train-max-bars").value = this.get("train_max_bars", 8000);
    $("train-trials").value = this.get("train_trials", 8);
    $("train-tune").checked = !!this.get("train_tune", true);
    $("train-source").value = this.get("train_source", "db");
    // 回测
    $("bt-model").value = this.get("bt_model", "lightgbm");
    $("bt-max-bars").value = this.get("bt_max_bars", 30000);
    $("bt-min-conf").value = this.get("bt_min_conf", 0.55);
    $("bt-compound").checked = !!this.get("bt_compound", false);
    $("bt-synth").checked = !!this.get("bt_synth", false);
    // 模拟盘
    $("auto-trade").checked = !!this.get("autonomous_trade", false);
    $("settings-json").textContent = JSON.stringify(this.cache, null, 2);
  },
};

/* ------------------------------- 页签切换 ------------------------------- */
document.querySelectorAll("#tabs .tab").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll("#tabs .tab").forEach((b) => b.classList.toggle("active", b === btn));
    document.querySelectorAll(".pane").forEach((p) => p.classList.toggle("active", p.id === "tab-" + btn.dataset.tab));
    if (btn.dataset.tab === "live") refreshChart();
    if (btn.dataset.tab === "trade") loadOrders();
  });
});

/* ------------------------------ 主盘：状态轮询 ------------------------------ */
let lastSyncTs = 0;
async function pollStatus() {
  try {
    const s = await api("/api/market/status");
    $("m-price").textContent = s.last_close ? "$" + fmt(s.last_close, 1) : "—";
    $("m-bars").textContent = fmt(s.n_bars, 0);
    $("m-lastbar").textContent = s.last_bar_ts || "";
    $("m-loop").textContent = s.loop_running ? "运行中" : "已停止";
    const ago = s.last_sync_ts ? Math.max(0, Math.round(Date.now() / 1000 - s.last_sync_ts)) : null;
    const fullAgo = s.last_full_sync_ts ? Math.max(0, Math.round(Date.now() / 1000 - s.last_full_sync_ts)) : null;
    $("m-sync").textContent = ago === null
      ? "尚未同步"
      : `高频 ${ago}s 前 · 完整 ${fullAgo ?? "—"}s 前（${s.fast_poll_seconds}s/${s.market_sync_seconds}s）`;
    if (s.last_error) $("m-sync").textContent += " · 错误: " + s.last_error;

    const sig = s.last_signal;
    const dirBanner = $("dir-banner");
    const trapBanner = $("trap-banner");
    if (sig && sig.pred_dir) {
      $("m-dir").textContent = sig.pred_dir;
      $("m-conf").textContent = "置信 " + fmt(sig.confidence, 1) + "%";
      dirBanner.classList.remove("hidden", "up", "down", "neutral", "warn");
      if (sig.pred_dir === "UP") { dirBanner.classList.add("up"); dirBanner.textContent = `看多 UP · 置信 ${fmt(sig.confidence, 1)}%`; }
      else if (sig.pred_dir === "DOWN") { dirBanner.classList.add("down"); dirBanner.textContent = `看空 DOWN · 置信 ${fmt(sig.confidence, 1)}%`; }
      else { dirBanner.classList.add("neutral"); dirBanner.textContent = `震荡 NEUTRAL · 置信 ${fmt(sig.confidence, 1)}%`; }
      if (sig.is_bull_trap || sig.is_bear_trap) {
        trapBanner.classList.remove("hidden");
        trapBanner.textContent = (sig.is_bull_trap ? "诱多警报 · " : "反追空锁 · ") + (sig.trap_reason || "");
      } else trapBanner.classList.add("hidden");
    }
    if (s.last_sync_ts && s.last_sync_ts > lastSyncTs) {
      lastSyncTs = s.last_sync_ts;
      refreshChart();
      loadComparison();
      loadBias();
      loadEngines();
    }
  } catch (_) { /* 服务端可能还没起 */ }
}

/* --------------------------- 双引擎预测卡片 --------------------------- */
function renderEngineCard(e) {
  if (e.error) {
    return `<div class="engine-card"><div class="engine-head">${escapeHtml(e.key)}</div>
      <div class="hint">暂不可用：${escapeHtml(e.error)}</div></div>`;
  }
  const up = e.direction === "UP";
  return `<div class="engine-card ${up ? "up" : "down"}">
    <div class="engine-head"><span>${escapeHtml(e.name)}</span>${e.tag ? `<span class="engine-tag">${escapeHtml(e.tag)}</span>` : ""}</div>
    <div class="engine-dir">${e.direction_zh}</div>
    <div class="engine-prob">涨跌概率 <b>${fmt(e.prob_up_pct, 2)}%</b></div>
    <div class="engine-sub">${e.direction_zh} · 上涨 ${e.prob_up_pct}% / 下跌 ${e.prob_down_pct}%</div>
    <div class="engine-row"><span>信号强度 <b>${fmt(e.strength_pct, 2)}%</b></span><span class="engine-note">历史强度分位</span></div>
    <div class="engine-row"><span>预期准确率 <b>${e.acc_pct === null || e.acc_pct === undefined ? "—" : fmt(e.acc_pct, 2) + "%"}</b></span>
      <span class="engine-note">样本 ${fmt(e.n_samples, 0)} · 命中 ${fmt(e.n_hits, 0)}${e.horizon_bars ? " · 窗口" + e.horizon_bars + "根" : ""}</span></div>
  </div>`;
}
async function loadEngines() {
  const grid = $("engines-grid");
  try {
    const d = await api("/api/market/engines");
    if (!d.enabled || !(d.engines || []).length) {
      grid.classList.add("hidden");
      $("engines-note").textContent = d.note && d.enabled ? d.note : "";
      return;
    }
    let html = d.engines.map(renderEngineCard).join("");
    if (d.combined) {
      const c = d.combined;
      const up = c.direction === "UP";
      html += `<div class="engine-card combined ${up ? "up" : "down"}">
        <div class="engine-head"><span>双引擎融合</span><span class="engine-tag">offset ${fmt((c.weights.offset || 0) * 100, 0)}% · stat ${fmt((c.weights.stat || 0) * 100, 0)}%</span></div>
        <div class="engine-dir">${c.direction_zh}</div>
        <div class="engine-prob">综合上涨概率 <b>${c.prob_up_pct}%</b></div>
        <div class="engine-sub">权重来自各自样本外方向准确率边际</div>
      </div>`;
    }
    grid.innerHTML = html;
    grid.classList.remove("hidden");
    $("engines-note").textContent = d.note || "";
  } catch (_) {}
}

/* ------------------------------ 盘中实时信号 ------------------------------ */
const LiveSignal = {
  hist: { lgbm: [], stat: [] },   // 最近 ~60 个 tick 的概率历史（迷你折线）
  remain: 0, remainAt: 0,

  async poll() {
    let d;
    try { d = await api("/api/market/live"); } catch (_) { return; }
    const box = $("live-signal");
    if (!d || !d.ok) { box.classList.add("hidden"); return; }
    box.classList.remove("hidden");
    $("ls-open").textContent = fmt(d.bar_open);
    $("ls-cur").textContent = fmt(d.current);
    const r = $("ls-ret");
    r.textContent = (d.cur_ret_pct >= 0 ? "+" : "") + d.cur_ret_pct.toFixed(4) + "%";
    r.className = d.cur_ret_pct >= 0 ? "up" : "down";
    this.remain = d.remain_s; this.remainAt = Date.now();
    this.renderRemain();

    this.setProb("ls-lgbm", d.lgbm);
    this.setProb("ls-stat", d.stat, d.stat && d.stat.bucket_n ? `桶 n=${d.stat.bucket_n}` : "");
    if (d.lgbm) this.push("lgbm", d.lgbm.prob_up);
    if (d.stat) this.push("stat", d.stat.prob_up);
    this.drawSpark();
  },

  setProb(el, p, sub) {
    const e = $(el);
    if (!p) { e.textContent = "—"; e.className = ""; return; }
    const pct = (p.prob_up * 100).toFixed(1) + "%";
    e.textContent = pct + (p.direction === "UP" ? " ↑" : " ↓") + (sub ? `（${sub}）` : "");
    e.className = p.direction === "UP" ? "up" : "down";
  },

  renderRemain() {
    const left = Math.max(0, this.remain - Math.floor((Date.now() - this.remainAt) / 1000));
    const m = String(Math.floor(left / 60)).padStart(2, "0");
    const s = String(left % 60).padStart(2, "0");
    $("ls-remain").textContent = `${m}:${s}`;
  },

  push(k, v) {
    const a = this.hist[k];
    if (!a.length || a[a.length - 1] !== v) { a.push(v); if (a.length > 60) a.shift(); }
  },

  drawSpark() {
    const svg = $("ls-spark"), W = 300, H = 44;
    const line = (arr, color) => {
      if (arr.length < 2) return "";
      const pts = arr.map((v, i) =>
        `${(i / (arr.length - 1) * W).toFixed(1)},${(H - 4 - v * (H - 10)).toFixed(1)}`).join(" ");
      return `<polyline points="${pts}" fill="none" stroke="${color}" stroke-width="1.5"/>`;
    };
    svg.innerHTML =
      `<line x1="0" y1="${H - 4 - 0.5 * (H - 10)}" x2="${W}" y2="${H - 4 - 0.5 * (H - 10)}" stroke="#30363d" stroke-dasharray="3 3"/>` +
      line(this.hist.lgbm, "#58a6ff") + line(this.hist.stat, "#bc8cff");
  },
};

/* ------------------------------ 主盘：K线图 ------------------------------ */
const PLOTLY_LAYOUT = {
  paper_bgcolor: "#161b22", plot_bgcolor: "#161b22",
  font: { color: "#8b949e", size: 11 },
  margin: { l: 50, r: 16, t: 30, b: 30 },
  xaxis: { gridcolor: "#21262d", rangeslider: { visible: false } },
  yaxis: { gridcolor: "#21262d", domain: [0.25, 1.0], title: "价格" },
  yaxis2: { gridcolor: "#21262d", domain: [0.0, 0.18], title: "量" },
  showlegend: false, hovermode: "x unified",
  dragmode: "zoom",
};
const PLOTLY_CFG = { displayModeBar: true, displaylogo: false, scrollZoom: true, responsive: true };

async function refreshChart() {
  const pane = $("tab-live");
  if (!pane.classList.contains("active")) return;
  // 预测固定为下一根 K 线
  try {
    const d = await api(`/api/market/candles?n_hist=220&n_future=1`);
    $("model-missing").classList.toggle("hidden", !d.model_missing);
    if (d.error) $("live-hint").textContent = "预测异常: " + d.error;
    drawLiveChart("chart-live", d.history || [], d.future || []);
  } catch (e) {
    $("live-hint").textContent = "图表加载失败: " + e.message;
  }
}

function drawLiveChart(elId, hist, future) {
  const hx = hist.map((r) => r.timestamp);
  const traces = [];
  traces.push({
    type: "candlestick", x: hx,
    open: hist.map((r) => r.open), high: hist.map((r) => r.high),
    low: hist.map((r) => r.low), close: hist.map((r) => r.close),
    increasing: { line: { color: "#2ea043" } }, decreasing: { line: { color: "#f85149" } },
    name: "历史", yaxis: "y",
  });
  traces.push({
    type: "bar", x: hx, y: hist.map((r) => r.volume || 0),
    marker: { color: "rgba(88,166,255,0.35)" }, name: "量", yaxis: "y2",
  });
  if (future.length) {
    traces.push({
      type: "candlestick", x: future.map((r) => r.timestamp),
      open: future.map((r) => r.open), high: future.map((r) => r.high),
      low: future.map((r) => r.low), close: future.map((r) => r.close),
      increasing: { line: { color: "#58a6ff", width: 1 }, fillcolor: "rgba(88,166,255,0.6)" },
      decreasing: { line: { color: "#d29922", width: 1 }, fillcolor: "rgba(210,153,34,0.6)" },
      name: "预测", yaxis: "y", opacity: 0.85,
    });
    traces.push({
      type: "scatter", mode: "lines", x: future.map((r) => r.timestamp),
      y: future.map((r) => r.upper_band), line: { color: "rgba(88,166,255,0.4)", dash: "dot" }, yaxis: "y",
    });
    traces.push({
      type: "scatter", mode: "lines", x: future.map((r) => r.timestamp),
      y: future.map((r) => r.lower_band), line: { color: "rgba(88,166,255,0.4)", dash: "dot" },
      fill: "tonexty", fillcolor: "rgba(88,166,255,0.06)", yaxis: "y",
    });
  }
  Plotly.react(elId, traces, PLOTLY_LAYOUT, PLOTLY_CFG);
}

async function loadComparison() {
  try {
    const d = await api("/api/market/comparison?limit=12");
    renderTable($("tbl-comparison"), d.rows || []);
  } catch (_) {}
}

/* --------------------------- 预测偏差（残差）面板 --------------------------- */
async function loadBias() {
  try {
    const d = await api("/api/market/bias?window=60");
    const s = d.summary || {};
    if (!s.n) {
      $("bias-mean").textContent = "—"; $("bias-std").textContent = "—";
      $("bias-offset").textContent = "—"; $("bias-hit").textContent = "—";
      return;
    }
    $("bias-mean").textContent = (s.mean >= 0 ? "+" : "") + fmt(s.mean, 2);
    $("bias-std").textContent = fmt(s.std, 2);
    $("bias-offset").textContent = (s.offset >= 0 ? "+" : "") + fmt(s.offset, 2);
    $("bias-hit").textContent = s.hit_rate === null || s.hit_rate === undefined ? "—" : (s.hit_rate * 100).toFixed(1) + "%";
    $("bias-mean").style.color = Math.abs(s.mean) <= 110 ? "#2ea043" : "#d29922";
    const rows = d.rows || [];
    Plotly.react("chart-bias", [
      {
        type: "bar", x: rows.map((r) => r.ts), y: rows.map((r) => r.residual),
        marker: { color: rows.map((r) => (r.is_correct === 1 ? "#2ea043" : "#f85149")) },
        name: "残差(实际-预测)",
      },
      {
        type: "scatter", mode: "lines", x: rows.map((r) => r.ts), y: rows.map((r) => r.rolling_mean),
        line: { color: "#58a6ff", width: 2 }, name: "10 点滚动均值",
      },
    ], {
      ...PLOTLY_LAYOUT,
      yaxis: { gridcolor: "#21262d", title: "偏差 $", zeroline: true, zerolinecolor: "#8b949e", domain: [0, 1] },
      yaxis2: { visible: false },
      annotations: s.n ? [{
        xref: "paper", yref: "paper", x: 0.99, y: 0.95, showarrow: false, align: "right",
        text: `n=${s.n} · 目标 |mean|≤110 且稳定`, font: { color: "#8b949e", size: 11 },
      }] : [],
    }, PLOTLY_CFG);
  } catch (_) {}
}

/* ------------------------------ 情绪快照 ------------------------------ */
async function loadSentiment() {
  try {
    const d = await api("/api/market/sentiment");
    const el = $("sentiment-hint");
    const l = d.latest;
    if (!l) { el.textContent = ""; return; }
    const fng = l.fng === null || l.fng === undefined ? "—" : `${l.fng}（${l.fng_class || "?"}）`;
    const news = l.news_score === null || l.news_score === undefined
      ? "—" : `${l.news_score >= 0 ? "+" : ""}${l.news_score}（n=${l.news_n}）`;
    el.textContent = `情绪 ${l.time || ""} · 恐惧贪婪 ${fng} · 新闻情绪 ${news} · 弱因子，仅参考`;
  } catch (_) {}
}

/* ------------------------------ 后台任务 ------------------------------ */
async function runJob(kind, params, btn, statusEl, onResult) {
  btn.disabled = true;
  const oldText = btn.textContent;
  btn.textContent = "运行中…";
  statusEl.textContent = "提交任务…";
  try {
    const { job_id } = await api("/api/jobs", {
      method: "POST", body: JSON.stringify({ kind, params }),
    });
    while (true) {
      await new Promise((r) => setTimeout(r, 1500));
      const st = await api(`/api/jobs/${job_id}`);
      const p = st.progress || {};
      statusEl.textContent = p.msg || `${st.state} · ${st.elapsed_s}s`;
      if (["done", "error", "cancelled"].includes(st.state)) {
        if (st.state === "error") { statusEl.textContent = "失败: " + st.error; toast("任务失败: " + st.error); }
        else if (st.state === "cancelled") statusEl.textContent = "已取消";
        else { statusEl.textContent = `完成 · ${st.elapsed_s}s`; onResult && onResult(st.result); }
        break;
      }
    }
  } catch (e) {
    statusEl.textContent = "出错: " + e.message;
    toast(e.message);
  } finally {
    btn.disabled = false;
    btn.textContent = oldText;
  }
}

/* ------------------------------ 训练评估 ------------------------------ */
function showTrainResult(r) {
  if (!r) return;
  $("train-result").classList.remove("hidden");
  const acc = (s) => (r[`metrics_${s}`]?.accuracy ?? 0) * 100;
  $("acc-train").textContent = acc("train").toFixed(1) + "%";
  $("acc-val").textContent = acc("val").toFixed(1) + "%";
  $("acc-test").textContent = acc("test").toFixed(1) + "%";
  const te = r.metrics_test || {};
  $("test-detail").textContent = JSON.stringify({
    accuracy: te.accuracy, f1_macro: te.f1_macro,
    directional_hit_rate: te.directional_hit_rate, log_loss: te.log_loss,
    pred_distribution: te.pred_distribution, true_distribution: te.true_distribution,
    model_path: r.model_path, time_range: r.time_range,
  }, null, 2);
  const cm = te.confusion_matrix;
  if (cm) {
    renderTable($("tbl-confusion"), cm.map((row, i) => ({
      "真实\\预测": ["DOWN", "NEU", "UP"][i], DOWN: row[0], NEU: row[1], UP: row[2],
    })));
  }
  $("tuned-params").textContent = r.tuned_params ? JSON.stringify(r.tuned_params, null, 2) : "（未调参）";
}

/* ------------------------------ 策略回测 ------------------------------ */
function showBacktestResult(r) {
  if (!r) return;
  $("bt-result").classList.remove("hidden");
  const m = r.metrics || {};
  const keys = [
    ["total_return_pct", "总回报 %"], ["annualized_return_pct", "年化 %"],
    ["sharpe_ratio", "夏普"], ["sortino_ratio", "索提诺"],
    ["max_drawdown_pct", "最大回撤 %"], ["win_rate_pct", "胜率 %"],
    ["profit_factor", "盈亏因子"], ["total_trades", "平仓笔数"],
    ["avg_trade_pnl", "平均盈亏"], ["fees_paid", "手续费"], ["funding_paid", "资金费"],
  ];
  $("bt-metrics").innerHTML =
    `<div class="metric"><div class="k">期末资金</div><div class="v">${fmt(r.final_capital)}</div></div>` +
    keys.map(([k, label]) => `<div class="metric"><div class="k">${label}</div><div class="v">${fmt(m[k], 4)}</div></div>`).join("");

  if (r.equity && r.equity.length) {
    Plotly.react("chart-equity", [{
      type: "scatter", mode: "lines",
      x: r.equity.map((x) => x.timestamp), y: r.equity.map((x) => x.equity),
      line: { color: "#58a6ff", width: 1.5 },
    }], { ...PLOTLY_LAYOUT, yaxis: { gridcolor: "#21262d", title: "权益", domain: [0, 1] }, yaxis2: { visible: false } }, PLOTLY_CFG);
  }
  if (r.feature_importance && r.feature_importance.length) {
    const imp = [...r.feature_importance].reverse();
    Plotly.react("chart-importance", [{
      type: "bar", orientation: "h",
      x: imp.map((x) => x.importance), y: imp.map((x) => x.feature),
      marker: { color: "#58a6ff" },
    }], { ...PLOTLY_LAYOUT, yaxis: { gridcolor: "#21262d", domain: [0, 1] }, yaxis2: { visible: false } }, PLOTLY_CFG);
  }
  renderTable($("tbl-trades"), r.trades || []);
}

/* ------------------------------ 模拟盘 ------------------------------ */
async function loadOrders() {
  try {
    const d = await api("/api/trade/orders?limit=30");
    renderTable($("tbl-orders"), d.rows || []);
  } catch (_) {}
  try {
    const s = await api("/api/trade/status");
    $("keys-status").textContent = s.configured ? "已配置密钥" : "未配置密钥（将使用本地 mock 单）";
  } catch (_) {}
  loadGuard();
}

async function loadGuard() {
  try {
    const g = await api("/api/trade/guard");
    const el = $("guard-status");
    const parts = [];
    if (g.halted) parts.push(`停机中：${g.halt_reason || ""}`);
    parts.push(`估算当日 PnL ${g.today_pnl ?? "—"} / 累计 ${g.cum_pnl ?? "—"} USDT`);
    parts.push(`权益 ${g.equity ?? "—"} · 回撤 ${((g.drawdown_pct || 0) * 100).toFixed(1)}%`
      + `（阈值 日亏 ${(g.max_daily_loss_pct * 100 || 5).toFixed(0)}% / 回撤 ${(g.max_total_drawdown_pct * 100 || 10).toFixed(0)}%）`);
    parts.push(g.ranging ? "当前判定：震荡市" : "当前判定：非震荡市");
    parts.push(`已了结 ${g.resolved ?? 0} 单（本地估算）`);
    el.textContent = parts.join(" · ");
    el.style.color = g.halted ? "#f85149" : "";
    $("btn-reset-halt").style.display = g.halted ? "" : "none";
  } catch (_) {}
}

/* ------------------------------ 事件绑定 ------------------------------ */
function bindSetting(id, key, parse = Number) {
  $(id).addEventListener("change", (e) => {
    const el = e.target;
    const v = el.type === "checkbox" ? el.checked : (el.type === "number" ? parse(el.value) : el.value);
    Settings.set(key, v);
    $("settings-json").textContent = JSON.stringify(Settings.cache, null, 2);
    toast("参数已保存到本地");
  });
}

function init() {
  // 页签
  bindSetting("set-sync-sec", "market_sync_seconds");
  bindSetting("set-fast-poll", "fast_poll_seconds");
  bindSetting("set-retrain-bars", "retrain_every_bars");
  bindSetting("set-auto-loop", "auto_market_loop");
  bindSetting("set-auto-retrain", "auto_retrain");
  bindSetting("set-use-1m", "use_1m_compose");
  bindSetting("set-show-engines", "show_dual_engines");
  bindSetting("train-model", "train_model", String);
  bindSetting("train-max-bars", "train_max_bars");
  bindSetting("train-trials", "train_trials");
  bindSetting("train-tune", "train_tune");
  bindSetting("train-source", "train_source", String);
  bindSetting("bt-model", "bt_model", String);
  bindSetting("bt-max-bars", "bt_max_bars");
  bindSetting("bt-min-conf", "bt_min_conf");
  bindSetting("bt-compound", "bt_compound");
  bindSetting("bt-synth", "bt_synth");
  bindSetting("auto-trade", "autonomous_trade");

  $("btn-refresh-chart").addEventListener("click", refreshChart);
  $("btn-manual-sync").addEventListener("click", async () => {
    try {
      const r = await api("/api/market/sync", { method: "POST" });
      toast(r.msg || ("同步任务 " + (r.job_id || "") + " 已提交"));
      setTimeout(pollStatus, 4000);
    } catch (e) { toast(e.message); }
  });
  $("btn-audit-csv").addEventListener("click", () => { window.open("/api/market/audit-csv", "_blank"); });

  $("btn-smoke").addEventListener("click", (e) =>
    runJob("smoke", {}, e.target, $("funding-result"), (r) => {
      renderTable($("tbl-smoke"), (r.checks || []).map((c) => c));
      toast(`自检 ${r.passed}/${r.total} 通过`);
    }));
  $("btn-funding").addEventListener("click", (e) =>
    runJob("funding", {}, e.target, $("funding-result"), (r) => {
      $("funding-result").textContent = r.msg || JSON.stringify(r);
    }));
  $("btn-backfill").addEventListener("click", (e) =>
    runJob("backfill", {}, e.target, $("backfill-progress"), (r) => {
      $("backfill-progress").textContent = `回填结束：新增 ${r.inserted ?? 0} 行`;
    }));
  $("btn-compose-1m").addEventListener("click", (e) =>
    runJob("compose1m", { pages: 4 }, e.target, $("backfill-progress"), (r) => {
      $("backfill-progress").textContent =
        `1m 合成完成：拉取 1m ${r.bars_1m ?? 0} 根 → 5m ${r.bars_5m ?? 0} 根，` +
        `新增 ${r.inserted ?? 0} · 近端刷新 ${r.refreshed_recent ?? 0}`;
    }));
  $("btn-load-table").addEventListener("click", async () => {
    try {
      const d = await api(`/api/data/table?name=${$("db-table").value}&limit=40`);
      renderTable($("tbl-db"), d.rows || []);
      if (d.error) toast(d.error);
    } catch (e) { toast(e.message); }
  });

  $("btn-train").addEventListener("click", (e) =>
    runJob("train", {
      model: $("train-model").value,
      max_bars: Number($("train-max-bars").value || 0),
      trials: Number($("train-trials").value || 8),
      tune: $("train-tune").checked,
      source: $("train-source").value,
    }, e.target, $("train-status"), showTrainResult));

  $("btn-retrain").addEventListener("click", (e) =>
    runJob("retrain", {}, e.target, $("retrain-status"), (r) => {
      if (r.status === "success") {
        $("retrain-status").textContent =
          `迭代完成 · 新权重 ${JSON.stringify(r.weights || r.calibrated_weights || [])}`;
      } else {
        $("retrain-status").textContent = r.msg || ("结果: " + (r.status || "unknown"));
      }
      pollStatus();
    }));

  $("btn-mine").addEventListener("click", (e) =>
    runJob("factor_mine", {}, e.target, $("mine-status"), (r) => {
      if (r.status === "ok") {
        const top = (r.top || []).map(t => `${t.label}:${t.ic_oos}`).join("  ");
        $("mine-status").textContent =
          `评估 ${r.evaluated} 个候选 · 激活 ${r.active} · 库共 ${r.library_total} · ${top}`;
      } else {
        $("mine-status").textContent = r.msg || r.status || "无结果（数据不足？）";
      }
    }));

  $("btn-backtest").addEventListener("click", (e) =>
    runJob("backtest", {
      model: $("bt-model").value,
      max_bars: Number($("bt-max-bars").value || 0),
      compound: $("bt-compound").checked,
      synth: $("bt-synth").checked,
      min_conf: Number($("bt-min-conf").value || 0.55),
    }, e.target, $("bt-status"), showBacktestResult));

  $("btn-save-keys").addEventListener("click", async () => {
    try {
      await api("/api/trade/credentials", {
        method: "POST",
        body: JSON.stringify({ api_key: $("okx-key").value, secret_key: $("okx-secret").value, passphrase: $("okx-pass").value }),
      });
      toast("密钥已保存到本地 .secrets/");
      loadOrders();
    } catch (e) { toast(e.message); }
  });
  $("btn-test-keys").addEventListener("click", async () => {
    try {
      await api("/api/trade/credentials", {
        method: "POST",
        body: JSON.stringify({ api_key: $("okx-key").value, secret_key: $("okx-secret").value, passphrase: $("okx-pass").value }),
      });
      const bal = await api("/api/trade/balance", { method: "POST" });
      $("balance-result").textContent = bal.status === "success"
        ? `连接成功 · 可用 ≈ ${fmt(bal.avail_usdt)} USDT`
        : "连接失败: " + (bal.msg || "");
    } catch (e) { toast(e.message); }
  });
  $("btn-clear-keys").addEventListener("click", async () => {
    try {
      await api("/api/trade/credentials", { method: "DELETE" });
      toast("已清除本地密钥");
      loadOrders();
    } catch (e) { toast(e.message); }
  });
  $("btn-test-order").addEventListener("click", async () => {
    try {
      const r = await api("/api/trade/test-order", {
        method: "POST", body: JSON.stringify({ side: $("test-side").value }),
      });
      $("order-result").textContent = r.msg || JSON.stringify(r);
      loadOrders();
    } catch (e) { toast(e.message); }
  });
  $("btn-refresh-orders").addEventListener("click", loadOrders);
  $("btn-reset-halt").addEventListener("click", async () => {
    try {
      await api("/api/trade/reset-halt", { method: "POST" });
      toast("停机状态已解除");
      loadGuard();
    } catch (e) { toast(e.message); }
  });
  $("btn-reset-settings").addEventListener("click", () => {
    localStorage.removeItem(LS_KEY);
    Settings.pending = { ...Settings.cache };
    fetch("/api/settings", { method: "PUT", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ patch: { n_future_bars: 1, auto_market_loop: true, market_sync_seconds: 90, retrain_every_bars: 48 } }) })
      .then(() => location.reload());
  });

  // 启动
  Settings.load().then(() => { pollStatus(); refreshChart(); loadComparison(); loadBias(); loadEngines(); loadSentiment(); LiveSignal.poll(); });
  setInterval(pollStatus, 5000);
  setInterval(loadEngines, 15000);
  setInterval(loadSentiment, 60000);
  setInterval(() => LiveSignal.poll(), 10000);   // 盘中信号每 10s 动态刷新
  setInterval(() => { $("clock").textContent = new Date().toLocaleTimeString("zh-CN", { hour12: false }); LiveSignal.renderRemain(); }, 1000);
  api("/api/health").then((h) => { $("db-meta").textContent = h.db; }).catch(() => {});
}

document.addEventListener("DOMContentLoaded", init);
