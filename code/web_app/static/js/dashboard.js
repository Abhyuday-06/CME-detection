/* SolarWatch Observatory Dashboard Controller */
(function () {
  'use strict';

  const STATE = {
    liveMode: true,
    livePaused: false,
    activeRange: 'live',
    pollTimer: null,
    forecastTimer: null,
    systemTimeObj: new Date(),
    latestTelemetry: null,
    forecastData: null,
    currentForecast: null,
    modelMetrics: null,
    activePlasmaMode: 'pressure', // 'pressure' | 'thermal'
    activeBenchmarkMetric: 'accuracy', // 'accuracy' | 'error'
    anomalyFilter: 'ALL',
    lastForecastFetchAt: 0
  };

  const COLORS = {
    bg: 'rgba(0,0,0,0)',
    grid: 'rgba(50, 72, 109, 0.35)',
    zeroLine: 'rgba(148, 163, 184, 0.25)',
    ink: '#CBD5E1',
    muted: '#94A3B8',
    sky: '#38BDF8',
    amber: '#F59E0B',
    violet: '#A78BFA',
    nominal: '#10B981',
    alert: '#F43F5E',
    teal: '#2DD4BF'
  };

  const PLOTLY_CONFIG = {
    responsive: true,
    displayModeBar: 'hover',
    displaylogo: false,
    modeBarButtonsToRemove: ['lasso2d', 'select2d', 'autoScale2d']
  };

  function getBaseLayout(extra) {
    return Object.assign({
      paper_bgcolor: COLORS.bg,
      plot_bgcolor: COLORS.bg,
      font: { family: "'IBM Plex Sans', system-ui, sans-serif", color: COLORS.ink, size: 12 },
      hovermode: 'x unified',
      hoverlabel: {
        bgcolor: '#182338',
        bordercolor: '#32486D',
        font: { family: "'JetBrains Mono', monospace", size: 11, color: '#F1F5F9' }
      },
      legend: {
        orientation: 'h',
        yanchor: 'bottom',
        y: 1.04,
        xanchor: 'left',
        x: 0,
        font: { size: 11, color: COLORS.ink }
      },
      margin: { t: 38, l: 52, r: 52, b: 36 }
    }, extra || {});
  }

  function showToast(message, variant) {
    const container = document.getElementById('toast-container');
    if (!container) return;
    const toast = document.createElement('div');
    toast.className = `obs-toast is-${variant || 'info'}`;
    toast.innerHTML = `<div class="d-flex justify-content-between align-items-start gap-2">
      <span>${escapeHtml(message)}</span>
      <button type="button" class="btn-close btn-close-white btn-sm" aria-label="Close" style="font-size:0.65rem;"></button>
    </div>`;
    toast.querySelector('button').addEventListener('click', () => toast.remove());
    container.appendChild(toast);
    setTimeout(() => { if (toast.parentNode) toast.remove(); }, 5500);
  }

  function escapeHtml(str) {
    if (str === null || str === undefined) return '';
    return String(str)
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;')
      .replace(/'/g, '&#39;');
  }

  function formatUtc(isoOrDate) {
    const d = new Date(isoOrDate);
    if (Number.isNaN(d.getTime())) return String(isoOrDate || '—');
    return d.toISOString().replace('T', ' ').slice(0, 16) + ' UTC';
  }

  function formatShortTime(isoOrDate) {
    const d = new Date(isoOrDate);
    if (Number.isNaN(d.getTime())) return String(isoOrDate || '—');
    return d.toISOString().slice(5, 16).replace('T', ' ');
  }

  function getGScale(kp) {
    const val = Number(kp) || 0;
    if (val >= 9) return { code: 'G5', label: 'G5 Extreme', cls: 'obs-badge-danger', color: COLORS.alert };
    if (val >= 8) return { code: 'G4', label: 'G4 Severe', cls: 'obs-badge-danger', color: COLORS.alert };
    if (val >= 7) return { code: 'G3', label: 'G3 Strong', cls: 'obs-badge-danger', color: COLORS.alert };
    if (val >= 6) return { code: 'G2', label: 'G2 Moderate', cls: 'obs-badge-warning', color: COLORS.amber };
    if (val >= 5) return { code: 'G1', label: 'G1 Minor Storm', cls: 'obs-badge-warning', color: COLORS.amber };
    if (val >= 4) return { code: 'ACT', label: 'Active (Kp 4)', cls: 'obs-badge-sky', color: COLORS.sky };
    return { code: 'G0', label: 'G0 Quiet', cls: 'obs-badge-nominal', color: COLORS.nominal };
  }

  function setText(id, val) {
    const el = document.getElementById(id);
    if (el) el.textContent = val;
  }

  function setHtml(id, val) {
    const el = document.getElementById(id);
    if (el) el.innerHTML = val;
  }

  function hideOverlay() {
    const overlay = document.getElementById('loading-overlay');
    if (overlay) {
      overlay.style.opacity = '0';
      overlay.style.pointerEvents = 'none';
      setTimeout(() => { if (overlay.parentNode) overlay.remove(); }, 350);
    }
  }

  // --- INITIALIZATION ---
  async function initDashboard() {
    try {
      const res = await fetch('/api/system-status');
      const status = await res.json();
      if (status.latest_data_time) {
        STATE.systemTimeObj = new Date(status.latest_data_time);
        setText('nav-anchor-time', formatUtc(status.latest_data_time));
        setText('system-status-label', 'Online');
        document.getElementById('system-status-dot').className = 'status-dot nominal live-pulse';
      } else if (status.error) {
        setText('system-status-label', 'DB Offline');
        document.getElementById('system-status-dot').className = 'status-dot danger';
        setText('nav-anchor-time', 'Connection unavailable');
        showToast('Telemetry database is currently unreachable: ' + status.error, 'warning');
      } else {
        setText('system-status-label', 'Awaiting Data');
        document.getElementById('system-status-dot').className = 'status-dot warning';
      }
    } catch (e) {
      setText('system-status-label', 'Degraded');
      document.getElementById('system-status-dot').className = 'status-dot warning';
    }

    // Launch initial fetches in parallel, then remove loader immediately once ready
    await Promise.allSettled([
      setTimeRange('live', document.getElementById('btn-live')),
      loadForecast(),
      loadAlerts(),
      loadSystemLogs(),
      loadModelMetrics(),
      loadAnalysisPlots()
    ]);

    hideOverlay();

    // Refresh forecast cleanly every 60s instead of every 3s
    STATE.forecastTimer = setInterval(loadForecast, 60000);
  }

  // --- TIMEFRAME CONTROL ---
  async function setTimeRange(range, btnElement) {
    STATE.activeRange = range;

    if (btnElement) {
      document.querySelectorAll('.obs-seg-btn[data-range]').forEach(b => b.classList.remove('active'));
      btnElement.classList.add('active');
    }

    if (STATE.pollTimer) {
      clearInterval(STATE.pollTimer);
      STATE.pollTimer = null;
    }

    const pauseBtn = document.getElementById('btn-live-pause');
    const liveBadge = document.getElementById('live-indicator');

    if (range === 'live') {
      STATE.liveMode = true;
      STATE.livePaused = false;
      if (pauseBtn) {
        pauseBtn.classList.remove('d-none');
        pauseBtn.innerHTML = '<i class="bi bi-pause-fill"></i> Pause';
      }
      if (liveBadge) liveBadge.style.display = 'inline-flex';
      await loadTelemetryLive();
      STATE.pollTimer = setInterval(() => {
        if (!STATE.livePaused) loadTelemetryLive();
      }, 3000);
    } else {
      STATE.liveMode = false;
      if (pauseBtn) pauseBtn.classList.add('d-none');
      if (liveBadge) liveBadge.style.display = 'none';

      const end = new Date(STATE.systemTimeObj);
      const start = new Date(STATE.systemTimeObj);
      if (range === '24h') start.setHours(start.getHours() - 24);
      else if (range === '7d') start.setDate(start.getDate() - 7);
      else if (range === '30d') start.setDate(start.getDate() - 30);
      else if (range === 'all') start.setFullYear(2000);

      await loadTelemetryHistorical(start.toISOString(), end.toISOString());
    }
  }

  function toggleLivePause() {
    if (!STATE.liveMode) return;
    STATE.livePaused = !STATE.livePaused;
    const btn = document.getElementById('btn-live-pause');
    const badge = document.getElementById('live-indicator');
    if (STATE.livePaused) {
      btn.innerHTML = '<i class="bi bi-play-fill"></i> Resume';
      badge.className = 'obs-badge obs-badge-warning';
      badge.innerHTML = '<span class="status-dot warning"></span> Paused';
    } else {
      btn.innerHTML = '<i class="bi bi-pause-fill"></i> Pause';
      badge.className = 'obs-badge obs-badge-nominal';
      badge.innerHTML = '<span class="status-dot nominal live-pulse"></span> Live 3s';
      loadTelemetryLive();
    }
  }

  async function loadTelemetryLive() {
    try {
      const res = await fetch('/api/telemetry?live=true');
      const data = await res.json();
      if (data.error || !data.time || !data.time.length) return;
      STATE.latestTelemetry = data;
      renderTelemetryView(data);
    } catch (e) {
      console.warn('Live telemetry poll error', e);
    }
  }

  async function loadTelemetryHistorical(start, end) {
    const loader = document.getElementById('chart-loader');
    if (loader) loader.style.display = 'flex';
    try {
      const res = await fetch(`/api/telemetry?start=${encodeURIComponent(start)}&end=${encodeURIComponent(end)}`);
      const data = await res.json();
      if (data.error) {
        showToast(data.error, 'warning');
        return;
      }
      if (!data.time || !data.time.length) {
        showToast('No telemetry records found in the selected time range.', 'warning');
        return;
      }
      STATE.latestTelemetry = data;
      renderTelemetryView(data);
    } catch (e) {
      showToast('Failed to fetch historical telemetry.', 'danger');
    } finally {
      if (loader) loader.style.display = 'none';
    }
  }

  // --- MAIN TELEMETRY RENDERER ---
  function renderTelemetryView(data) {
    const n = data.time.length;
    if (!n) return;

    const lastIdx = n - 1;
    const speeds = data.speed || [];
    const densities = data.density || [];
    const temps = data.temp || [];
    const kps = data.kp || [];
    const pdyns = data.pdyn && data.pdyn.length ? data.pdyn : speeds.map((v, i) => +(1.6726e-6 * (densities[i] || 0) * v * v).toFixed(2));
    const alphaRatios = data.alpha_ratio || [];
    const summary = data.summary || {};

    const stormCount = kps.filter(k => k >= 5.0).length;
    const elevatedCount = kps.filter(k => k >= 4.0 && k < 5.0).length;

    const speedVal = STATE.liveMode ? speeds[lastIdx] : (summary.speed_avg ?? (speeds.reduce((a, b) => a + b, 0) / n));
    const kpVal = STATE.liveMode ? kps[lastIdx] : (summary.kp_max ?? Math.max(...kps));
    const peakSpeed = summary.speed_max ?? Math.max(...speeds);
    const maxPdyn = summary.pdyn_max ?? Math.max(...pdyns);
    const avgDensity = summary.density_avg ?? (densities.reduce((a, b) => a + b, 0) / n);
    const lastTemp = temps[lastIdx] || 0;

    // Update KPI Cards
    setText('metric-speed', Math.round(speedVal));
    setText('metric-speed-context', STATE.liveMode ? 'Latest reading' : 'Period average');
    setText('metric-speed-peak', `Peak ${Math.round(peakSpeed)} km/s`);
    const speedStateEl = document.getElementById('metric-speed-badge');
    if (speedStateEl) {
      if (speedVal >= 600) {
        speedStateEl.className = 'obs-badge obs-badge-danger';
        speedStateEl.textContent = 'Extreme >600';
      } else if (speedVal >= 450) {
        speedStateEl.className = 'obs-badge obs-badge-warning';
        speedStateEl.textContent = 'CME Regime >450';
      } else {
        speedStateEl.className = 'obs-badge obs-badge-nominal';
        speedStateEl.textContent = 'Ambient <450';
      }
    }

    setText('metric-kp', Number(kpVal).toFixed(1));
    setText('metric-kp-context', STATE.liveMode ? 'Latest reading' : 'Period peak');
    const gScale = getGScale(kpVal);
    const kpBadge = document.getElementById('metric-kp-gscale');
    if (kpBadge) {
      kpBadge.className = `obs-badge ${gScale.cls}`;
      kpBadge.textContent = gScale.label;
    }
    const obsPct = summary.observed_kp_pct !== undefined ? `${summary.observed_kp_pct}% observed` : 'Merged Kp';
    setText('metric-kp-source', obsPct);

    setText('metric-alerts', stormCount);
    setText('metric-elevated-count', `${elevatedCount} active (Kp 4–4.9)`);

    // Secondary Physics Strip
    setText('strip-pdyn-max', `${Number(maxPdyn).toFixed(2)} nPa`);
    setText('strip-density-avg', `${Number(avgDensity).toFixed(2)} p/cm³`);
    setText('strip-thermal-latest', `${Math.round(lastTemp)} km/s`);
    setText('strip-window-span', `${formatShortTime(data.time[0])} → ${formatShortTime(data.time[lastIdx])} (${n} pts)`);

    // Chart 1: Kp Index vs Solar Wind Speed (with Storm Thresholds)
    const kpColors = kps.map(v => v >= 5 ? COLORS.alert : (v >= 4 ? COLORS.amber : COLORS.nominal));
    Plotly.react('liveKpChart', [
      {
        x: data.time,
        y: kps,
        name: 'Kp Index (0–9)',
        type: 'bar',
        marker: { color: kpColors, opacity: 0.85 },
        yaxis: 'y'
      },
      {
        x: data.time,
        y: speeds,
        name: 'Solar Wind Speed (km/s)',
        type: 'scatter',
        mode: 'lines',
        line: { color: COLORS.sky, width: 2 },
        yaxis: 'y2'
      }
    ], getBaseLayout({
      xaxis: { gridcolor: COLORS.grid, tickfont: { size: 10.5, color: COLORS.muted } },
      yaxis: {
        title: { text: 'Kp Index', font: { size: 11, color: COLORS.muted } },
        gridcolor: COLORS.grid,
        range: [0, 9],
        dtick: 1,
        tickfont: { size: 10.5, color: COLORS.muted }
      },
      yaxis2: {
        title: { text: 'Speed (km/s)', font: { size: 11, color: COLORS.sky } },
        overlaying: 'y',
        side: 'right',
        showgrid: false,
        tickfont: { size: 10.5, color: COLORS.sky }
      },
      shapes: [
        {
          type: 'rect', xref: 'paper', yref: 'y',
          x0: 0, x1: 1, y0: 5, y1: 9,
          fillcolor: 'rgba(244, 63, 94, 0.08)',
          line: { width: 0 },
          layer: 'below'
        },
        {
          type: 'line', xref: 'paper', yref: 'y',
          x0: 0, x1: 1, y0: 5, y1: 5,
          line: { color: 'rgba(244, 63, 94, 0.65)', width: 1.2, dash: 'dash' }
        }
      ],
      annotations: [
        {
          xref: 'paper', yref: 'y', x: 0.01, y: 5.25,
          text: 'G1 Storm Threshold (Kp 5.0)',
          showarrow: false,
          font: { size: 10, color: '#FB7185', family: "'IBM Plex Sans', sans-serif" },
          xanchor: 'left'
        }
      ]
    }), PLOTLY_CONFIG);

    // Chart 2: Plasma Dynamics (Switchable: Density & Pdyn OR Thermal Speed & Alpha/Proton Ratio)
    renderPlasmaChart(data, pdyns, alphaRatios);

    // Raw Parameter Snapshot + Recent 10-Row Rolling Stream
    renderRawTelemetryFeed(data, pdyns, alphaRatios);

    // Tab 1 of Event Center: Stream Anomalies
    renderStreamAnomalies(data, pdyns);

    // Physics Tab Analytics (Scatter & Severity Breakdown)
    renderPhysicsTabCharts(data, pdyns);
  }

  function renderPlasmaChart(data, pdyns, alphaRatios) {
    if (STATE.activePlasmaMode === 'thermal') {
      const hasAlpha = alphaRatios && alphaRatios.some(v => v !== null && v !== undefined && v > 0);
      const traces = [
        {
          x: data.time,
          y: data.temp,
          name: 'Thermal Speed (km/s)',
          type: 'scatter',
          mode: 'lines',
          line: { color: COLORS.amber, width: 2 },
          fill: 'tozeroy',
          fillcolor: 'rgba(245, 158, 11, 0.1)',
          yaxis: 'y'
        }
      ];
      const layoutExtra = {
        xaxis: { gridcolor: COLORS.grid, tickfont: { size: 10.5, color: COLORS.muted } },
        yaxis: {
          title: { text: 'Thermal Speed (km/s)', font: { size: 11, color: COLORS.amber } },
          gridcolor: COLORS.grid,
          tickfont: { size: 10.5, color: COLORS.muted }
        }
      };
      if (hasAlpha) {
        traces.push({
          x: data.time,
          y: alphaRatios,
          name: 'Alpha / Proton Ratio',
          type: 'scatter',
          mode: 'lines',
          line: { color: COLORS.teal, width: 1.8 },
          yaxis: 'y2'
        });
        layoutExtra.yaxis2 = {
          title: { text: 'Alpha / Proton Ratio', font: { size: 11, color: COLORS.teal } },
          overlaying: 'y',
          side: 'right',
          showgrid: false,
          tickfont: { size: 10.5, color: COLORS.teal }
        };
        layoutExtra.shapes = [{
          type: 'line', xref: 'paper', yref: 'y2',
          x0: 0, x1: 1, y0: 0.04, y1: 0.04,
          line: { color: 'rgba(244, 63, 94, 0.7)', width: 1.2, dash: 'dash' }
        }];
        layoutExtra.annotations = [{
          xref: 'paper', yref: 'y2', x: 0.01, y: 0.043,
          text: 'CME Driver Gas Threshold (0.04)',
          showarrow: false,
          font: { size: 10, color: '#FB7185' },
          xanchor: 'left'
        }];
      }
      Plotly.react('plasmaChart', traces, getBaseLayout(layoutExtra), PLOTLY_CONFIG);
      return;
    }

    // Default: Proton Density & Derived Dynamic Pressure
    Plotly.react('plasmaChart', [
      {
        x: data.time,
        y: data.density,
        name: 'Proton Density (p/cm³)',
        type: 'scatter',
        mode: 'lines',
        line: { color: COLORS.violet, width: 2 },
        fill: 'tozeroy',
        fillcolor: 'rgba(167, 139, 250, 0.12)',
        yaxis: 'y'
      },
      {
        x: data.time,
        y: pdyns,
        name: 'Dynamic Pressure Pdyn (nPa)',
        type: 'scatter',
        mode: 'lines',
        line: { color: COLORS.amber, width: 2 },
        yaxis: 'y2'
      }
    ], getBaseLayout({
      xaxis: { gridcolor: COLORS.grid, tickfont: { size: 10.5, color: COLORS.muted } },
      yaxis: {
        title: { text: 'Density (p/cm³)', font: { size: 11, color: COLORS.violet } },
        gridcolor: COLORS.grid,
        tickfont: { size: 10.5, color: COLORS.violet }
      },
      yaxis2: {
        title: { text: 'Pdyn (nPa)', font: { size: 11, color: COLORS.amber } },
        overlaying: 'y',
        side: 'right',
        showgrid: false,
        tickfont: { size: 10.5, color: COLORS.amber }
      },
      shapes: [{
        type: 'line', xref: 'paper', yref: 'y2',
        x0: 0, x1: 1, y0: 5, y1: 5,
        line: { color: 'rgba(245, 158, 11, 0.55)', width: 1.1, dash: 'dot' }
      }]
    }), PLOTLY_CONFIG);
  }

  function setPlasmaMode(mode, btn) {
    STATE.activePlasmaMode = mode;
    document.querySelectorAll('.plasma-mode-btn').forEach(b => b.classList.remove('active'));
    if (btn) btn.classList.add('active');
    if (STATE.latestTelemetry) {
      const d = STATE.latestTelemetry;
      const pdyns = d.pdyn && d.pdyn.length ? d.pdyn : d.speed.map((v, i) => +(1.6726e-6 * (d.density[i] || 0) * v * v).toFixed(2));
      renderPlasmaChart(d, pdyns, d.alpha_ratio || []);
    }
  }

  function renderRawTelemetryFeed(data, pdyns, alphaRatios) {
    const lastIdx = data.time.length - 1;
    const rSpeed = data.speed[lastIdx] || 0;
    const rDensity = data.density[lastIdx] || 0;
    const rTemp = data.temp[lastIdx] || 0;
    const rKp = data.kp[lastIdx] || 0;
    const rPdyn = pdyns[lastIdx] || 0;
    const rAlpha = alphaRatios[lastIdx];

    setText('raw-speed', `${Math.round(rSpeed)} km/s`);
    setText('raw-density', `${rDensity.toFixed(2)} p/cm³`);
    setText('raw-temp', `${Math.round(rTemp)} km/s`);
    setText('raw-pdyn', `${Number(rPdyn).toFixed(2)} nPa`);
    setText('raw-alpha', rAlpha !== null && rAlpha !== undefined ? rAlpha.toFixed(3) : '—');
    setText('raw-kp', rKp.toFixed(1));

    const gScale = getGScale(rKp);
    setHtml('raw-status', `<span class="obs-badge ${gScale.cls}">${gScale.label}</span>`);

    // Rolling last 10 telemetry rows
    const tbody = document.getElementById('rolling-feed-body');
    if (!tbody) return;
    const rows = [];
    const minIdx = Math.max(0, lastIdx - 9);
    for (let i = lastIdx; i >= minIdx; i--) {
      const k = data.kp[i] || 0;
      const gs = getGScale(k);
      const aVal = alphaRatios[i];
      rows.push(`<tr>
        <td class="font-mono small text-muted-slate">${formatShortTime(data.time[i])}</td>
        <td class="font-mono">${Math.round(data.speed[i] || 0)}</td>
        <td class="font-mono">${(data.density[i] || 0).toFixed(1)}</td>
        <td class="font-mono">${Number(pdyns[i] || 0).toFixed(2)}</td>
        <td class="font-mono">${aVal !== null && aVal !== undefined ? aVal.toFixed(3) : '—'}</td>
        <td class="font-mono fw-semibold">${k.toFixed(1)}</td>
        <td><span class="obs-badge ${gs.cls}">${gs.code}</span></td>
      </tr>`);
    }
    tbody.innerHTML = rows.join('');
  }

  function renderStreamAnomalies(data, pdyns) {
    const tableBody = document.getElementById('alert-table-body');
    if (!tableBody) return;

    const anomalies = [];
    for (let i = data.kp.length - 1; i >= 0 && anomalies.length < 40; i--) {
      const kp = data.kp[i] || 0;
      const speed = data.speed[i] || 0;
      const density = data.density[i] || 0;
      const pdyn = pdyns[i] || 0;

      if (kp >= 3.5 || speed > 500 || density > 12 || pdyn > 5) {
        let sev, badgeCls, trig, meas, note;
        if (kp >= 5.0) {
          sev = 'HIGH'; badgeCls = 'obs-badge-danger';
          trig = 'Geomagnetic Kp'; meas = `${kp.toFixed(1)} Kp`;
          note = kp >= 6 ? 'G2+ storm level activity detected' : 'G1 storm threshold reached';
        } else if (kp >= 4.0) {
          sev = 'ELEVATED'; badgeCls = 'obs-badge-warning';
          trig = 'Geomagnetic Kp'; meas = `${kp.toFixed(1)} Kp`;
          note = 'Active geomagnetic conditions';
        } else if (speed > 500) {
          sev = speed > 600 ? 'HIGH' : 'ELEVATED';
          badgeCls = speed > 600 ? 'obs-badge-danger' : 'obs-badge-warning';
          trig = 'Solar Wind Speed'; meas = `${Math.round(speed)} km/s`;
          note = speed > 600 ? 'High-speed CME stream (>600 km/s)' : 'Elevated solar wind (>500 km/s)';
        } else if (pdyn > 5) {
          sev = pdyn > 10 ? 'HIGH' : 'ELEVATED';
          badgeCls = pdyn > 10 ? 'obs-badge-danger' : 'obs-badge-warning';
          trig = 'Dynamic Pressure'; meas = `${pdyn.toFixed(2)} nPa`;
          note = 'Elevated solar wind ram pressure';
        } else if (density > 12) {
          sev = density > 20 ? 'HIGH' : 'ELEVATED';
          badgeCls = density > 20 ? 'obs-badge-danger' : 'obs-badge-warning';
          trig = 'Proton Density'; meas = `${density.toFixed(1)} p/cm³`;
          note = 'Dense plasma sheath detected';
        } else {
          sev = 'MODERATE'; badgeCls = 'obs-badge-sky';
          trig = 'Combined State'; meas = `Kp ${kp.toFixed(1)}`;
          note = 'Parameters approaching storm watch';
        }
        anomalies.push({ time: data.time[i], sev, badgeCls, trig, meas, note });
      }
    }

    const filtered = STATE.anomalyFilter === 'ALL'
      ? anomalies
      : anomalies.filter(a => a.sev === STATE.anomalyFilter);

    setText('anomaly-badge-count', anomalies.length);

    if (!filtered.length) {
      tableBody.innerHTML = '<tr><td colspan="5" class="text-center text-muted-slate py-4">No threshold anomalies detected in this timeframe.</td></tr>';
      return;
    }

    tableBody.innerHTML = filtered.slice(0, 20).map(a => `<tr>
      <td class="font-mono small text-secondary-slate">${formatUtc(a.time)}</td>
      <td><span class="obs-badge ${a.badgeCls}">${a.sev}</span></td>
      <td>${escapeHtml(a.trig)}</td>
      <td class="font-mono fw-semibold">${escapeHtml(a.meas)}</td>
      <td class="text-secondary-slate">${escapeHtml(a.note)}</td>
    </tr>`).join('');
  }

  function setAnomalyFilter(filter, btn) {
    STATE.anomalyFilter = filter;
    document.querySelectorAll('.anomaly-filter-btn').forEach(b => b.classList.remove('active'));
    if (btn) btn.classList.add('active');
    if (STATE.latestTelemetry) {
      const d = STATE.latestTelemetry;
      const pdyns = d.pdyn && d.pdyn.length ? d.pdyn : d.speed.map((v, i) => +(1.6726e-6 * (d.density[i] || 0) * v * v).toFixed(2));
      renderStreamAnomalies(d, pdyns);
    }
  }

  // --- FORECAST ---
  async function loadForecast() {
    try {
      const res = await fetch('/api/forecast');
      const data = await res.json();
      if (data.error || !data.predictions || !data.predictions.length) {
        setText('metric-forecast', 'N/A');
        setText('forecast-reason', data.error || 'Forecast waiting on 24h telemetry window.');
        return;
      }

      STATE.forecastData = data;
      STATE.currentForecast = data.predictions[0];

      const kp1h = data.predictions[0].kp;
      const kpPeak6h = Math.max(...data.predictions.map(p => p.kp));
      setText('metric-forecast', kp1h.toFixed(1));
      setText('metric-forecast-peak', `6h Peak: ${kpPeak6h.toFixed(1)} Kp`);

      const gScale = getGScale(kp1h);
      const fcBadge = document.getElementById('metric-forecast-gscale');
      if (fcBadge) {
        fcBadge.className = `obs-badge ${gScale.cls}`;
        fcBadge.textContent = gScale.label;
      }

      setText('forecast-reason', data.reason || '');

      // Driver telemetry chips inside Forecast card
      if (data.current_speed !== undefined) {
        setText('fc-driver-speed', `${Math.round(data.current_speed)} km/s (${data.speed_trend_6h >= 0 ? '+' : ''}${Math.round(data.speed_trend_6h)})`);
        setText('fc-driver-density', `${Number(data.current_density).toFixed(1)} p/cm³`);
        setText('fc-driver-pdyn', `${Number(data.current_pdyn).toFixed(2)} nPa`);
        setText('fc-model-mode', data.model_active ? 'LSTM 24h + Physics Blend' : 'Physics Heuristic');
      }

      // Pre-populate RLHF modal
      const fbPredField = document.getElementById('fb-ai-pred');
      if (fbPredField) {
        fbPredField.value = `Kp ${kp1h.toFixed(1)} (+1h for ${formatUtc(data.predictions[0].time)})`;
      }

      // Anchor T+0 -> +1h .. +6h
      const xVals = [];
      const yVals = [];
      if (data.last_observed_time && data.last_observed_kp !== undefined) {
        xVals.push(data.last_observed_time);
        yVals.push(data.last_observed_kp);
      }
      data.predictions.forEach(p => {
        xVals.push(p.time);
        yVals.push(p.kp);
      });

      const markerColors = yVals.map(v => getGScale(v).color);
      Plotly.react('forecastKpChart', [
        {
          x: xVals,
          y: yVals,
          name: 'Predicted Kp',
          type: 'scatter',
          mode: 'lines+markers+text',
          text: yVals.map((v, idx) => idx === 0 && data.last_observed_kp !== undefined ? `${v.toFixed(1)} (T+0)` : v.toFixed(1)),
          textposition: 'top center',
          textfont: { family: "'JetBrains Mono', monospace", size: 10, color: '#F1F5F9' },
          line: { color: COLORS.amber, width: 2.5, shape: 'spline' },
          marker: { size: 9, color: markerColors, line: { color: '#0B111E', width: 1.5 } },
          fill: 'tozeroy',
          fillcolor: 'rgba(245, 158, 11, 0.08)'
        }
      ], getBaseLayout({
        showlegend: false,
        margin: { t: 22, l: 44, r: 16, b: 36 },
        xaxis: { gridcolor: COLORS.grid, tickfont: { size: 10, color: COLORS.muted } },
        yaxis: {
          title: { text: 'Expected Kp', font: { size: 11, color: COLORS.muted } },
          gridcolor: COLORS.grid,
          range: [0, 9],
          dtick: 1,
          tickfont: { size: 10.5, color: COLORS.muted }
        },
        shapes: [
          { type: 'rect', xref: 'paper', yref: 'y', x0: 0, x1: 1, y0: 4, y1: 5, fillcolor: 'rgba(56, 189, 248, 0.06)', line: { width: 0 }, layer: 'below' },
          { type: 'rect', xref: 'paper', yref: 'y', x0: 0, x1: 1, y0: 5, y1: 7, fillcolor: 'rgba(245, 158, 11, 0.08)', line: { width: 0 }, layer: 'below' },
          { type: 'rect', xref: 'paper', yref: 'y', x0: 0, x1: 1, y0: 7, y1: 9, fillcolor: 'rgba(244, 63, 94, 0.1)', line: { width: 0 }, layer: 'below' },
          { type: 'line', xref: 'paper', yref: 'y', x0: 0, x1: 1, y0: 5, y1: 5, line: { color: 'rgba(244, 63, 94, 0.65)', width: 1, dash: 'dash' } }
        ],
        annotations: [
          { xref: 'paper', yref: 'y', x: 0.99, y: 5.25, text: 'G1 Storm (Kp 5)', showarrow: false, xanchor: 'right', font: { size: 9.5, color: '#FBBF24' } },
          { xref: 'paper', yref: 'y', x: 0.99, y: 7.25, text: 'G3 Strong (Kp 7)', showarrow: false, xanchor: 'right', font: { size: 9.5, color: '#FB7185' } }
        ]
      }), PLOTLY_CONFIG);
    } catch (e) {
      console.error('Forecast error', e);
    }
  }

  // --- DB ALERTS & SYSTEM LOGS ---
  async function loadAlerts() {
    try {
      const res = await fetch('/api/alerts');
      const data = await res.json();
      if (data.error) return;

      setText('metric-db-alerts-total', `${data.total ?? 0} total DB alerts`);
      setText('db-alerts-badge-count', data.recent ? data.recent.length : 0);

      const tbody = document.getElementById('db-alerts-body');
      if (!tbody) return;
      if (!data.recent || !data.recent.length) {
        tbody.innerHTML = '<tr><td colspan="4" class="text-center text-muted-slate py-4">No persisted alerts found.</td></tr>';
        return;
      }

      tbody.innerHTML = data.recent.map(a => {
        const sev = String(a.severity || 'INFO').toUpperCase();
        const cls = sev === 'HIGH' ? 'obs-badge-danger' : (sev === 'MEDIUM' || sev === 'ELEVATED' ? 'obs-badge-warning' : 'obs-badge-sky');
        return `<tr>
          <td class="font-mono small text-secondary-slate">${formatUtc(a.generated_at)}</td>
          <td><span class="obs-badge ${cls}">${escapeHtml(sev)}</span></td>
          <td class="small">${escapeHtml(a.source || 'Pipeline')}</td>
          <td class="text-secondary-slate">${escapeHtml(a.message)}</td>
        </tr>`;
      }).join('');
    } catch (e) {
      console.warn('Alerts load error', e);
    }
  }

  async function loadSystemLogs() {
    try {
      const res = await fetch('/api/system-logs');
      const data = await res.json();
      const tbody = document.getElementById('system-logs-body');
      if (!tbody) return;
      if (!data.logs || !data.logs.length) {
        tbody.innerHTML = '<tr><td colspan="4" class="text-center text-muted-slate py-4">No pipeline logs recorded yet.</td></tr>';
        return;
      }
      setText('syslogs-badge-count', data.logs.length);
      tbody.innerHTML = data.logs.map(l => {
        const st = String(l.status || 'INFO').toUpperCase();
        const cls = st === 'SUCCESS' ? 'obs-badge-nominal' : (st === 'ERROR' || st === 'FAILED' ? 'obs-badge-danger' : 'obs-badge-sky');
        return `<tr>
          <td class="font-mono small text-secondary-slate">${formatUtc(l.timestamp)}</td>
          <td class="font-mono small">${escapeHtml(l.service)}</td>
          <td><span class="obs-badge ${cls}">${escapeHtml(st)}</span></td>
          <td class="text-secondary-slate">${escapeHtml(l.message)}</td>
        </tr>`;
      }).join('');
    } catch (e) {
      console.warn('System logs load error', e);
    }
  }

  // --- TELEMETRY PHYSICS ANALYTICS (Scatter + Kp Distribution) ---
  function renderPhysicsTabCharts(data, pdyns) {
    const speeds = data.speed || [];
    const densities = data.density || [];
    const kps = data.kp || [];
    if (!speeds.length) return;

    // 1. Speed vs Density Phase Space colored by Kp
    Plotly.react('phaseScatterChart', [{
      x: speeds,
      y: densities,
      mode: 'markers',
      type: 'scatter',
      name: 'Telemetry Samples',
      text: kps.map((k, i) => `Kp: ${k.toFixed(1)}<br>Pdyn: ${Number(pdyns[i] || 0).toFixed(2)} nPa`),
      marker: {
        size: kps.map(k => k >= 5 ? 9 : 6),
        color: kps,
        colorscale: [
          [0, '#10B981'],
          [0.45, '#38BDF8'],
          [0.6, '#F59E0B'],
          [1, '#F43F5E']
        ],
        cmin: 0,
        cmax: 9,
        colorbar: {
          title: { text: 'Kp', font: { size: 11, color: COLORS.ink } },
          tickfont: { size: 10, color: COLORS.muted },
          thickness: 12
        },
        opacity: 0.82
      }
    }], getBaseLayout({
      showlegend: false,
      hovermode: 'closest',
      margin: { t: 24, l: 52, r: 24, b: 42 },
      xaxis: {
        title: { text: 'Solar Wind Speed (km/s)', font: { size: 11, color: COLORS.muted } },
        gridcolor: COLORS.grid,
        tickfont: { size: 10.5, color: COLORS.muted }
      },
      yaxis: {
        title: { text: 'Proton Density (p/cm³)', font: { size: 11, color: COLORS.muted } },
        gridcolor: COLORS.grid,
        tickfont: { size: 10.5, color: COLORS.muted }
      },
      shapes: [{
        type: 'line', xref: 'x', yref: 'paper',
        x0: 450, x1: 450, y0: 0, y1: 1,
        line: { color: 'rgba(245, 158, 11, 0.7)', width: 1.2, dash: 'dash' }
      }],
      annotations: [{
        xref: 'x', yref: 'paper', x: 455, y: 0.96,
        text: '450 km/s CME Threshold', showarrow: false, xanchor: 'left',
        font: { size: 10, color: '#FBBF24' }
      }]
    }), PLOTLY_CONFIG);

    // 2. Kp Severity Distribution Breakdown
    const buckets = [
      { label: 'G0 Quiet (<4)', count: 0, color: COLORS.nominal },
      { label: 'Active (4–4.9)', count: 0, color: COLORS.sky },
      { label: 'G1 Minor (5–5.9)', count: 0, color: COLORS.amber },
      { label: 'G2 Moderate (6–6.9)', count: 0, color: '#FB923C' },
      { label: 'G3–G5 Strong (7+)', count: 0, color: COLORS.alert }
    ];
    kps.forEach(k => {
      if (k < 4) buckets[0].count++;
      else if (k < 5) buckets[1].count++;
      else if (k < 6) buckets[2].count++;
      else if (k < 7) buckets[3].count++;
      else buckets[4].count++;
    });

    const total = kps.length || 1;
    Plotly.react('kpDistributionChart', [{
      y: buckets.map(b => b.label),
      x: buckets.map(b => +((b.count / total) * 100).toFixed(1)),
      text: buckets.map(b => `${b.count} (${((b.count / total) * 100).toFixed(1)}%)`),
      textposition: 'auto',
      textfont: { family: "'JetBrains Mono', monospace", size: 10.5, color: '#F1F5F9' },
      type: 'bar',
      orientation: 'h',
      marker: { color: buckets.map(b => b.color), opacity: 0.88 }
    }], getBaseLayout({
      showlegend: false,
      margin: { t: 20, l: 130, r: 24, b: 40 },
      xaxis: {
        title: { text: 'Share of Timeframe (%)', font: { size: 11, color: COLORS.muted } },
        gridcolor: COLORS.grid,
        range: [0, 105],
        tickfont: { size: 10.5, color: COLORS.muted }
      },
      yaxis: {
        autorange: 'reversed',
        tickfont: { size: 11, color: COLORS.ink }
      }
    }), PLOTLY_CONFIG);
  }

  // --- MODEL METRICS & DATA FUSION ---
  async function loadModelMetrics() {
    try {
      const res = await fetch('/api/model-metrics');
      const data = await res.json();
      STATE.modelMetrics = data;

      // Update secondary strip KPIs
      if (data.dashboard_model && data.dashboard_model.best_1h_accuracy) {
        setText('strip-model-acc', `${Number(data.dashboard_model.best_1h_accuracy).toFixed(1)}% (1h ±1 Kp)`);
      } else if (data.comparison_results && data.comparison_results.length) {
        const best = data.comparison_results.reduce((a, b) => (a.accuracy_within_1 || 0) > (b.accuracy_within_1 || 0) ? a : b);
        setText('strip-model-acc', `${(best.accuracy_within_1 || 0).toFixed(1)}% (${best.model})`);
      }

      if (data.fusion_report && data.fusion_report.fused_dataset) {
        setText('fusion-total-rows', Number(data.fusion_report.fused_dataset.total_rows || 0).toLocaleString());
        setText('fusion-total-features', data.fusion_report.fused_dataset.total_features || '—');
      }

      renderBenchmarkCharts();
      renderFusionCharts();
    } catch (e) {
      console.error('Model metrics error', e);
    }
  }

  function setBenchmarkMetric(mode, btn) {
    STATE.activeBenchmarkMetric = mode;
    document.querySelectorAll('.bench-mode-btn').forEach(b => b.classList.remove('active'));
    if (btn) btn.classList.add('active');
    renderBenchmarkCharts();
  }

  function renderBenchmarkCharts() {
    const data = STATE.modelMetrics;
    if (!data) return;

    const comp = data.comparison_results || [];
    if (comp.length) {
      const names = comp.map(m => m.model);
      let traces;
      let yTitle;

      if (STATE.activeBenchmarkMetric === 'error') {
        yTitle = 'Error / Variance Score';
        traces = [
          { x: names, y: comp.map(m => +(m.rmse || 0).toFixed(3)), name: 'RMSE (Lower better)', type: 'bar', marker: { color: COLORS.alert } },
          { x: names, y: comp.map(m => +(m.mae || 0).toFixed(3)), name: 'MAE (Lower better)', type: 'bar', marker: { color: COLORS.sky } },
          { x: names, y: comp.map(m => +(m.r2 || 0).toFixed(3)), name: 'R² Score (Higher better)', type: 'bar', marker: { color: COLORS.nominal } }
        ];
      } else {
        yTitle = 'Accuracy (%)';
        traces = [
          { x: names, y: comp.map(m => +(m.accuracy_within_05 || 0).toFixed(1)), name: '±0.5 Kp', type: 'bar', marker: { color: COLORS.nominal } },
          { x: names, y: comp.map(m => +(m.accuracy_within_1 || 0).toFixed(1)), name: '±1.0 Kp', type: 'bar', marker: { color: COLORS.sky } },
          { x: names, y: comp.map(m => +(m.accuracy_within_15 || 0).toFixed(1)), name: '±1.5 Kp', type: 'bar', marker: { color: COLORS.amber } }
        ];
      }

      Plotly.react('modelComparisonChart', traces, getBaseLayout({
        barmode: 'group',
        xaxis: { tickfont: { size: 11, color: COLORS.ink } },
        yaxis: {
          title: { text: yTitle, font: { size: 11, color: COLORS.muted } },
          gridcolor: COLORS.grid,
          range: STATE.activeBenchmarkMetric === 'accuracy' ? [50, 102] : [0, 1],
          tickfont: { size: 10.5, color: COLORS.muted }
        }
      }), PLOTLY_CONFIG);

      // Populate benchmark table
      const tbody = document.getElementById('benchmark-table-body');
      if (tbody) {
        const bestAcc = Math.max(...comp.map(m => m.accuracy_within_1 || 0));
        const bestR2 = Math.max(...comp.map(m => m.r2 || 0));
        tbody.innerHTML = comp.map(m => {
          const isBestAcc = (m.accuracy_within_1 || 0) === bestAcc;
          const isBestR2 = (m.r2 || 0) === bestR2;
          return `<tr>
            <td class="fw-semibold">${escapeHtml(m.model)} ${isBestR2 ? '<span class="obs-badge obs-badge-nominal ms-1">Top R²</span>' : ''} ${isBestAcc ? '<span class="obs-badge obs-badge-sky ms-1">Top ±1 Kp</span>' : ''}</td>
            <td class="font-mono">${(m.rmse || 0).toFixed(3)}</td>
            <td class="font-mono">${(m.mae || 0).toFixed(3)}</td>
            <td class="font-mono fw-semibold">${(m.r2 || 0).toFixed(3)}</td>
            <td class="font-mono">${(m.accuracy_within_05 || 0).toFixed(1)}%</td>
            <td class="font-mono fw-semibold">${(m.accuracy_within_1 || 0).toFixed(1)}%</td>
            <td class="font-mono">${(m.accuracy_within_15 || 0).toFixed(1)}%</td>
          </tr>`;
        }).join('');
      }
    }

    // Horizon 1h-6h performance from dashboard_model_metrics.json
    const dash = data.dashboard_model;
    if (dash && dash.per_hour_metrics) {
      const horizons = Object.keys(dash.per_hour_metrics);
      const accs = horizons.map(h => +(dash.per_hour_metrics[h].accuracy || 0).toFixed(1));
      const r2s = horizons.map(h => +(dash.per_hour_metrics[h].r2 || 0).toFixed(3));
      const maes = horizons.map(h => +(dash.per_hour_metrics[h].mae || 0).toFixed(3));

      Plotly.react('horizonMetricsChart', [
        {
          x: horizons.map(h => h.replace('kp', 'Kp')),
          y: accs,
          name: 'Accuracy ±1 Kp (%)',
          type: 'scatter',
          mode: 'lines+markers',
          line: { color: COLORS.nominal, width: 2.5 },
          marker: { size: 8, color: COLORS.nominal },
          yaxis: 'y'
        },
        {
          x: horizons.map(h => h.replace('kp', 'Kp')),
          y: r2s,
          name: 'R² Score',
          type: 'scatter',
          mode: 'lines+markers',
          line: { color: COLORS.sky, width: 2, dash: 'dot' },
          marker: { size: 7, color: COLORS.sky },
          yaxis: 'y2'
        }
      ], getBaseLayout({
        xaxis: { tickfont: { size: 11, color: COLORS.ink } },
        yaxis: {
          title: { text: 'Accuracy ±1 Kp (%)', font: { size: 11, color: COLORS.nominal } },
          gridcolor: COLORS.grid,
          range: [85, 100],
          tickfont: { size: 10.5, color: COLORS.nominal }
        },
        yaxis2: {
          title: { text: 'R² Score', font: { size: 11, color: COLORS.sky } },
          overlaying: 'y',
          side: 'right',
          showgrid: false,
          range: [0.5, 1.0],
          tickfont: { size: 10.5, color: COLORS.sky }
        }
      }), PLOTLY_CONFIG);

      if (dash.feature_names && dash.feature_names.length) {
        setHtml('dashboard-features-list', dash.feature_names.map(f =>
          `<span class="obs-badge obs-badge-neutral font-mono">${escapeHtml(f)}</span>`
        ).join(' '));
      }

      const lvs = data.live_vs_static;
      if (lvs && lvs.STATIC && lvs.LIVE) {
        setText('lvs-static-lstm', `${(lvs.STATIC.lstm.accuracy_within_1 || 0).toFixed(1)}% (R² ${(lvs.STATIC.lstm.r2 || 0).toFixed(3)})`);
        setText('lvs-live-xgb', `${(lvs.LIVE.xgboost.accuracy_within_1 || 0).toFixed(1)}% (R² ${(lvs.LIVE.xgboost.r2 || 0).toFixed(3)})`);
      }
    }
  }

  function renderFusionCharts() {
    const fusion = STATE.modelMetrics && STATE.modelMetrics.fusion_report;
    if (!fusion) return;

    const uHours = fusion.unique_hours || {};
    const overlaps = fusion.overlaps || {};
    const cats = ['Aditya-L1 Hours', 'DSCOVR/OMNI Hours', 'Kp Index Hours', 'DSCOVR ∩ Kp', 'All 3 Sources'];
    const vals = [
      uHours.aditya_l1 || 0,
      uHours.dscovr_omni || 0,
      uHours.kp_index || 0,
      overlaps.dscovr_kp || 0,
      overlaps.all_three || 0
    ];

    Plotly.react('fusionCoverageChart', [{
      x: cats,
      y: vals,
      type: 'bar',
      text: vals.map(v => v.toLocaleString() + 'h'),
      textposition: 'auto',
      textfont: { family: "'JetBrains Mono', monospace", size: 10.5, color: '#F1F5F9' },
      marker: { color: [COLORS.amber, COLORS.sky, COLORS.nominal, COLORS.violet, COLORS.teal] }
    }], getBaseLayout({
      showlegend: false,
      margin: { t: 24, l: 52, r: 20, b: 56 },
      xaxis: { tickfont: { size: 10.5, color: COLORS.ink } },
      yaxis: {
        title: { text: 'Hourly Observations', font: { size: 11, color: COLORS.muted } },
        gridcolor: COLORS.grid,
        tickfont: { size: 10.5, color: COLORS.muted }
      }
    }), PLOTLY_CONFIG);

    const missing = fusion.missing_data_report || {};
    const cols = Object.keys(missing);
    if (cols.length) {
      Plotly.react('imputationChart', [
        {
          y: cols,
          x: cols.map(c => missing[c].pct_missing_before || 0),
          name: 'Missing Before Imputation (%)',
          type: 'bar',
          orientation: 'h',
          marker: { color: COLORS.alert, opacity: 0.85 }
        },
        {
          y: cols,
          x: cols.map(c => missing[c].pct_missing_after || 0),
          name: 'Missing After Pipeline (%)',
          type: 'bar',
          orientation: 'h',
          marker: { color: COLORS.nominal, opacity: 0.9 }
        }
      ], getBaseLayout({
        barmode: 'group',
        margin: { t: 38, l: 130, r: 24, b: 36 },
        xaxis: {
          title: { text: 'Missing Share (%)', font: { size: 11, color: COLORS.muted } },
          gridcolor: COLORS.grid,
          range: [0, 105],
          tickfont: { size: 10.5, color: COLORS.muted }
        },
        yaxis: { autorange: 'reversed', tickfont: { family: "'JetBrains Mono', monospace", size: 10.5, color: COLORS.ink } }
      }), PLOTLY_CONFIG);
    }

    // Source Records summary cards
    const src = fusion.source_records || {};
    setText('fusion-aditya-count', (src.aditya_l1 || 0).toLocaleString());
    setText('fusion-dscovr-count', (src.dscovr_omni || 0).toLocaleString());
    setText('fusion-kp-count', (src.kp_index || 0).toLocaleString());
  }

  // --- RESEARCH PLOTS GALLERY ---
  async function loadAnalysisPlots() {
    const gallery = document.getElementById('research-plots-gallery');
    if (!gallery) return;
    try {
      const res = await fetch('/api/analysis-plots');
      const data = await res.json();
      const allPlots = [
        ...(data.model || []).map(p => Object.assign({ group: 'Model Output' }, p)),
        ...(data.eda || []).map(p => Object.assign({ group: 'EDA' }, p))
      ];
      if (!allPlots.length) {
        gallery.innerHTML = '<div class="text-muted-slate small">No pre-generated scientific figures found.</div>';
        return;
      }
      gallery.innerHTML = allPlots.map(p => `
        <div class="col-sm-6 col-md-4 col-xl-3">
          <button type="button" class="obs-panel p-2 text-start w-100 h-100 border-0 bg-transparent plot-thumb-btn"
                  data-plot-url="${escapeHtml(p.url)}"
                  data-plot-title="${escapeHtml(p.title)}"
                  data-plot-group="${escapeHtml(p.group)}">
            <div class="obs-panel p-2 h-100 d-flex flex-column justify-content-between">
              <img src="${escapeHtml(p.url)}" alt="${escapeHtml(p.title)}" class="img-fluid rounded mb-2" loading="lazy" style="max-height:135px; object-fit:cover; width:100%; background:#fff;">
              <div>
                <div class="text-muted-slate" style="font-size:0.7rem;">${escapeHtml(p.group)}</div>
                <div class="small fw-semibold text-light">${escapeHtml(p.title)}</div>
              </div>
            </div>
          </button>
        </div>
      `).join('');

      gallery.querySelectorAll('.plot-thumb-btn').forEach(btn => {
        btn.addEventListener('click', () => {
          openPlotModal(btn.dataset.plotUrl, btn.dataset.plotTitle, btn.dataset.plotGroup);
        });
      });
    } catch (e) {
      gallery.innerHTML = '<div class="text-muted-slate small">Unable to load analysis plots.</div>';
    }
  }

  function openPlotModal(url, title, group) {
    setText('plot-modal-title', `${group}: ${title}`);
    const img = document.getElementById('plot-modal-img');
    if (img) img.src = url;
    bootstrap.Modal.getOrCreateInstance(document.getElementById('plotLightboxModal')).show();
  }

  // --- PLOTLY RESIZE ON TAB CHANGE ---
  function handleTabSwitch() {
    requestAnimationFrame(() => {
      ['liveKpChart', 'plasmaChart', 'forecastKpChart', 'phaseScatterChart',
       'kpDistributionChart', 'modelComparisonChart', 'horizonMetricsChart',
       'fusionCoverageChart', 'imputationChart'].forEach(id => {
        const el = document.getElementById(id);
        if (el && el.data && el.offsetParent !== null) {
          Plotly.Plots.resize(el);
        }
      });
    });
  }

  document.addEventListener('shown.bs.tab', () => {
    handleTabSwitch();
  });

  // --- ACTIONS (NOTIFY, FEEDBACK, INGEST, SCRIPTS, CME HISTORY) ---
  async function notifyAuthorities() {
    if (!STATE.currentForecast || STATE.currentForecast.kp === undefined) {
      showToast('Forecast data is not ready yet. Please wait a moment.', 'warning');
      return;
    }
    const kpVal = STATE.currentForecast.kp.toFixed(1);
    if (!confirm(`Initiate emergency notification sequence for predicted Kp ${kpVal}?`)) return;

    try {
      const res = await fetch('/api/notify', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ kp: kpVal })
      });
      const data = await res.json();
      showToast(data.message || 'Alert notification dispatched.', 'success');
    } catch (e) {
      showToast('Communication error while dispatching notification.', 'danger');
    }
  }

  async function submitFeedback() {
    if (!STATE.currentForecast || !STATE.forecastData) {
      showToast('Forecast data is not yet available.', 'warning');
      return;
    }
    const corrected = document.getElementById('fb-human-pred').value;
    const comments = document.getElementById('fb-notes').value;
    if (!corrected) {
      showToast('Please enter a corrected Kp value between 0 and 9.', 'warning');
      return;
    }

    try {
      const res = await fetch('/api/submit-feedback', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          time: STATE.forecastData.last_observed_time,
          predicted: STATE.currentForecast.kp,
          corrected: parseFloat(corrected),
          comment: comments
        })
      });
      const data = await res.json();
      bootstrap.Modal.getOrCreateInstance(document.getElementById('feedbackModal')).hide();
      if (data.error) showToast('Feedback error: ' + data.error, 'danger');
      else showToast('Correction logged for RLHF model calibration.', 'success');
    } catch (e) {
      showToast('Error submitting feedback: ' + e.message, 'danger');
    }
  }

  async function submitIngest(mode) {
    const formData = new FormData();
    formData.append('mode', mode);

    if (mode === 'file') {
      const files = document.getElementById('cdfFileInput').files;
      if (!files.length) {
        showToast('Please select at least one .cdf file.', 'warning');
        return;
      }
      for (let i = 0; i < files.length; i++) {
        formData.append('files', files[i]);
      }
    } else if (mode === 'scrape') {
      const start = document.getElementById('scrape-start').value;
      const end = document.getElementById('scrape-end').value;
      if (start) formData.append('start', start);
      if (end) formData.append('end', end);
    }

    bootstrap.Modal.getOrCreateInstance(document.getElementById('ingestModal')).hide();
    const jobModal = bootstrap.Modal.getOrCreateInstance(document.getElementById('jobModal'));
    setText('job-status-text', 'Initiating background pipeline...');
    jobModal.show();

    try {
      const res = await fetch('/api/ingest', { method: 'POST', body: formData });
      const data = await res.json();
      if (data.status === 'started') {
        setText('job-status-text', data.message);
        setTimeout(() => {
          jobModal.hide();
          showToast(data.message, 'success');
          loadSystemLogs();
        }, 2000);
      } else {
        jobModal.hide();
        showToast(data.error || 'Ingestion request failed.', 'danger');
      }
    } catch (e) {
      jobModal.hide();
      showToast('Upload error while connecting to server.', 'danger');
    }
  }

  async function runScript(scriptName) {
    const labels = {
      train_all: 'all models (CME + Kp 6h Forecast)',
      train: 'CME LSTM Model (train_model.py)',
      train_kp: 'Kp 6-Hour Forecast Model (train_kp_fast.py)'
    };
    const label = labels[scriptName] || scriptName;
    if (!confirm(`Start background retraining for ${label}?`)) return;

    const jobModal = bootstrap.Modal.getOrCreateInstance(document.getElementById('jobModal'));
    setText('job-status-text', `Launching ${label}...`);
    jobModal.show();

    try {
      const res = await fetch('/api/run-script', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ script: scriptName })
      });
      const data = await res.json();
      setTimeout(() => {
        jobModal.hide();
        if (data.error) {
          showToast('Error: ' + data.error, 'danger');
        } else {
          showToast(data.message || 'Training started in background. Forecast will auto-refresh.', 'success');
          loadSystemLogs();
          let attempts = 0;
          const poll = setInterval(() => {
            attempts++;
            loadForecast();
            loadSystemLogs();
            if (attempts >= 10) clearInterval(poll);
          }, 30000);
        }
      }, 1600);
    } catch (e) {
      jobModal.hide();
      showToast('Connection error while launching script.', 'danger');
    }
  }

  function showCMEHistory() {
    bootstrap.Modal.getOrCreateInstance(document.getElementById('cmeHistoryModal')).show();
    loadCMEHistory();
  }

  async function loadCMEHistory() {
    const start = document.getElementById('cme-filter-start').value;
    const end = document.getElementById('cme-filter-end').value;
    let url = '/api/cme-history';
    if (start && end) url += `?start=${encodeURIComponent(start)}&end=${encodeURIComponent(end)}`;

    const tbody = document.getElementById('cme-table-body');
    if (tbody) tbody.innerHTML = '<tr><td colspan="5" class="text-center text-muted-slate py-3">Loading CACTus CME records...</td></tr>';

    try {
      const res = await fetch(url);
      const events = await res.json();
      if (events.error) {
        tbody.innerHTML = `<tr><td colspan="5" class="text-center text-danger py-3">${escapeHtml(events.error)}</td></tr>`;
        return;
      }

      const haloCount = events.filter(e => e.is_halo || e.type === 'Halo').length;
      const maxVel = events.length ? Math.max(...events.map(e => Number(e.velocity) || 0)) : 0;
      setText('cme-summary-total', `${events.length} events`);
      setText('cme-summary-halo', `${haloCount} Halo CMEs`);
      setText('cme-summary-maxv', `Peak ${maxVel} km/s`);

      if (!events.length) {
        tbody.innerHTML = '<tr><td colspan="5" class="text-center text-muted-slate py-4">No CME events found for this filter.</td></tr>';
        return;
      }

      tbody.innerHTML = events.map(e => {
        const isHalo = e.is_halo || e.type === 'Halo';
        const vel = e.velocity || 0;
        const velCls = vel >= 1000 ? 'obs-badge-danger' : (vel >= 500 ? 'obs-badge-warning' : 'obs-badge-neutral');
        return `<tr>
          <td class="font-mono small text-muted-slate">${escapeHtml(e.id || '—')}</td>
          <td class="font-mono small">${formatUtc(e.start)}</td>
          <td><span class="obs-badge ${isHalo ? 'obs-badge-danger' : 'obs-badge-sky'}">${escapeHtml(e.type)}</span></td>
          <td class="font-mono">${escapeHtml(e.source || '—')}</td>
          <td><span class="obs-badge ${velCls} font-mono">${escapeHtml(e.note || '-')}</span></td>
        </tr>`;
      }).join('');
    } catch (e) {
      if (tbody) tbody.innerHTML = '<tr><td colspan="5" class="text-center text-danger py-3">Failed to load CME catalog.</td></tr>';
    }
  }

  // Sync feedback slider & numeric preview
  function syncFeedbackPreview(val) {
    const num = Math.max(0, Math.min(9, parseFloat(val) || 0));
    const g = getGScale(num);
    setHtml('fb-gscale-preview', `<span class="obs-badge ${g.cls}">${g.label}</span>`);
  }

  // Expose public API to HTML handlers
  window.SolarWatch = {
    setTimeRange,
    toggleLivePause,
    setPlasmaMode,
    setAnomalyFilter,
    setBenchmarkMetric,
    handleTabSwitch,
    notifyAuthorities,
    submitFeedback,
    syncFeedbackPreview,
    submitIngest,
    runScript,
    showCMEHistory,
    loadCMEHistory,
    loadSystemLogs,
    loadAlerts,
    openPlotModal
  };

  document.addEventListener('DOMContentLoaded', initDashboard);
})();
