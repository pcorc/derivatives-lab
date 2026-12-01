/* dlab build story. Reads window.DLAB_STORY (data.js, written by build_story_data.py). */
(function () {
  'use strict';
  const S = window.DLAB_STORY;
  const $ = (id) => document.getElementById(id);
  if (!S) { document.body.innerHTML = '<p style="padding:40px">data.js is missing. Run <code>python build_story_data.py</code> first.</p>'; return; }

  const esc = (s) => String(s == null ? '' : s).replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
  const fmt = (n) => (n == null ? '–' : Number(n).toLocaleString('en-US'));
  const kfmt = (n) => (n >= 1000 ? (n / 1000).toFixed(n >= 10000 ? 0 : 1) + 'k' : String(n));
  const css = (v) => getComputedStyle(document.documentElement).getPropertyValue(v).trim();

  const ORDER = S.phases.map((p) => p.id);
  const PH = Object.fromEntries(S.phases.map((p) => [p.id, p]));
  const PCOL = ['#7d8a9e', '#a7b3c4', '#e3b04b', '#f08c5a', '#e0607e', '#b07cd8', '#7c8ff0', '#4fa8e8', '#4fc3c7', '#6fd18b', '#c3d66a'];
  const pcol = (id) => PCOL[Math.max(0, ORDER.indexOf(id)) % PCOL.length];
  const isMilestone = (id) => /^M\d{2}$/.test(id || '');
  const plabel = (id) => (id === 'pre' ? 'Baseline' : id === 'post' ? 'Post-plan' : isMilestone(id) ? 'Milestone ' + id : 'Phase ' + id);
  const pshort = (id) => (id === 'pre' ? 'Base' : id === 'post' ? 'Post' : isMilestone(id) ? id : 'P' + id);
  const ROOT = window.DLAB_ROOT || '../../';   // repository root relative to this page (set by the build)
  const TABNAME = { pricing: '1 Pricing', exposure: '2 Exposure', variance: '3 Variance', pmeasure: '4 P-measure', qcal: '5 Q calibration', labs: '6 Labs', stats: '7 Statistics' };
  const VERDICTS = ['INCORRECT', 'CAVEAT', 'CONFIRMED-CONCERN', 'UNVERIFIABLE', 'ADDITIONAL'];
  const VCOL = { INCORRECT: '#ec6a6a', CAVEAT: '#e3b04b', 'CONFIRMED-CONCERN': '#f08c5a', UNVERIFIABLE: '#8794a9', ADDITIONAL: '#7c8ff0' };
  const VNAME = { INCORRECT: 'Incorrect', CAVEAT: 'Caveat', 'CONFIRMED-CONCERN': 'Confirmed concern', UNVERIFIABLE: 'Unverifiable', ADDITIONAL: 'Additional error' };
  const TAGNAME = { 'R-exact': 'Exact replication', 'R-approx': 'Approx. replication', M: 'Established method', X: 'Project extension', H: 'Heuristic', INFRA: 'Infrastructure', untraced: 'No traceability row yet' };
  const SPEC = Object.fromEntries(S.specs.map((s) => [s.code, s]));
  const PKGS = S.packages.filter((p) => !p.id.startsWith('__') && p.id !== '_version');
  const PKG = Object.fromEntries(PKGS.map((p) => [p.id, p]));
  const hasPlotly = typeof Plotly !== 'undefined';
  const hasD3 = typeof d3 !== 'undefined';
  function noPlotly(id) { $(id).innerHTML = '<div class="empty">This chart needs plotly.js, which did not load (offline or blocked).</div>'; }

  const state = { phase: null, pkg: null, status: 'all', foundEdges: false, tm: 'churn',
    f: { q: '', spec: '', verdict: '', origin: '', pkg: '', head: false }, open: new Set() };

  function tex(el, src, display) {
    if (typeof katex === 'undefined') { el.textContent = src; return; }
    try { katex.render(src, el, { output: 'mathml', displayMode: display !== false, throwOnError: false }); }
    catch (e) { el.textContent = src; }
  }
  function renderMath(root) {
    root.querySelectorAll('[data-tex]').forEach((el) => tex(el, el.getAttribute('data-tex')));
  }
  function spark(values, color, w, h) {
    w = w || 200; h = h || 30;
    const max = Math.max.apply(null, values), min = Math.min.apply(null, values);
    const x = (i) => (values.length === 1 ? w / 2 : (i / (values.length - 1)) * (w - 4) + 2);
    const y = (v) => h - 3 - ((v - min) / (max - min || 1)) * (h - 6);
    const pts = values.map((v, i) => x(i).toFixed(1) + ',' + y(v).toFixed(1)).join(' ');
    return '<svg viewBox="0 0 ' + w + ' ' + h + '" preserveAspectRatio="none" aria-hidden="true">' +
      '<polygon points="2,' + (h - 1) + ' ' + pts + ' ' + (w - 2) + ',' + (h - 1) + '" fill="' + color + '" opacity=".14"/>' +
      '<polyline points="' + pts + '" fill="none" stroke="' + color + '" stroke-width="1.6" vector-effect="non-scaling-stroke"/></svg>';
  }
  const layout = (extra) => Object.assign({
    paper_bgcolor: 'rgba(0,0,0,0)', plot_bgcolor: 'rgba(0,0,0,0)',
    font: { family: 'IBM Plex Sans, system-ui, sans-serif', size: 12, color: '#dce4ef' },
    margin: { l: 56, r: 56, t: 28, b: 44 }, hoverlabel: { bgcolor: '#18233a', bordercolor: '#33456a', font: { color: '#dce4ef', size: 12 } },
    legend: { orientation: 'h', y: 1.08, x: 0, font: { size: 11.5, color: '#8794a9' } },
  }, extra || {});
  const axis = (extra) => Object.assign({ gridcolor: '#1f2b40', zerolinecolor: '#25334b', linecolor: '#25334b', tickfont: { color: '#8794a9', size: 11 } }, extra || {});
  const PCFG = { displayModeBar: false, responsive: true };

  /* ---------------------------------------------------------------- header + ribbon */
  function header() {
    const a = S.audit;
    $('meta').textContent = 'v' + a.version + ' at ' + a.head + ' (' + a.head_subject + '). Data as of ' + S.meta.generated + ' (' + S.meta.rev + ') from ' + S.meta.repo + '.';
    $('foot').innerHTML = 'Regenerate with <code>python tools/quant_story/build_story_data.py</code>, then reload. ' +
      'Parsed from git, <code>IMPLEMENTATION_PLAN.md</code>, <code>specs/ERRATA.md</code>, <code>specs/COMPONENT_CATALOG.md</code>, <code>docs/TRACEABILITY.md</code> and the source tree. ' +
      'Hand-written inputs: <code>chat_corpus.json</code> (' + S.chats.length + ' research chats, titles only) and <code>curated.json</code> (layers, formulas). ' +
      '"Wired" means an errata id is cited in source or listed on an implemented traceability row.';
  }

  function ribbon() {
    const a = S.audit, done = S.phases.filter((p) => p.state === 'complete').length;
    const suite = S.phases.filter((p) => p.passed != null);
    const vc = {}; S.errata.forEach((e) => { vc[e.verdict] = (vc[e.verdict] || 0) + 1; });
    const seg = VERDICTS.map((v) => '<i title="' + VNAME[v] + ': ' + (vc[v] || 0) + '" style="width:' + (100 * (vc[v] || 0) / a.errata) + '%;background:' + VCOL[v] + '"></i>').join('');
    const pills = S.phases.map((p) => '<span class="badge ' + (p.state === 'complete' ? 'ok' : p.state === 'in progress' ? 'q' : '') + '" title="' + esc(p.scope) + '">' + (p.id === 'pre' ? 'B' : p.id === 'post' ? '+' : p.id) + '</span>').join('');
    const ts = a.trace_status || {};
    const cards = [
      ['Build', 'v' + a.version + '<small>' + done + ' of ' + S.phases.length + ' stages complete</small>', '<div class="sub">' + pills + '</div>'],
      ['Validation', fmt(a.suite_passed) + '<small>tests passed</small>', spark(suite.map((p) => p.passed), css('--ok')) +
        '<div class="sub num">' + suite.map((p) => kfmt(p.passed)).join(' → ') + '</div><div class="sub">' + a.numpy.map((n) => '<span class="badge">numpy ' + n + '</span>').join('') + '</div>'],
      ['Spec audit', fmt(a.errata) + '<small>errata on ' + a.spec_files + ' specs</small>', '<div class="segbar">' + seg + '</div>' +
        '<div class="sub"><span>' + fmt(a.components) + ' components</span><span>' + fmt(a.errata_closed) + ' wired into code</span></div>'],
      ['Traceability', fmt(a.trace_rows) + '<small>rows</small>', '<div class="sub">' + Object.keys(ts).map((k) => '<span class="badge ' + (k === 'implemented' ? 'ok' : k === 'partial' ? 'warn' : '') + '">' + ts[k] + ' ' + k + '</span>').join('') + '</div>'],
      ['Source and tests', kfmt(a.src_loc) + '<small>src LOC, ' + kfmt(a.test_loc) + ' test LOC</small>', spark(S.commits.map((c) => c.src_loc), css('--q')) +
        '<div class="sub"><span>' + a.packages + ' packages</span><span>' + fmt(a.public_names) + ' public names</span><span>' + fmt(a.test_funcs) + ' test functions</span></div>'],
      ['Research corpus', S.chats.length + '<small>chats to ' + a.spec_files + ' specs</small>', '<div class="sub"><span>' + a.spec_registers + ' errata registers</span><span>' + a.figures + ' figures</span><span>' + a.notebooks + ' notebooks</span></div>'],
    ];
    $('ribbon').innerHTML = cards.map((c) => '<div class="kpi"><h2>' + c[0] + '</h2><div class="big">' + c[1] + '</div>' + c[2] + '</div>').join('');
  }

  /* ---------------------------------------------------------------- chapter stepper */
  function steps() {
    const max = Math.max.apply(null, S.phases.map((p) => p.passed || 0));
    const all = '<button class="step" data-ph="" aria-pressed="' + (state.phase === null) + '"><b>All</b><span>Whole build</span><em><i style="width:100%"></i></em></button>';
    $('steps').innerHTML = all + S.phases.map((p) => {
      const w = p.passed ? Math.max(3, 100 * p.passed / max) : 0;
      return '<button class="step" data-ph="' + p.id + '" style="--c:' + pcol(p.id) + '" aria-pressed="' + (state.phase === p.id) + '" title="' + esc(p.scope) + '">' +
        '<b>' + (p.id === 'pre' ? 'Baseline' : pshort(p.id)) + (p.version ? ' · v' + p.version : '') + '</b><span>' + esc(p.scope) + '</span><em><i style="width:' + w + '%"></i></em></button>';
    }).join('');
    $('steps').querySelectorAll('.step').forEach((b) => b.addEventListener('click', () => setPhase(b.dataset.ph || null)));
  }

  function chapter() {
    const id = state.phase, p = id ? PH[id] : null;
    const commits = S.commits.filter((c) => !id || c.phase === id);
    const ins = commits.reduce((s, c) => s + c.ins, 0);
    const prev = id ? S.phases[ORDER.indexOf(id) - 1] : null;
    const born = PKGS.filter((k) => (id ? k.first === id : true));
    const found = S.errata.filter((e) => (!id ? true : id === '0' ? e.origin === 'review' : e.origin === 'P' + id));
    const heads = S.errata.filter((e) => e.headline && (!id || new RegExp('P' + id + '\\b').test(e.hl_plan || '')));
    const chats = S.chats.filter((c) => !id || c.plan_phases.indexOf(id) >= 0);
    const books = S.runbooks.filter((r) => !id || r.phase === id);
    const sp = S.spotlights[id || 'pre'] || S.spotlights.pre;
    const badge = p ? '<span class="badge ' + (p.state === 'complete' ? 'ok' : p.state === 'in progress' ? 'q' : '') + '">' + p.state + '</span>' : '';
    const facts = [
      [p ? fmt(p.passed) : fmt(S.audit.suite_passed), 'tests passed'],
      [p && prev && p.passed != null && prev.passed != null ? '+' + fmt(p.passed - prev.passed) : p && p.passed_floor ? fmt(p.passed_floor) : fmt(S.audit.test_funcs), p && prev && p.passed != null && prev.passed != null ? 'tests added' : p && p.passed_floor ? 'on numpy floor' : 'test functions'],
      [fmt(commits.length), 'commits'], ['+' + kfmt(ins), 'lines added'], [fmt(found.length), id === '0' ? 'errata from review' : 'errata found'], [fmt(born.length), id ? 'new packages' : 'packages'],
    ];
    $('chapter').innerHTML =
      '<div><h3>' + (p ? plabel(id) + ': ' + esc(p.scope) : 'Whole build: ' + S.commits.length + ' commits, baseline to ' + plabel(ORDER[ORDER.length - 1])) + '</h3>' +
        '<div class="mute" style="font-size:12.5px">' + (p ? badge + ' ' + [p.version ? 'v' + p.version : '', p.commit || '', p.date || ''].filter(Boolean).map(esc).join('  ') : 'Pick a stage above to replay it. Every panel below follows the selection.') + '</div>' +
        '<div class="spot"><div class="cap">' + esc(sp[0]) + '</div><div data-tex="' + esc(sp[1]) + '"></div></div>' +
        '<div class="facts">' + facts.map((f) => '<div><b>' + f[0] + '</b><span>' + f[1] + '</span></div>').join('') + '</div></div>' +
      '<div><h4>' + (id ? 'Packages first shipped here' : 'Packages') + '</h4><div class="chips">' +
        (born.length ? born.map((k) => '<button class="chip" data-pkg="' + k.id + '">' + k.id + '</button>').join('') : '<span class="mute">None. This stage changed existing packages.</span>') + '</div>' +
        '<h4>Headline corrections ' + (id ? 'planned for this stage' : '') + '</h4><ul class="tight">' +
        (heads.length ? heads.slice(0, 6).map((e) => '<li><button class="chip" data-eid="' + e.id + '">' + e.id + '</button> ' + esc(e.hl_text) + '</li>').join('') : '<li class="mute">None listed in the headline table.</li>') +
        (heads.length > 6 ? '<li class="mute">' + (heads.length - 6) + ' more in the register below.</li>' : '') + '</ul></div>' +
      '<div><h4>Research chats feeding ' + (id ? 'this stage' : 'the specs') + '</h4><ul class="tight">' +
        (chats.length ? chats.map((c) => '<li><button class="chip" data-spec="' + c.code + '">' + c.code + '</button> ' + (c.url ? '<a href="' + esc(c.url) + '" target="_blank" rel="noopener">' + esc(c.title) + '</a>' : esc(c.title)) + '</li>').join('') : '<li class="mute">No spec is planned into this stage.</li>') + '</ul>' +
        '<h4>Still gated on real data</h4><ul class="tight">' +
        (books.length ? books.map((r) => r.items.slice(0, id ? 6 : 2).map((i) => '<li>' + (id ? '' : '<span class="badge">' + (r.phase ? 'P' + r.phase : 'ticket') + '</span> ') + esc(i) + '</li>').join('')).join('') : '<li class="mute">No data-gated runbook for this stage.</li>') + '</ul></div>';
    renderMath($('chapter'));
    $('chapter').querySelectorAll('[data-pkg]').forEach((b) => b.addEventListener('click', () => { selectPkg(b.dataset.pkg); $('arch').scrollIntoView(); }));
    $('chapter').querySelectorAll('[data-eid]').forEach((b) => b.addEventListener('click', () => { clearFilters(false); state.f.q = b.dataset.eid; state.open.add(b.dataset.eid); syncFilters(); table(); $('etable').scrollIntoView({ block: 'center' }); }));
    $('chapter').querySelectorAll('[data-spec]').forEach((b) => b.addEventListener('click', () => { clearFilters(false); state.f.spec = b.dataset.spec; syncFilters(); table(); $('etable').scrollIntoView({ block: 'center' }); }));
  }

  function setPhase(id) {
    state.phase = id;
    state.f.origin = !id ? '' : id === '0' ? 'review' : (S.errata.some((e) => e.origin === 'P' + id) ? 'P' + id : '');
    syncFilters(); steps(); chapter(); dag(); timelineShade(); table();
  }

  /* ---------------------------------------------------------------- DAG */
  function dag() {
    if (!hasD3) { $('dag').outerHTML = '<div class="empty" id="dag">The graph needs d3.js, which did not load.</div>'; return; }
    const svg = d3.select('#dag');
    const W = Math.max(760, $('dag').parentNode.clientWidth), bandH = 76, top = 8;
    const H = top + S.layers.length * bandH + 8;
    svg.attr('viewBox', '0 0 ' + W + ' ' + H).attr('height', H).selectAll('*').remove();
    svg.append('defs').append('marker').attr('id', 'arr').attr('viewBox', '0 0 8 8').attr('refX', 7).attr('refY', 4).attr('markerWidth', 6).attr('markerHeight', 6).attr('orient', 'auto')
      .append('path').attr('d', 'M0,0L8,4L0,8z').attr('fill', '#6c7fa3');
    const pos = {}, left = 150;
    S.layers.forEach((L, i) => {
      const y = top + i * bandH;
      svg.append('rect').attr('class', 'band' + (i % 2 ? ' alt' : '')).attr('x', 0).attr('y', y).attr('width', W).attr('height', bandH);
      svg.append('text').attr('class', 'lname').attr('x', 10).attr('y', y + 18).text(L.id + '  ' + L.name);
      const nodes = PKGS.filter((p) => p.layer === L.id).sort((a, b) => b.loc - a.loc);
      let widths = nodes.map((n) => Math.max(80, Math.min(150, 46 + Math.sqrt(n.loc) * 0.95)));
      const avail = W - left - 16, minGap = 10;
      const raw = widths.reduce((s, w) => s + w, 0);
      if (raw + minGap * (nodes.length - 1) > avail) widths = widths.map((w) => w * (avail - minGap * (nodes.length - 1)) / raw);
      const total = widths.reduce((s, w) => s + w, 0), gap = Math.max(minGap, Math.min(40, (avail - total) / Math.max(1, nodes.length)));
      let x = left + Math.max(0, (avail - total - gap * (nodes.length - 1)) / 2);
      nodes.forEach((n, j) => { pos[n.id] = { x: x, y: y + 22, w: widths[j], h: 36, cx: x + widths[j] / 2 }; x += widths[j] + gap; });
    });
    const curIdx = state.phase ? ORDER.indexOf(state.phase) : 99;
    const visible = (p) => state.status === 'all' || p.status === state.status;
    const edges = S.edges.filter((e) => pos[e.s] && pos[e.t] && (state.foundEdges || PKG[e.s].layer > 1));
    const maxW = Math.max.apply(null, edges.map((e) => e.w).concat([1]));
    const path = (e) => {
      const a = pos[e.s], b = pos[e.t];
      if (PKG[e.s].layer === PKG[e.t].layer) { const y = a.y, m = (a.cx + b.cx) / 2; return 'M' + a.cx + ',' + y + ' Q' + m + ',' + (y - 22) + ' ' + b.cx + ',' + y; }
      const down = b.y > a.y, y1 = down ? a.y + a.h : a.y, y2 = down ? b.y : b.y + b.h, my = (y1 + y2) / 2;
      return 'M' + a.cx + ',' + y1 + ' C' + a.cx + ',' + my + ' ' + b.cx + ',' + my + ' ' + b.cx + ',' + y2;
    };
    const eSel = svg.append('g').selectAll('path').data(edges).join('path').attr('class', 'edge').attr('d', path)
      .attr('stroke-width', (e) => 0.6 + 2.4 * e.w / maxW);
    const nSel = svg.append('g').selectAll('g').data(PKGS.filter((p) => pos[p.id])).join('g')
      .attr('class', (p) => 'node' + (p.status !== 'validated' ? ' wip' : '') + (state.pkg === p.id ? ' sel' : '') +
        (state.phase && p.first === state.phase ? ' new' : '') + (ORDER.indexOf(p.first) > curIdx ? ' ghost' : '') + (!visible(p) ? ' off' : ''))
      .attr('transform', (p) => 'translate(' + pos[p.id].x + ',' + pos[p.id].y + ')').attr('tabindex', 0).attr('role', 'button')
      .attr('aria-label', (p) => p.id + ', ' + p.loc + ' lines, ' + p.status);
    nSel.append('rect').attr('width', (p) => pos[p.id].w).attr('height', 36).attr('rx', 3)
      .style('stroke', (p) => (state.phase && p.first === state.phase ? pcol(p.first) : null));
    nSel.append('rect').attr('width', 4).attr('height', 36).attr('rx', 1).style('fill', (p) => pcol(p.first)).style('stroke', 'none');
    nSel.append('text').attr('x', 11).attr('y', 15).text((p) => p.id);
    nSel.append('text').attr('class', 'loc').attr('x', 11).attr('y', 29).text((p) => (pos[p.id].w < 104 ? kfmt(p.loc) + ' loc' : kfmt(p.loc) + ' loc · ' + p.errata.length + ' err'));
    nSel.append('title').text((p) => p.id + ' — ' + (p.doc || '') + '\nfirst shipped: ' + plabel(p.first) + '\nstatus: ' + p.status);
    const focus = (id) => { eSel.attr('class', (e) => 'edge' + (!id ? '' : e.s === id ? ' hot' : e.t === id ? ' in' : ' cold')).attr('marker-end', (e) => (id && (e.s === id || e.t === id) ? 'url(#arr)' : null)); };
    nSel.on('mouseenter', (ev, p) => focus(p.id)).on('mouseleave', () => focus(state.pkg))
      .on('click', (ev, p) => selectPkg(p.id)).on('keydown', (ev, p) => { if (ev.key === 'Enter' || ev.key === ' ') { ev.preventDefault(); selectPkg(p.id); } });
    focus(state.pkg);
    $('dagCount').textContent = PKGS.filter(visible).length + ' packages, ' + edges.length + ' import edges';
  }

  function inspector() {
    const p = state.pkg ? PKG[state.pkg] : null;
    if (!p) { $('inspect').innerHTML = '<div class="empty">Select a package to see its formulas, modules, public API, errata and the chats behind it.</div>'; return; }
    const mods = S.modules.filter((m) => m.pkg === p.id).sort((a, b) => b.loc - a.loc);
    const api = []; mods.forEach((m) => m.public.forEach((n) => { if (api.indexOf(n) < 0) api.push(n); }));
    const feeds = S.edges.filter((e) => e.s === p.id && PKG[e.t]).map((e) => e.t), uses = S.edges.filter((e) => e.t === p.id && PKG[e.s]).map((e) => e.s);
    const chats = S.chats.filter((c) => p.specs.indexOf(c.code) >= 0);
    const L = S.layers.find((l) => l.id === p.layer);
    const tr = Object.keys(p.trace).map((k) => '<span class="badge ' + (k === 'implemented' ? 'ok' : k === 'partial' ? 'warn' : '') + '">' + p.trace[k] + ' ' + k + '</span>').join(' ');
    $('inspect').innerHTML =
      '<h3>dlab.' + esc(p.id) + '</h3><div class="mute">' + esc(p.doc) + '</div>' +
      '<div class="chips" style="margin-top:8px"><span class="badge ' + (p.status === 'validated' ? 'ok' : 'q') + '">' + p.status + '</span><span class="badge">layer ' + p.layer + ' ' + esc(L ? L.name : '') + '</span><span class="badge" style="border-color:' + pcol(p.first) + '">first shipped ' + plabel(p.first) + '</span></div>' +
      '<div class="facts"><div><b>' + fmt(p.loc) + '</b><span>lines</span></div><div><b>' + p.files + '</b><span>modules</span></div><div><b>' + fmt(p.n_public) + '</b><span>public names</span></div>' +
      '<div><b>' + fmt(p.churn) + '</b><span>lines churned</span></div><div><b>' + p.errata.length + '</b><span>errata linked</span></div><div><b>' + (100 * p.cx / Math.max(1, p.loc)).toFixed(1) + '</b><span>branches / 100 loc</span></div></div>' +
      (p.formulas.length ? '<h4>Signature mathematics</h4>' + p.formulas.map((f) => '<div class="formula"><div class="cap">' + esc(f[0]) + '</div><div data-tex="' + esc(f[1]) + '"></div></div>').join('') : '') +
      linksHtml(p.id) +
      '<h4>Traceability rows</h4><div class="chips">' + (tr || '<span class="mute">No rows yet.</span>') + '</div>' +
      '<h4>Uses</h4><div class="chips">' + (uses.map((u) => '<button class="chip" data-pkg="' + u + '">' + u + '</button>').join('') || '<span class="mute">nothing inside dlab</span>') + '</div>' +
      '<h4>Feeds</h4><div class="chips">' + (feeds.map((u) => '<button class="chip" data-pkg="' + u + '">' + u + '</button>').join('') || '<span class="mute">nothing yet</span>') + '</div>' +
      '<h4>Modules</h4><table class="mini"><tr><th>file</th><th class="r">loc</th><th class="r">errata</th><th class="r">commits</th></tr>' +
        mods.map((m) => '<tr><td title="' + esc(m.doc) + '">' + esc(m.path) + '</td><td class="r">' + fmt(m.loc) + '</td><td class="r">' + m.errata.length + '</td><td class="r">' + m.commits + '</td></tr>').join('') + '</table>' +
      '<h4>Public API (' + api.length + ')</h4><div class="chips">' + api.slice(0, 36).map((n) => '<span class="chip static">' + esc(n) + '</span>').join('') + (api.length > 36 ? '<span class="mute">+' + (api.length - 36) + ' more</span>' : '') + '</div>' +
      '<h4>Specs and chats</h4><ul class="tight">' + (chats.map((c) => '<li><span class="badge">' + c.code + '</span> ' + (c.url ? '<a href="' + esc(c.url) + '" target="_blank" rel="noopener">' + esc(c.title) + '</a>' : esc(c.title)) + '<div class="mute">' + esc(c.debate) + '</div></li>').join('') || '<li class="mute">No spec register cites this package.</li>') + '</ul>' +
      '<h4>Errata</h4><button class="linkbtn" id="pkgErr">Show the ' + p.errata.length + ' linked entries in the register</button>';
    renderMath($('inspect'));
    $('inspect').querySelectorAll('[data-pkg]').forEach((b) => b.addEventListener('click', () => selectPkg(b.dataset.pkg)));
    const btn = $('pkgErr'); if (btn) btn.addEventListener('click', () => { clearFilters(false); state.f.pkg = p.id; syncFilters(); table(); $('etable').scrollIntoView({ block: 'center' }); });
  }
  function linksHtml(id) {
    const L = (S.links || {})[id];
    if (!L) return '';
    const a = (href, text) => '<a href="' + esc(ROOT + href) + '" target="_blank" rel="noopener">' + esc(text) + '</a>';
    const rows = [];
    if (L.viz) rows.push(['viz module', L.viz.map((m) => a('src/dlab/viz/' + m + '.py', 'dlab.viz.' + m)).join(', ')]);
    if (L.figures) rows.push(['figures', L.figures.map((f) => a('docs/figures/' + f + '/', f + '/')).join(', ')]);
    if (L.scripts) rows.push(['static script', L.scripts.map((s) => a('notebooks/' + s, s)).join(', ')]);
    if (L.tour) rows.push(['tour notebook', a('notebooks/dlab_tour.ipynb', 'section ' + L.tour.join(', '))]);
    if (L.dashboard) rows.push(['dashboard', a('notebooks/dlab_dashboard.ipynb', L.dashboard.map((t) => TABNAME[t] || t).join(', '))]);
    return '<h4>Where it is shown <span class="mute">(hand-written map, curated.json)</span></h4><table class="mini">' +
      rows.map((r) => '<tr><th>' + r[0] + '</th><td>' + r[1] + '</td></tr>').join('') + '</table>';
  }
  function selectPkg(id) { state.pkg = state.pkg === id ? null : id; dag(); inspector(); }

  /* ---------------------------------------------------------------- timeline */
  const XS = S.commits.map((c) => c.hash);
  function phaseX(id) { const p = PH[id]; if (p && p.commit && XS.indexOf(p.commit) >= 0) return p.commit; const m = S.commits.filter((c) => c.phase === id); return m.length ? m[m.length - 1].hash : null; }
  function shapes() {
    const out = [], ann = [];
    S.phases.forEach((p) => {
      const idx = S.commits.map((c, i) => (c.phase === p.id ? i : -1)).filter((i) => i >= 0);
      if (!idx.length) return;
      const on = state.phase === p.id;
      out.push({ type: 'rect', xref: 'x', yref: 'paper', x0: idx[0] - 0.5, x1: idx[idx.length - 1] + 0.5, y0: 0, y1: 1, layer: 'below', line: { width: 0 }, fillcolor: pcol(p.id), opacity: on ? 0.2 : state.phase ? 0.03 : 0.07 });
      ann.push({ x: (idx[0] + idx[idx.length - 1]) / 2, y: 1.0, xref: 'x', yref: 'paper', yanchor: 'bottom', showarrow: false, text: pshort(p.id), font: { size: 11, color: pcol(p.id) } });
    });
    return { shapes: out, annotations: ann };
  }
  function timeline() {
    if (!hasPlotly) { noPlotly('tl'); return; }
    const hov = S.commits.map((c) => '<b>' + c.hash + '</b> ' + esc(c.subject.slice(0, 70)) + '<br>' + c.date.slice(0, 10) + ' · ' + c.files + ' files · +' + fmt(c.ins) + ' −' + fmt(c.dele));
    const bar = (key, name, color) => ({ type: 'bar', name: name, x: XS, y: S.commits.map((c) => c[key]), marker: { color: color }, hovertext: hov, hovertemplate: '%{hovertext}<br>' + name + ': %{y:,}<extra></extra>' });
    const rel = S.phases.filter((p) => p.passed != null && phaseX(p.id));
    const lanes = [];
    S.specs.forEach((s) => s.plan_phases.forEach((ph) => { const x = phaseX(ph); if (x) lanes.push({ x: x, y: s.code, s: s, ph: ph }); }));
    const traces = [
      bar('src_ins', 'source', '#e3b04b'), bar('test_ins', 'tests', '#4fc3c7'), bar('doc_ins', 'docs and specs', '#7c8ff0'), bar('other_ins', 'other', '#5d6b82'),
      { type: 'scatter', mode: 'lines', name: 'test functions (AST)', x: XS, y: S.commits.map((c) => c.test_funcs), yaxis: 'y2', line: { color: '#dce4ef', width: 1.6, shape: 'hv' }, hovertemplate: '%{y:,} test functions<extra></extra>' },
      { type: 'scatter', mode: 'lines+markers+text', name: 'suite passed at release', x: rel.map((p) => phaseX(p.id)), y: rel.map((p) => p.passed), yaxis: 'y2', text: rel.map((p) => kfmt(p.passed)), textposition: 'top center', textfont: { size: 10.5, color: '#6fd18b' }, line: { color: '#6fd18b', width: 2 }, marker: { size: 7, color: '#6fd18b' }, hovertemplate: '%{y:,} passed<extra></extra>' },
      { type: 'scatter', mode: 'markers+text', name: 'spec feeds phase', x: lanes.map((l) => l.x), y: lanes.map((l) => l.y), yaxis: 'y3', text: lanes.map((l) => l.s.chats.join(' ')), textposition: 'middle right', textfont: { size: 10, color: '#8794a9' },
        marker: { size: lanes.map((l) => 8 + Math.sqrt(l.s.errata) * 2), color: lanes.map((l) => pcol(l.ph)), line: { color: '#0c121c', width: 1 } }, customdata: lanes.map((l) => l.s.code),
        hovertext: lanes.map((l) => '<b>' + l.s.code + '</b> ' + esc(l.s.name) + ' → ' + plabel(l.ph) + '<br>' + l.s.errata + ' errata · ' + l.s.components + ' components<br>' +
          S.chats.filter((c) => c.code === l.s.code).map((c) => c.id + ' ' + esc(c.title)).join('<br>')), hovertemplate: '%{hovertext}<extra></extra>' },
    ];
    const sh = shapes();
    Plotly.newPlot('tl', traces, layout({
      barmode: 'stack', bargap: 0.25, shapes: sh.shapes, annotations: sh.annotations, margin: { l: 60, r: 64, t: 30, b: 96 },
      legend: { orientation: 'h', y: -0.16, x: 0, font: { size: 11.5, color: '#8794a9' } },
      xaxis: axis({ type: 'category', tickangle: -40, tickfont: { family: 'IBM Plex Mono, monospace', size: 10.5, color: '#8794a9' }, anchor: 'y3' }),
      yaxis: axis({ domain: [0.44, 1], title: { text: 'lines added', font: { size: 11, color: '#8794a9' } } }),
      yaxis2: axis({ domain: [0.44, 1], rangemode: 'tozero', overlaying: 'y', side: 'right', showgrid: false, title: { text: 'tests', font: { size: 11, color: '#8794a9' } } }),
      yaxis3: axis({ domain: [0, 0.36], type: 'category', tickmode: 'array', tickvals: S.specs.map((s) => s.code), range: [-0.7, S.specs.length - 0.3], categoryorder: 'array', categoryarray: S.specs.map((s) => s.code).reverse(), tickfont: { family: 'IBM Plex Mono, monospace', size: 10.5, color: '#8794a9' } }),
    }), PCFG);
    $('tl').on('plotly_click', (ev) => {
      const pt = ev.points[0];
      if (pt.data.yaxis === 'y3') { clearFilters(false); state.f.spec = pt.customdata; syncFilters(); table(); $('etable').scrollIntoView({ block: 'center' }); }
      else { const c = S.commits[XS.indexOf(pt.x)]; if (c) setPhase(c.phase); }
    });
  }
  function timelineShade() { if (hasPlotly && $('tl').data) Plotly.relayout('tl', shapes()); }

  /* ---------------------------------------------------------------- sankey */
  function sankey() {
    if (!hasPlotly) { noPlotly('sankey'); return; }
    const ids = [], idx = {};
    const add = (k) => { if (!(k in idx)) { idx[k] = ids.length; ids.push(k); } return idx[k]; };
    const groupOrder = { spec: 0, verdict: 1, pkg: 2, tag: 3 };
    const keys = Array.from(new Set(S.sankey.flatMap((l) => [l.s, l.t]))).sort((a, b) => groupOrder[a.split(':')[0]] - groupOrder[b.split(':')[0]]);
    keys.forEach(add);
    const name = (k) => { const g = k.split(':')[0], v = k.slice(g.length + 1); return g === 'spec' ? v + '  ' + (SPEC[v] ? SPEC[v].name.split('(')[0].trim() : '') : g === 'verdict' ? VNAME[v] : g === 'tag' ? (TAGNAME[v] || v) : v; };
    const color = (k) => { const g = k.split(':')[0], v = k.slice(g.length + 1); return g === 'spec' ? '#8794a9' : g === 'verdict' ? VCOL[v] : g === 'pkg' ? (PKG[v] ? pcol(PKG[v].first) : '#3a4660') : '#4fc3c7'; };
    const rgba = (hex, a) => { const n = parseInt(hex.slice(1), 16); return 'rgba(' + (n >> 16) + ',' + ((n >> 8) & 255) + ',' + (n & 255) + ',' + a + ')'; };
    Plotly.newPlot('sankey', [{
      type: 'sankey', arrangement: 'snap',
      node: { label: ids.map(name), color: ids.map(color), pad: 9, thickness: 13, line: { width: 0 }, customdata: ids, hovertemplate: '%{label}: %{value:.0f}<extra></extra>' },
      link: { source: S.sankey.map((l) => idx[l.s]), target: S.sankey.map((l) => idx[l.t]), value: S.sankey.map((l) => l.v),
        color: S.sankey.map((l) => rgba(color(l.s.startsWith('spec') ? l.t : l.s), 0.22)), hovertemplate: '%{source.label} → %{target.label}: %{value:.1f}<extra></extra>' },
    }], layout({ margin: { l: 10, r: 10, t: 30, b: 12 }, font: { family: 'IBM Plex Sans, system-ui, sans-serif', size: 11.5, color: '#dce4ef' },
      annotations: ['Research specs', 'Review verdict', 'Package that carries the fix', 'How it is validated'].map((t, i) => ({ x: [0, 0.335, 0.665, 1][i], y: 1.05, xref: 'paper', yref: 'paper', showarrow: false, text: t, font: { size: 11.5, color: '#8794a9' }, xanchor: i === 0 ? 'left' : i === 3 ? 'right' : 'center' })) }), PCFG);
    $('sankey').on('plotly_click', (ev) => {
      const pt = ev.points[0]; let k = pt.customdata;
      if (!k && pt.source) k = pt.source.customdata;
      if (!k) return;
      const g = k.split(':')[0], v = k.slice(g.length + 1);
      clearFilters(false);
      if (g === 'spec') state.f.spec = v; else if (g === 'verdict') state.f.verdict = v; else if (g === 'pkg' && PKG[v]) state.f.pkg = v; else return;
      syncFilters(); table(); $('etable').scrollIntoView({ block: 'center' });
    });
  }

  /* ---------------------------------------------------------------- errata table */
  function filters() {
    const opt = (v, t) => '<option value="' + esc(v) + '">' + esc(t) + '</option>';
    $('fspec').innerHTML = opt('', 'All specs') + S.specs.map((s) => opt(s.code, s.code + '  ' + s.name.split('(')[0].trim())).join('');
    $('fverdict').innerHTML = opt('', 'All verdicts') + VERDICTS.map((v) => opt(v, VNAME[v])).join('');
    const origins = Array.from(new Set(S.errata.map((e) => e.origin)));
    $('forigin').innerHTML = opt('', 'Found any time') + origins.map((o) => opt(o, o === 'review' ? 'Phase 0 review' : 'During Phase ' + o.slice(1))).join('');
    $('fpkg').innerHTML = opt('', 'All packages') + PKGS.map((p) => opt(p.id, p.id)).join('');
    const bind = (id, key, ev) => $(id).addEventListener(ev || 'change', () => { state.f[key] = $(id).type === 'checkbox' ? $(id).checked : $(id).value; table(); });
    bind('fq', 'q', 'input'); bind('fspec', 'spec'); bind('fverdict', 'verdict'); bind('forigin', 'origin'); bind('fpkg', 'pkg'); bind('fhead', 'head');
    $('fclear').addEventListener('click', () => clearFilters(true));
  }
  function clearFilters(redraw) { state.f = { q: '', spec: '', verdict: '', origin: '', pkg: '', head: false }; syncFilters(); if (redraw) table(); }
  function syncFilters() { $('fq').value = state.f.q; $('fspec').value = state.f.spec; $('fverdict').value = state.f.verdict; $('forigin').value = state.f.origin; $('fpkg').value = state.f.pkg; $('fhead').checked = state.f.head; }
  function table() {
    const f = state.f, q = f.q.trim().toLowerCase();
    const rows = S.errata.filter((e) => (!f.spec || e.spec === f.spec) && (!f.verdict || e.verdict === f.verdict) && (!f.origin || e.origin === f.origin) &&
      (!f.pkg || e.pkgs.indexOf(f.pkg) >= 0) && (!f.head || e.headline) &&
      (!q || (e.id + ' ' + e.ref + ' ' + e.claim + ' ' + e.concern + ' ' + e.correction + ' ' + e.evidence).toLowerCase().indexOf(q) >= 0));
    $('ecount').textContent = rows.length + ' of ' + S.errata.length;
    if (!rows.length) { $('etable').innerHTML = '<div class="empty">No errata match these filters. Clear a filter to widen the search.</div>'; return; }
    $('etable').innerHTML = '<table><thead><tr><th>Id</th><th>Verdict</th><th>Spec claim, then the correction</th><th>Package</th><th>Found</th><th>Wired</th></tr></thead><tbody>' +
      rows.map((e) => {
        const open = state.open.has(e.id);
        return '<tr class="row" data-id="' + e.id + '" tabindex="0" aria-expanded="' + open + '"><td class="id">' + (e.headline ? '<span title="Headline erratum" style="color:var(--q)">★ </span>' : '') + e.id + '</td>' +
          '<td><span class="v ' + e.verdict + '">' + VNAME[e.verdict] + (e.sev ? ' ' + e.sev : '') + '</span><div class="mute" style="font-size:11.5px;margin-top:4px">' + esc(e.ref) + '</div></td>' +
          '<td><div class="claim' + (open ? '' : ' clamp') + '">' + esc(e.claim || e.concern) + '</div><div class="fix' + (open ? '' : ' clamp') + '">' + esc(e.correction) + '</div></td>' +
          '<td><div class="chips">' + (e.pkgs.filter((p) => PKG[p]).slice(0, 4).map((p) => '<span class="chip static">' + p + '</span>').join('') || '<span class="mute">–</span>') + '</div></td>' +
          '<td class="num">' + (e.origin === 'review' ? 'review' : e.origin) + '</td><td><span class="dot' + (e.closed ? ' ok' : '') + '"></span>' + (e.in_code ? 'code' : e.closed ? 'trace' : 'open') + '</td></tr>' +
          (open ? '<tr class="more"><td></td><td colspan="5">' + (e.claim && e.concern ? '<p><b>Reviewer concern.</b> ' + esc(e.concern) + '</p>' : '') + '<p><b>Evidence.</b> ' + esc(e.evidence || 'Not recorded.') + '</p></td></tr>' : '');
      }).join('') + '</tbody></table>';
    $('etable').querySelectorAll('tr.row').forEach((tr) => {
      const toggle = () => { const id = tr.dataset.id; if (state.open.has(id)) state.open.delete(id); else state.open.add(id); const top = $('etable').scrollTop; table(); $('etable').scrollTop = top; };
      tr.addEventListener('click', toggle); tr.addEventListener('keydown', (ev) => { if (ev.key === 'Enter') toggle(); });
    });
  }

  /* ---------------------------------------------------------------- treemap + tests */
  const TM = { churn: ['Git churn (lines)', (m) => m.churn], errata: ['Errata cited', (m) => m.errata.length], cx: ['Branches per 100 loc', (m) => 100 * m.cx / Math.max(1, m.loc)] };
  function treemap() {
    if (!hasPlotly) { noPlotly('treemap'); return; }
    const val = TM[state.tm][1];
    const ids = ['dlab'], labels = ['dlab'], parents = [''], values = [0], colors = [0], text = [''];
    PKGS.forEach((p) => {
      const mods = S.modules.filter((m) => m.pkg === p.id);
      ids.push('p:' + p.id); labels.push(p.id); parents.push('dlab'); values.push(0);
      colors.push(mods.reduce((s, m) => s + val(m) * m.loc, 0) / Math.max(1, p.loc)); text.push(fmt(p.loc) + ' loc');
      mods.forEach((m) => { ids.push(m.path); labels.push(m.path.split('/').pop().replace('.py', '')); parents.push('p:' + p.id); values.push(m.loc); colors.push(val(m));
        text.push(fmt(m.loc) + ' loc · churn ' + fmt(m.churn) + ' · ' + m.errata.length + ' errata · ' + m.commits + ' commits'); });
    });
    const vals = colors.slice().sort((a, b) => a - b), cmax = vals[Math.floor(vals.length * 0.97)] || 1;
    Plotly.react('treemap', [{ type: 'treemap', ids: ids, labels: labels, parents: parents, values: values, text: text, branchvalues: 'remainder', maxdepth: 3,
      marker: { colors: colors, cmin: 0, cmax: cmax, colorscale: [[0, '#16223a'], [0.35, '#2c5f7a'], [0.7, '#c9973f'], [1, '#f08c5a']], line: { color: '#0c121c', width: 1 },
        colorbar: { thickness: 8, len: 0.6, tickfont: { color: '#8794a9', size: 10 }, title: { text: TM[state.tm][0], side: 'right', font: { size: 11, color: '#8794a9' } } } },
      textinfo: 'label', textfont: { color: '#f2f5f9', size: 11 }, hovertemplate: '<b>%{id}</b><br>%{text}<extra></extra>', tiling: { pad: 1 }, pathbar: { visible: true, thickness: 18, textfont: { size: 11 } } }],
      layout({ margin: { l: 6, r: 6, t: 6, b: 6 } }), PCFG);
  }
  function tmSeg() {
    $('tmSeg').innerHTML = Object.keys(TM).map((k) => '<button data-k="' + k + '" aria-pressed="' + (state.tm === k) + '">' + TM[k][0] + '</button>').join('');
    $('tmSeg').querySelectorAll('button').forEach((b) => b.addEventListener('click', () => { state.tm = b.dataset.k; tmSeg(); treemap(); }));
  }
  function testbars() {
    if (!hasPlotly) { noPlotly('testbars'); return; }
    const rows = S.tests.slice(0, 26).reverse();
    Plotly.newPlot('testbars', [{ type: 'bar', orientation: 'h', y: rows.map((t) => t.name), x: rows.map((t) => t.loc),
      marker: { color: rows.map((t) => (t.oracle ? '#e3b04b' : '#4fc3c7')) }, text: rows.map((t) => (t.oracle ? 'independent oracle' : fmt(t.tests) + ' tests')), textposition: 'auto', textfont: { size: 10.5 },
      hovertemplate: '<b>%{y}</b><br>%{x:,} lines · %{text}<extra></extra>' }],
      layout({ margin: { l: 118, r: 14, t: 34, b: 36 }, title: { text: 'Test code by area (amber: independent oracle implementations)', font: { size: 12, color: '#8794a9' }, x: 0.02 },
        xaxis: axis({ title: { text: 'lines of test code', font: { size: 11, color: '#8794a9' } } }), yaxis: axis({ tickfont: { family: 'IBM Plex Mono, monospace', size: 10.5, color: '#8794a9' } }) }), PCFG);
  }

  /* ---------------------------------------------------------------- matrices */
  function matrices() {
    if (!hasPlotly) { noPlotly('heat'); noPlotly('catbars'); }
    if (hasPlotly) {
      const specs = S.specs.slice().reverse();
      const cols = VERDICTS.concat(['stale', 'verified']);
      const colName = VERDICTS.map((v) => VNAME[v]).concat(['Stale repo claims', 'Verified correct']);
      const z = specs.map((s) => cols.map((c) => (c === 'stale' ? s.stale : c === 'verified' ? s.verified : (s.verdicts[c] || 0))));
      Plotly.newPlot('heat', [{ type: 'heatmap', z: z, x: colName, y: specs.map((s) => s.code), text: z, texttemplate: '%{text}', textfont: { size: 11 },
        colorscale: [[0, '#121a28'], [0.25, '#2c3f66'], [0.6, '#c9973f'], [1, '#ec6a6a']], showscale: false, xgap: 2, ygap: 2,
        hovertemplate: '%{y} · %{x}: %{z}<extra></extra>' }],
        layout({ margin: { l: 44, r: 10, t: 34, b: 86 }, title: { text: 'Review verdicts per spec register', font: { size: 12, color: '#8794a9' }, x: 0.02 },
          xaxis: axis({ tickangle: -35, showgrid: false }), yaxis: axis({ showgrid: false, tickfont: { family: 'IBM Plex Mono, monospace', size: 11, color: '#8794a9' } }) }), PCFG);
      $('heat').on('plotly_click', (ev) => { const pt = ev.points[0], v = VERDICTS[colName.indexOf(pt.x)]; clearFilters(false); state.f.spec = pt.y; if (v) state.f.verdict = v; syncFilters(); table(); $('etable').scrollIntoView({ block: 'center' }); });

      const st = ['implemented', 'partial', 'planned', 'deferred', 'no trace row'], sc = { implemented: '#6fd18b', partial: '#e3b04b', planned: '#4fa8e8', deferred: '#8794a9', 'no trace row': '#3a4660' };
      const stName = { 'no trace row': 'no row cites it', planned: 'planned or owner-gated' };
      Plotly.newPlot('catbars', st.map((k) => ({ type: 'bar', orientation: 'h', name: stName[k] || k, y: specs.map((s) => s.code),
        x: specs.map((s) => S.catalog.filter((c) => c.spec === s.code && (c.now === k || (k === 'deferred' && c.now === 'moved') || (k === 'planned' && c.now === 'owner-gated'))).length), marker: { color: sc[k] }, hovertemplate: '%{y} · ' + (stName[k] || k) + ': %{x}<extra></extra>' })),
        layout({ barmode: 'stack', margin: { l: 44, r: 10, t: 54, b: 36 }, title: { text: S.catalog.length + ' requested components: status on the traceability matrix today', font: { size: 12, color: '#8794a9' }, x: 0.02 },
          legend: { orientation: 'h', y: 1.1, x: 0, font: { size: 10.5, color: '#8794a9' } }, xaxis: axis(), yaxis: axis({ tickfont: { family: 'IBM Plex Mono, monospace', size: 11, color: '#8794a9' } }) }), PCFG);
    }
    const a = S.automation || {};
    $('runbooks').innerHTML = (a.current ? '<h4>Automation state</h4><div><span class="badge q">' + esc(a.status) + '</span> ' + esc(a.current) + '</div>' : '') +
      S.runbooks.map((r) => '<h4>' + esc(r.title) + '</h4><ul class="tight">' + r.items.map((i) => '<li>' + esc(i) + '</li>').join('') + '</ul>').join('');
  }

  function statusSeg() {
    const opts = [['all', 'All'], ['validated', 'Validated'], ['in progress', 'In progress']];
    $('statusSeg').innerHTML = opts.map((o) => '<button data-k="' + o[0] + '" aria-pressed="' + (state.status === o[0]) + '">' + o[1] + '</button>').join('');
    $('statusSeg').querySelectorAll('button').forEach((b) => b.addEventListener('click', () => { state.status = b.dataset.k; statusSeg(); dag(); }));
  }

  const safe = (fn) => { try { fn(); } catch (e) { console.error(fn.name, e); } };
  [header, ribbon, steps, filters, chapter, statusSeg, dag, inspector, timeline, sankey, table, tmSeg, treemap, testbars, matrices].forEach(safe);
  $('foundEdges').addEventListener('change', (e) => { state.foundEdges = e.target.checked; dag(); });
  let rz; window.addEventListener('resize', () => { clearTimeout(rz); rz = setTimeout(dag, 150); });
})();
