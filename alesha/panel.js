/* Alesha model switcher for Tundra web UI (injected by alesha/server.py) */
(function () {
  if (window.__aleshaPanelLoaded) return;
  window.__aleshaPanelLoaded = true;

  var st = { active: null, phase: null, message: '', presets: [], open: false, timer: null,
             pending: null, error: '', hardware: null, mcp: null, showAll: false, fitOnly: false, confirm: null };
  var els = {};

  function injectCss() {
    if (document.getElementById('alesha-style')) return;
    var s = document.createElement('style');
    s.id = 'alesha-style';
    s.textContent = [
      '.alesha{position:relative;display:inline-flex;align-items:center;font-family:var(--st-font,system-ui,sans-serif);z-index:60}',
      '.a-btn{display:inline-flex;align-items:center;gap:8px;height:36px;padding:0 12px 0 11px;border-radius:999px;border:1px solid var(--st-line,#cbd5e1);background:var(--st-surface,#fff);color:var(--st-ink,#1e293b);font:600 13px var(--st-font,system-ui,sans-serif);cursor:pointer;box-shadow:0 1px 2px rgba(15,23,42,.07);transition:border-color .15s,box-shadow .15s,background .15s}',
      '.a-btn:hover{border-color:var(--st-focus,#0ea5e9);box-shadow:0 2px 10px rgba(14,165,233,.18)}',
      '.a-btn:disabled{opacity:.75;cursor:default}',
      '.a-dot{width:8px;height:8px;border-radius:50%;background:#94a3b8;flex:none}',
      '.a-dot.ok{background:#22c55e}.a-dot.busy{background:#f59e0b;animation:aPulse 1s infinite}.a-dot.err{background:#ef4444}',
      '.a-chev{width:14px;height:14px;flex:none;opacity:.5;transition:transform .18s}',
      '.alesha.open .a-chev{transform:rotate(180deg)}',
      '.a-label{max-width:330px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}',
      '.a-menu{position:fixed;display:none;width:min(440px,94vw);max-height:min(80vh,690px);padding:6px;border-radius:16px;border:1px solid var(--st-line,#cbd5e1);background:var(--st-surface,#fff);color:var(--st-ink,#1e293b);box-shadow:0 18px 50px rgba(15,23,42,.22),0 2px 8px rgba(15,23,42,.08);z-index:9999;box-sizing:border-box}',
      '.alesha.open .a-menu{display:flex;flex-direction:column}',
      '.a-head{display:flex;justify-content:space-between;align-items:center;padding:8px 10px 5px;font:700 11px var(--st-font,system-ui,sans-serif);letter-spacing:.06em;text-transform:uppercase;opacity:.5;flex:none}',
      '.a-bar{display:flex;flex-wrap:wrap;gap:6px;align-items:center;padding:0 6px 6px;flex:none}',
      '.a-chip{display:inline-flex;align-items:center;height:26px;padding:0 10px;border-radius:999px;border:1px solid var(--st-line,#cbd5e1);background:transparent;color:inherit;font:600 11px var(--st-font,system-ui,sans-serif);cursor:pointer}',
      '.a-chip:hover{border-color:var(--st-focus,#0ea5e9)}',
      '.a-chip.on{border-color:var(--st-focus,#0ea5e9);background:rgba(14,165,233,.12);color:var(--st-focus,#0369a1)}',
      '.a-hw{padding:0 10px 6px;font:500 10.5px/1.35 var(--st-font,system-ui,sans-serif);opacity:.55;flex:none}',
      '.a-scroll{overflow-y:auto;overscroll-behavior:contain;padding:0 2px 2px;flex:1 1 auto;min-height:0}',
      '.a-sec{padding:10px 10px 4px;font:700 11px var(--st-font,system-ui,sans-serif);letter-spacing:.05em;text-transform:uppercase;opacity:.48}',
      '.a-item{display:flex;align-items:flex-start;gap:10px;width:100%;box-sizing:border-box;padding:9px 10px;border:0;border-radius:11px;background:transparent;color:inherit;cursor:pointer;text-align:left;font-family:var(--st-font,system-ui,sans-serif);transition:background .12s}',
      '.a-item:hover:not(.dis){background:rgba(14,165,233,.09)}',
      '.a-item.dis{opacity:.6;cursor:default}',
      '.a-item .a-radio{flex:none;width:16px;height:16px;margin-top:2px;border-radius:50%;border:2px solid #94a3b8;box-sizing:border-box;transition:all .12s}',
      '.a-item.sel .a-radio{border-color:var(--st-focus,#0ea5e9);background:radial-gradient(circle,var(--st-focus,#0ea5e9) 0 36%,transparent 42%)}',
      '.a-item .a-txt{min-width:0;display:block;flex:1 1 auto}',
      '.a-item .a-t{display:block;font:650 14px/1.25 var(--st-font,system-ui,sans-serif)}',
      '.a-item .a-s{display:block;margin-top:3px;font:400 12px/1.4 var(--st-font,system-ui,sans-serif);opacity:.68}',
      '.a-badge{display:inline-block;margin-left:7px;padding:1px 7px;border-radius:999px;background:#fef3c7;color:#92400e;font:700 10px var(--st-font,system-ui,sans-serif);vertical-align:2px;white-space:nowrap}',
      '.a-badge.here{background:#dcfce7;color:#166534}',
      '.a-badge.busy{background:#e0f2fe;color:#075985}',
      '.a-badge.bad{background:#fee2e2;color:#991b1b}',
      '.a-badge.muted{background:rgba(100,116,139,.16);color:#475569}',
      '.a-badge.warn{background:#fffbeb;color:#92400e}',
      '.a-prog{margin:8px 0 2px;height:6px;border-radius:999px;background:rgba(100,116,139,.18);overflow:hidden}',
      '.a-prog i{display:block;height:100%;border-radius:999px;background:var(--st-focus,#0ea5e9);transition:width .4s linear}',
      '.a-pmeta{margin-top:5px;font:500 11px/1.35 var(--st-font,system-ui,sans-serif);opacity:.65}',
      '.a-warn{margin-top:5px;padding:5px 7px;border-radius:8px;background:#fffbeb;color:#92400e;font:500 11px/1.35 var(--st-font,system-ui,sans-serif);word-break:break-word}',
      '.a-stop{margin-top:7px;display:inline-flex;align-items:center;height:26px;padding:0 10px;border-radius:999px;border:1px solid var(--st-line,#cbd5e1);background:transparent;color:inherit;font:600 11px var(--st-font,system-ui,sans-serif);cursor:pointer}',
      '.a-stop:hover{border-color:#ef4444;color:#b91c1c}',
      '.a-err2{margin-top:6px;padding:6px 8px;border-radius:8px;background:#fef2f2;color:#991b1b;font:500 11px/1.35 var(--st-font,system-ui,sans-serif);word-break:break-word}',
      '.a-err{margin:2px 4px 6px;padding:8px 10px;border-radius:10px;background:#fef2f2;color:#991b1b;font:500 12px/1.4 var(--st-font,system-ui,sans-serif);max-height:110px;overflow:auto;flex:none}',
      '.a-note{padding:7px 10px 5px;font:400 11px/1.35 var(--st-font,system-ui,sans-serif);opacity:.55;flex:none}',
      '.a-more{display:block;width:calc(100% - 12px);margin:6px;padding:8px 10px;border-radius:10px;border:1px dashed var(--st-line,#cbd5e1);background:transparent;color:inherit;font:600 12px var(--st-font,system-ui,sans-serif);cursor:pointer;text-align:center}',
      '.a-more:hover{border-color:var(--st-focus,#0ea5e9)}',
      '.a-confirm{margin:2px 6px 8px;padding:10px;border-radius:12px;background:#f0f9ff;border:1px solid #bae6fd;color:#0c4a6e;font:500 12px/1.4 var(--st-font,system-ui,sans-serif);flex:none}',
      '.a-confirm .a-ct{font-weight:700;margin-bottom:4px}',
      '.a-confirm .a-cm{margin-bottom:8px;opacity:.85;word-break:break-word}',
      '.a-cbtn{display:inline-flex;align-items:center;height:28px;padding:0 11px;margin-right:6px;border-radius:999px;border:1px solid #0284c7;background:#0284c7;color:#fff;font:600 11px var(--st-font,system-ui,sans-serif);cursor:pointer}',
      '.a-cbtn.sec{background:transparent;color:#0c4a6e;border-color:var(--st-line,#cbd5e1)}',
      '@keyframes aPulse{50%{opacity:.3}}'
    ].join('');
    document.head.appendChild(s);
  }

  function el(tag, cls, text) {
    var e = document.createElement(tag);
    if (cls) e.className = cls;
    if (text != null) e.textContent = text;
    return e;
  }

  function fmtBytes(b) {
    if (b == null) return '';
    if (b >= 1073741824) return (b / 1073741824).toFixed(1).replace('.', ',') + ' ГБ';
    return Math.max(1, Math.round(b / 1048576)) + ' МБ';
  }

  function fmtGb(v) {
    if (v == null) return '';
    return String(Math.round(v * 10) / 10).replace('.', ',') + ' ГБ';
  }

  function fmtSpeed(v) {
    if (!v || v <= 0) return '';
    if (v >= 1048576) return (v / 1048576).toFixed(1).replace('.', ',') + ' МБ/с';
    return Math.max(1, Math.round(v / 1024)) + ' КБ/с';
  }

  function pctOf(d) {
    if (!d || !d.total || d.total <= 0) return null;
    return Math.min(100, Math.floor(100 * d.done / d.total));
  }

  function build() {
    if (document.getElementById('alesha-switch')) return true;
    if (!document.body) return false;
    var anchor = document.getElementById('theme-toggle');
    var parent = null, before = null;
    if (anchor && anchor.parentNode) {
      parent = anchor.parentNode; before = anchor;
    } else {
      parent = document.getElementById('alesha-standalone');
      if (!parent) {
        parent = el('div'); parent.id = 'alesha-standalone';
        parent.style.cssText = 'position:fixed;top:12px;right:12px;z-index:9998';
        document.body.appendChild(parent);
      }
    }
    injectCss();
    var wrap = el('div', 'alesha'); wrap.id = 'alesha-switch';
    var btn = el('button', 'a-btn'); btn.type = 'button';
    btn.id = 'alesha-btn';
    btn.setAttribute('aria-haspopup', 'listbox');
    btn.setAttribute('aria-expanded', 'false');
    btn.title = 'Модель от Алеши. Переключение перезапускает движок Tundra.';
    var dot = el('span', 'a-dot');
    var label = el('span', 'a-label', 'Модель…');
    var chev = document.createElement('span');
    chev.innerHTML = '<svg class="a-chev" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M6 9l6 6 6-6"/></svg>';
    btn.appendChild(dot); btn.appendChild(label); btn.appendChild(chev.firstChild);
    var menu = el('div', 'a-menu'); menu.setAttribute('role', 'listbox');
    wrap.appendChild(btn); wrap.appendChild(menu);
    if (before) parent.insertBefore(wrap, before); else parent.appendChild(wrap);
    els.wrap = wrap; els.btn = btn; els.dot = dot; els.label = label; els.menu = menu;

    btn.addEventListener('click', function (ev) { ev.stopPropagation(); toggle(); });
    document.addEventListener('click', function (ev) { if (st.open && !wrap.contains(ev.target) && !menu.contains(ev.target)) close(); });
    document.addEventListener('keydown', function (ev) { if (ev.key === 'Escape') close(); });
    window.addEventListener('resize', close);
    window.addEventListener('scroll', function (ev) {
      if (!st.open) return;
      var t = ev.target;
      if (t && (t === menu || menu.contains(t))) return;
      close();
    }, true);
    menu.addEventListener('wheel', function (ev) { ev.stopPropagation(); }, { passive: true });
    refresh();
    schedule();
    return true;
  }

  function open() {
    if (st.open) return;
    st.open = true;
    els.wrap.classList.add('open');
    els.btn.setAttribute('aria-expanded', 'true');
    st.menuSig = null;
    renderMenu();
    var r = els.btn.getBoundingClientRect();
    var w = els.menu.offsetWidth;
    var left = Math.max(8, Math.min(window.innerWidth - w - 8, r.right - w));
    els.menu.style.left = left + 'px';
    els.menu.style.top = Math.max(8, r.bottom + 8) + 'px';
  }

  function close() {
    if (!st.open) return;
    st.open = false;
    els.wrap.classList.remove('open');
    els.btn.setAttribute('aria-expanded', 'false');
  }

  function busyPhase() {
    return st.phase === 'switching' || st.phase === 'preparing' || st.phase === 'starting';
  }

  function toggle() {
    if (busyPhase()) return;
    if (st.open) close(); else open();
  }

  function getJSON(url, opts) {
    var o = Object.assign({ cache: 'no-store' }, opts || {});
    return fetch(url, o).then(function (r) {
      return r.json().then(function (j) {
        if (!r.ok) throw new Error((j && j.error && j.error.message) || ('HTTP ' + r.status));
        return j;
      });
    });
  }

  function activePreset() {
    for (var i = 0; i < st.presets.length; i++) if (st.presets[i].id === st.active) return st.presets[i];
    return null;
  }

  function activeJob() {
    for (var i = 0; i < st.presets.length; i++) {
      var d = st.presets[i].download;
      if (d && (d.state === 'downloading' || d.state === 'queued' || d.state === 'preparing')) {
        return { p: st.presets[i], download: d };
      }
    }
    return null;
  }

  function renderButton() {
    var p = activePreset();
    var busy = busyPhase();
    var job = activeJob();
    els.btn.disabled = busy;
    var dot = '', label = '';
    if (busy) {
      dot = 'busy';
      label = st.phase === 'switching' ? 'Переключаю модель…' : st.phase === 'preparing' ? 'Готовлю модель…' : 'Загружаю модель…';
    } else if (job) {
      dot = 'busy';
      if (job.download.state === 'preparing') label = 'Готовлю модель…';
      else {
        var pct = pctOf(job.download);
        label = pct == null ? 'Скачиваю модель…' : 'Скачиваю модель… ' + pct + '%';
      }
    } else if (st.phase === 'error') {
      dot = 'err'; label = 'Модель не запустилась';
    } else if (p) {
      dot = 'ok'; label = 'Модель: ' + (p.short || p.title);
    } else if (st.phase === 'empty') {
      label = 'Выберите модель';
    } else {
      label = 'Модель…';
    }
    els.dot.className = 'a-dot ' + dot;
    els.label.textContent = label;
  }

  function badge(parent, text, cls) {
    parent.appendChild(el('span', 'a-badge' + (cls ? ' ' + cls : ''), text));
  }

  function metaParts(p) {
    var parts = [];
    if (p.need_gb != null && p.need_gb > 0) parts.push('скачать ~' + fmtGb(p.need_gb));
    else if (p.need_gb === 0 && p.available) parts.push('файлы на месте');
    var res = p.resources || {};
    if (res.vram_gb != null) parts.push('VRAM ≥ ' + res.vram_gb + ' ГБ');
    if (res.ram_gb != null) parts.push('RAM ≥ ' + res.ram_gb + ' ГБ');
    return parts;
  }

  function renderItem(p, busy, job) {
    var d = p.download || null;
    var isCurrent = (p.id === st.active && st.phase === 'ready');
    var downloading = d && (d.state === 'downloading' || d.state === 'queued');
    var preparingJob = d && d.state === 'preparing';
    var jobHere = downloading || preparingJob;
    var blocked = busy || (job && !jobHere);
    var clickable = !blocked && p.supported && !isCurrent && !jobHere;
    var node;
    if (clickable) {
      node = el('button', 'a-item' + (isCurrent ? ' sel' : ''));
      node.type = 'button';
      node.addEventListener('click', function (ev) { ev.stopPropagation(); pick(p.id, false); });
    } else {
      node = el('div', 'a-item' + (isCurrent ? ' sel' : '') + ' dis');
    }
    node.setAttribute('role', 'option');
    node.setAttribute('aria-selected', isCurrent ? 'true' : 'false');
    if (!clickable) node.setAttribute('aria-disabled', 'true');
    if (p.tech) node.title = p.tech + (p.unsupported ? ' · ' + p.unsupported : '');
    node.appendChild(el('span', 'a-radio'));
    var txt = el('span', 'a-txt');
    var t = el('span', 'a-t');
    t.appendChild(document.createTextNode(p.title));
    if (isCurrent) badge(t, 'сейчас', 'here');
    if (!p.supported) {
      badge(t, p.unsupported || 'недоступно', 'muted');
    } else {
      if (downloading) badge(t, pctOf(d) == null ? 'скачиваю' : pctOf(d) + '%', 'busy');
      else if (preparingJob) badge(t, 'готовлю…', 'busy');
      else if (d && d.state === 'error') badge(t, 'ошибка', 'bad');
      else if (!p.available) badge(t, (p.missing != null && p.missing > 0) ? ('нужно ' + fmtBytes(p.missing)) : 'скачать', '');
      if (p.fits === false) badge(t, 'не для этого ПК', 'warn');
    }
    txt.appendChild(t);
    if (p.hint) txt.appendChild(el('span', 'a-s', p.hint));
    var mp = metaParts(p);
    if (mp.length) txt.appendChild(el('div', 'a-pmeta', mp.join(' · ')));
    var warn = p.warning || '';
    if (p.fits === false && p.issues && p.issues.length) {
      warn = (warn ? warn + ' ' : '') + 'Не подходит: ' + p.issues.join('; ') + '.';
    }
    if (warn) txt.appendChild(el('div', 'a-warn', warn));
    if (downloading) {
      var pct = pctOf(d);
      var bar = el('div', 'a-prog');
      var fill = el('i');
      fill.style.width = (pct == null ? 2 : Math.max(2, pct)) + '%';
      bar.appendChild(fill);
      bar.setAttribute('role', 'progressbar');
      txt.appendChild(bar);
      var parts = [];
      if (pct != null) parts.push('Скачано ' + pct + '%');
      parts.push(fmtBytes(d.done) + ' из ' + fmtBytes(d.total));
      if (d.speed > 0) parts.push(fmtSpeed(d.speed));
      txt.appendChild(el('div', 'a-pmeta', parts.join(' · ')));
      if (d.current) {
        var cur = d.current.split('/').pop();
        txt.appendChild(el('div', 'a-pmeta', 'Сейчас: ' + cur));
      }
      var stop = el('button', 'a-stop', 'Остановить');
      stop.type = 'button';
      stop.addEventListener('click', function (ev) { ev.stopPropagation(); cancel(p.id); });
      txt.appendChild(stop);
    } else if (preparingJob) {
      txt.appendChild(el('div', 'a-pmeta', 'Файлы на месте, собираю конфиг модели…'));
    } else if (d && d.state === 'error' && d.message) {
      txt.appendChild(el('div', 'a-err2', d.message));
    }
    node.appendChild(txt);
    return node;
  }

  function fitsPc(p) {
    if (!p.supported) return false;
    if (p.fits === false) return false;
    if (p.disk_ok === false) return false;
    return true;
  }

  function section(scroll, title, items, busy, job) {
    if (!items.length) return;
    scroll.appendChild(el('div', 'a-sec', title));
    items.forEach(function (p) { scroll.appendChild(renderItem(p, busy, job)); });
  }

  function renderConfirm(menu) {
    var c = st.confirm;
    if (!c) return;
    var box = el('div', 'a-confirm');
    box.appendChild(el('div', 'a-ct', c.message || 'Скачать модель и переключиться?'));
    var extra = [];
    if (c.warning) extra.push(c.warning);
    if (c.issues && c.issues.length) extra.push('Проверка ПК: ' + c.issues.join('; ') + '.');
    if (extra.length) box.appendChild(el('div', 'a-cm', extra.join(' ')));
    var ok = el('button', 'a-cbtn', 'Скачать и переключить');
    ok.type = 'button';
    ok.addEventListener('click', function (ev) {
      ev.stopPropagation();
      var id = c.id; st.confirm = null; pick(id, true);
    });
    var no = el('button', 'a-cbtn sec', 'Отмена');
    no.type = 'button';
    no.addEventListener('click', function (ev) {
      ev.stopPropagation(); st.confirm = null; renderMenu();
    });
    box.appendChild(ok); box.appendChild(no);
    menu.appendChild(box);
  }

  function renderMenu() {
    var menu = els.menu;
    var old = menu.querySelector('.a-scroll');
    var prevTop = old ? old.scrollTop : 0;
    menu.innerHTML = '';
    var head = el('div', 'a-head'); head.appendChild(el('span', null, 'Модель от Алеши'));
    menu.appendChild(head);
    var banner = st.phase === 'error' ? (st.message || '') : (st.error || '');
    if (banner) menu.appendChild(el('div', 'a-err', 'Не получилось: ' + banner));
    renderConfirm(menu);
    var bar = el('div', 'a-bar');
    var fitBtn = el('button', 'a-chip' + (st.fitOnly ? ' on' : ''), 'Подходит моему ПК');
    fitBtn.type = 'button';
    fitBtn.title = 'Скрыть модели, которым не хватает видеопамяти, памяти или места на диске';
    fitBtn.addEventListener('click', function (ev) { ev.stopPropagation(); st.fitOnly = !st.fitOnly; renderMenu(); });
    bar.appendChild(fitBtn);
    menu.appendChild(bar);
    var hw = st.hardware || {};
    var hwParts = [];
    if (hw.vram_gb != null) hwParts.push('VRAM ' + fmtGb(hw.vram_gb));
    if (hw.ram_gb != null) hwParts.push('RAM ' + fmtGb(hw.ram_gb));
    if (hw.free_disk_gb != null) hwParts.push('свободно на диске ' + fmtGb(hw.free_disk_gb));
    if (hwParts.length) menu.appendChild(el('div', 'a-hw', 'Этот ПК: ' + hwParts.join(' · ')));
    var scroll = el('div', 'a-scroll');
    menu.appendChild(scroll);
    var busy = busyPhase();
    var job = activeJob();
    var all = st.presets.filter(function (p) { return !st.fitOnly || fitsPc(p); });
    var main = all.filter(function (p) { return p.tier === 'main'; });
    var exp = all.filter(function (p) { return p.tier === 'experimental'; });
    var cat = all.filter(function (p) { return p.tier !== 'main' && p.tier !== 'experimental'; });
    section(scroll, 'Основные', main, busy, job);
    section(scroll, 'Экспериментальные', exp, busy, job);
    if (cat.length) {
      if (st.showAll) {
        var lastModel = null;
        scroll.appendChild(el('div', 'a-sec', 'Полный каталог'));
        cat.forEach(function (p) {
          if (p.model && p.model !== lastModel) {
            lastModel = p.model;
            scroll.appendChild(el('div', 'a-sec', p.model));
          }
          scroll.appendChild(renderItem(p, busy, job));
        });
        var less = el('button', 'a-more', 'Свернуть каталог');
        less.type = 'button';
        less.addEventListener('click', function (ev) { ev.stopPropagation(); st.showAll = false; renderMenu(); });
        scroll.appendChild(less);
      } else {
        var more = el('button', 'a-more', 'Показать полный каталог (' + cat.length + ')');
        more.type = 'button';
        more.addEventListener('click', function (ev) { ev.stopPropagation(); st.showAll = true; renderMenu(); });
        scroll.appendChild(more);
      }
    }
    if (st.fitOnly && !main.length && !exp.length && !cat.length) {
      scroll.appendChild(el('div', 'a-note', 'На этом ПК подходящих моделей не нашлось. Снимите фильтр, чтобы увидеть весь каталог.'));
    }
    var note = 'Переключение занимает обычно 25–95 секунд: движок перезапускается. Недостающие модели скачиваются по клику после подтверждения.';
    menu.appendChild(el('div', 'a-note', note));
    if (st.mcp && !st.mcp.present) {
      menu.appendChild(el('div', 'a-note', 'Инструменты (MCP) в веб-чате не подключены: добавьте alesha/mcp.json и перезапустите сервер.'));
    } else if (st.mcp && st.mcp.present) {
      menu.appendChild(el('div', 'a-note', 'MCP-инструменты подключены из alesha/mcp.json.'));
    }
    var sc = menu.querySelector('.a-scroll');
    if (sc && prevTop) sc.scrollTop = prevTop;
  }

  function render(data) {
    st.active = data.active;
    st.phase = data.phase;
    st.message = data.message || '';
    st.presets = data.presets || [];
    st.hardware = data.hardware || null;
    st.mcp = data.mcp || null;
    var rec = document.getElementById('alesha-recovery-text');
    if (rec) {
      if (data.phase === 'error' && data.message) rec.textContent = 'Ошибка: ' + data.message;
      else if (data.phase === 'empty') rec.textContent = data.message || 'Выберите модель в меню справа.';
      else rec.textContent = 'Выберите модель в меню справа. Недостающие файлы можно скачать прямо из меню.';
    }
    if (st.phase !== 'error') st.error = st.error || '';
    if (st.pending && data.active === st.pending && data.phase === 'ready') {
      location.reload();
      return;
    }
    if (st.pending && data.phase === 'error') st.pending = null;
    renderButton();
    if (st.open) {
      var sig = JSON.stringify([st.active, st.phase, st.message, st.error, st.presets, st.hardware, st.mcp, st.fitOnly, st.showAll, st.confirm]);
      if (sig !== st.menuSig) { st.menuSig = sig; renderMenu(); }
    }
  }

  function refresh() {
    return getJSON('/alesha/status').then(render).catch(function (e) {
      els.dot.className = 'a-dot err';
      els.label.textContent = 'Панель недоступна';
      els.btn.title = String(e && e.message || e);
    });
  }

  function schedule() {
    if (st.timer) clearTimeout(st.timer);
    st.timer = setTimeout(function () { refresh().then(schedule); }, 1500);
  }

  function pick(id, confirm) {
    if (!id || busyPhase()) return;
    st.error = '';
    st.pending = id;
    close();
    getJSON('/alesha/select', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ id: id, confirm: !!confirm })
    }).then(function (res) {
      if (res && res.need_confirm) {
        st.pending = null;
        st.confirm = res;
        open();
        return;
      }
      refresh();
    }).catch(function (e) {
      st.pending = null;
      st.error = String(e && e.message || e);
      renderButton();
      refresh();
    });
  }

  function cancel(id) {
    getJSON('/alesha/cancel', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ id: id })
    }).then(function () {
      st.error = '';
      if (st.pending === id) st.pending = null;
      refresh();
    }).catch(function (e) {
      st.error = String(e && e.message || e);
      refresh();
    });
  }

  function boot() {
    if (!build()) setTimeout(boot, 300);
  }
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', boot);
  else boot();
})();
