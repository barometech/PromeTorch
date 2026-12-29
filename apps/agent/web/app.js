// promecode — окно. Страница ничего не решает сама: она показывает события,
// которые присылает программа, и отправляет ей команды. Текст модели и вывод
// инструментов попадают в документ только как текст (textContent), не как разметка.
'use strict';
(() => {

const $ = (id) => document.getElementById(id);
const NS = 'http://www.w3.org/2000/svg';
const ICONS = {
  plus: 'M12 5v14M5 12h14',
  up: 'M12 19V5M6 11l6-6 6 6',
  down: 'M12 5v14M6 13l6 6 6-6',
  stop: 'M7.5 7.5h9v9h-9z',
  x: 'M6 6l12 12M18 6L6 18',
  chev: 'M9 6l6 6-6 6',
  check: 'M5 12.5l4.5 4.5L19 7.5',
  undo: 'M8 8L4 12l4 4M4 12h11a5 5 0 0 1 0 10h-2',
  diff: 'M7 4v8M3 8h8M13 18h8M17 4v6M14 7h6',
  sidebar: 'M4 5h16v14H4zM9.5 5v14',
  list: 'M9 6h11M9 12h11M9 18h11M4.5 6h.01M4.5 12h.01M4.5 18h.01',
  folder: 'M3.5 7.5a2 2 0 0 1 2-2h4l2 2.5h7a2 2 0 0 1 2 2v7.5a2 2 0 0 1-2 2h-13a2 2 0 0 1-2-2z',
  doc: 'M7 3.5h7l4 4V19a1.5 1.5 0 0 1-1.5 1.5h-9A1.5 1.5 0 0 1 6 19V5a1.5 1.5 0 0 1 1-1.5zM14 3.5v4h4',
  refresh: 'M19.5 12a7.5 7.5 0 1 1-2.3-5.4M19.5 4.5v4h-4',
  external: 'M14 5h5v5M19 5l-8 8M11 6.5H6.5A1.5 1.5 0 0 0 5 8v9.5A1.5 1.5 0 0 0 6.5 19H16a1.5 1.5 0 0 0 1.5-1.5V13',
  back: 'M15 6l-6 6 6 6',
  moon: 'M20 14.5A8 8 0 1 1 9.5 4a6.5 6.5 0 0 0 10.5 10.5z',
  sun: 'M12 8a4 4 0 1 0 0 8 4 4 0 0 0 0-8zM12 2v2M12 20v2M2 12h2M20 12h2M5 5l1.5 1.5M17.5 17.5L19 19M5 19l1.5-1.5M17.5 6.5L19 5',
};
function icon(name) {
  const svg = document.createElementNS(NS, 'svg');
  svg.setAttribute('viewBox', '0 0 24 24');
  const p = document.createElementNS(NS, 'path');
  p.setAttribute('d', ICONS[name] || '');
  svg.appendChild(p);
  return svg;
}
function ic(name, cls) {
  const s = el('span', 'ic' + (cls ? ' ' + cls : ''));
  s.appendChild(icon(name));
  return s;
}
function el(tag, cls, text) {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text != null) e.textContent = text;
  return e;
}
function btn(cls, label, onClick) {
  const b = el('button', cls, label);
  b.type = 'button';
  if (onClick) b.addEventListener('click', onClick);
  return b;
}

// ---------- числа и слова ----------
function plural(n, one, few, many) {
  const a = Math.abs(n) % 100, b = a % 10;
  if (a > 10 && a < 20) return many;
  if (b === 1) return one;
  if (b >= 2 && b <= 4) return few;
  return many;
}
function fmtMs(ms) {
  if (ms < 1000) return Math.round(ms) + ' мс';
  const s = ms / 1000;
  if (s < 10) return s.toFixed(1).replace('.', ',') + ' с';
  if (s < 60) return Math.round(s) + ' с';
  const m = Math.floor(s / 60);
  return m + ' мин ' + String(Math.round(s - m * 60)).padStart(2, '0') + ' с';
}
function fmtCount(n) {
  if (n < 1000) return String(n);
  if (n < 10000) return (n / 1000).toFixed(1).replace('.', ',') + 'k';
  if (n < 1000000) return Math.round(n / 1000) + 'k';
  return (n / 1000000).toFixed(1).replace('.', ',') + 'M';
}
const ANSI = /\x1b\[[0-9;?]*[ -\/]*[@-~]|\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)|\x1b[@-Z\\-_]/g;
const clean = (s) => String(s || '').replace(ANSI, '');

// ---------- состояние ----------
const S = {
  meta: {}, replay: true, stick: true,
  text: null, think: null, tools: new Map(), perm: null,
  step: 0, phase: '', turnStart: 0, firstUser: '',
  showThinking: localStorage.getItem('pa.thinking') === '1',
  split: localStorage.getItem('pa.split') === '1',
  panelFile: null, history: [], histPos: -1, slashSel: 0,
  tab: 'changes', agents: new Map(), gate: [], filesDir: '', fileOpen: null, viewPath: null, viewKind: null, viewTimer: 0,
};
const feed = $('feed'), scroller = $('scroll'), input = $('input');

// ---------- разметка ответа (Markdown → узлы) ----------
const RE_LINK = /\[([^\]\n]+)\]\(([^)\s]+)\)/y;
const RE_URL = /https?:\/\/[^\s<>()]+[^\s<>().,;:!?'"]/y;
const RE_WORD = /[\p{L}\p{N}]/u;

function findClose(s, mark, from) {
  let j = from;
  while ((j = s.indexOf(mark, j)) >= 0) {
    if (mark.length === 1 && s[j + 1] === mark) { j += 2; continue; }
    if (/\s/.test(s[j - 1]) || j === from) { j += mark.length; continue; }
    if (mark[0] === '_' && j + mark.length < s.length && RE_WORD.test(s[j + mark.length])) { j += mark.length; continue; }
    return j;
  }
  return -1;
}
function link(href, text) {
  const a = el('a', null, text);
  a.href = href;
  a.target = '_blank';
  a.rel = 'noopener noreferrer';
  return a;
}
function inline(parent, s) {
  let i = 0, buf = '';
  const flush = () => { if (buf) { parent.appendChild(document.createTextNode(buf)); buf = ''; } };
  while (i < s.length) {
    const c = s[i];
    if (c === '\\' && i + 1 < s.length && /[\\`*_{}\[\]()#+\-.!~|>]/.test(s[i + 1])) { buf += s[i + 1]; i += 2; continue; }
    if (c === '`') {
      let n = 1;
      while (s[i + n] === '`') n++;
      const close = s.indexOf('`'.repeat(n), i + n);
      if (close >= 0) {
        flush();
        let t = s.slice(i + n, close);
        if (n > 1) t = t.replace(/^ | $/g, '');
        parent.appendChild(el('code', null, t));
        i = close + n;
        continue;
      }
    }
    if (c === '*' || c === '_') {
      const two = s[i + 1] === c, mark = two ? c + c : c, start = i + mark.length;
      const inWord = c === '_' && i > 0 && RE_WORD.test(s[i - 1]);
      if (!inWord && start < s.length && !/\s/.test(s[start])) {
        const close = findClose(s, mark, start);
        if (close > start) {
          flush();
          const e = el(two ? 'strong' : 'em');
          inline(e, s.slice(start, close));
          parent.appendChild(e);
          i = close + mark.length;
          continue;
        }
      }
    }
    if (c === '~' && s[i + 1] === '~') {
      const close = s.indexOf('~~', i + 2);
      if (close > i + 2) {
        flush();
        const e = el('del');
        inline(e, s.slice(i + 2, close));
        parent.appendChild(e);
        i = close + 2;
        continue;
      }
    }
    if (c === '[') {
      RE_LINK.lastIndex = i;
      const m = RE_LINK.exec(s);
      if (m && /^https?:\/\//i.test(m[2])) {
        flush();
        const a = link(m[2], '');
        inline(a, m[1]);
        parent.appendChild(a);
        i += m[0].length;
        continue;
      }
    }
    if (c === 'h' && (i === 0 || /[\s(«"']/.test(s[i - 1]))) {
      RE_URL.lastIndex = i;
      const m = RE_URL.exec(s);
      if (m) { flush(); parent.appendChild(link(m[0], m[0])); i += m[0].length; continue; }
    }
    buf += c;
    i++;
  }
  flush();
}

const KW = {
  c: 'alignas alignof auto bool break case catch char class const constexpr continue default delete do double else enum explicit extern false float for friend goto if inline int long mutable namespace new noexcept nullptr operator override private protected public return short signed sizeof static struct switch template this throw true try typedef typename union unsigned using virtual void volatile while',
  js: 'as async await break case catch class const continue debugger default delete do else enum export extends false finally for from function if implements import in instanceof interface let new null of private protected public readonly return static super switch this throw true try type typeof undefined var void while yield',
  py: 'and as assert async await break class continue def del elif else except False finally for from global if import in is lambda None nonlocal not or pass raise return self True try while with yield',
  go: 'break case chan const continue default defer else fallthrough false for func go goto if import interface map nil package range return select struct switch true type var',
  rs: 'as async await break const continue crate dyn else enum extern false fn for if impl in let loop match mod move mut pub ref return self Self static struct super trait true type unsafe use where while',
  sh: 'case do done echo elif else esac exit export fi for function if in local return set then unset until while',
};
const LANG = { c: 'c', h: 'c', cc: 'c', cpp: 'c', cxx: 'c', hpp: 'c', 'c++': 'c', cs: 'c', java: 'c', kotlin: 'c', swift: 'c',
  js: 'js', jsx: 'js', ts: 'js', tsx: 'js', javascript: 'js', typescript: 'js', json: 'js', json5: 'js',
  py: 'py', python: 'py', go: 'go', golang: 'go', rs: 'rs', rust: 'rs',
  sh: 'sh', bash: 'sh', zsh: 'sh', shell: 'sh', console: 'sh', powershell: 'sh', ps1: 'sh', yaml: 'sh', yml: 'sh', toml: 'sh', ini: 'sh', cmake: 'sh', dockerfile: 'sh', makefile: 'sh' };
const KWSET = {};
for (const k in KW) KWSET[k] = new Set(KW[k].split(' '));
const RE_TOK = /(\/\/[^\n]*|\/\*[\s\S]*?(?:\*\/|$))|(#[^\n]*)|("(?:\\.|[^"\\\n])*"?|'(?:\\.|[^'\\\n])*'?|`(?:\\.|[^`\\])*`?)|(\b\d[\w.]*)|([A-Za-z_$][\w$]*)|(\s+|[^\sA-Za-z_$\d"'`#\/]+|.)/gy;
function highlight(pre, code, lang) {
  const fam = LANG[(lang || '').toLowerCase()];
  if (!fam || code.length > 60000) { pre.textContent = code; return; }
  const slash = fam !== 'py' && fam !== 'sh', hash = fam === 'py' || fam === 'sh';
  const kw = KWSET[fam];
  let plain = '';
  const flush = () => { if (plain) { pre.appendChild(document.createTextNode(plain)); plain = ''; } };
  const tok = (cls, t) => { flush(); pre.appendChild(el('span', cls, t)); };
  RE_TOK.lastIndex = 0;
  let m;
  while ((m = RE_TOK.exec(code))) {
    if (m[1] !== undefined) { if (slash) tok('tk-c', m[1]); else plain += m[1]; }
    else if (m[2] !== undefined) { if (hash) tok('tk-c', m[2]); else plain += m[2]; }
    else if (m[3] !== undefined) tok('tk-s', m[3]);
    else if (m[4] !== undefined) tok('tk-n', m[4]);
    else if (m[5] !== undefined) {
      if (kw.has(m[5])) tok('tk-k', m[5]);
      else if (code[RE_TOK.lastIndex] === '(') tok('tk-f', m[5]);
      else plain += m[5];
    } else plain += m[0];
    if (m[0] === '') RE_TOK.lastIndex++;
  }
  flush();
}
function codeBlock(code, lang) {
  const box = el('div', 'code');
  const head = el('div', 'code-head');
  head.appendChild(el('span', null, lang || 'текст'));
  head.appendChild(el('span', 'grow'));
  const copy = btn('copy', 'копировать', () => {
    navigator.clipboard.writeText(code).then(() => {
      copy.textContent = 'скопировано';
      setTimeout(() => { copy.textContent = 'копировать'; }, 1400);
    }, () => toast('буфер обмена недоступен', true));
  });
  head.appendChild(copy);
  box.appendChild(head);
  const pre = el('pre');
  highlight(pre, code, lang);
  box.appendChild(pre);
  return box;
}

const RE_FENCE = /^\s{0,3}(`{3,}|~{3,})\s*([^\s`]*)/;
const RE_ITEM = /^(\s*)([-*+]|\d{1,9}[.)])\s+(.*)$/;
const RE_HR = /^\s{0,3}([-*_])(\s*\1){2,}\s*$/;
const RE_HEAD = /^\s{0,3}(#{1,6})\s+(.*?)\s*#*\s*$/;
const RE_TSEP = /^\s*\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?\s*$/;
const indentOf = (s) => s.replace(/\t/g, '    ').length;
function cells(line) {
  let t = line.trim();
  if (t.startsWith('|')) t = t.slice(1);
  if (t.endsWith('|') && !t.endsWith('\\|')) t = t.slice(0, -1);
  return t.split(/(?<!\\)\|/).map((c) => c.trim().replace(/\\\|/g, '|'));
}
function listNode(lines) {
  const make = (marker) => {
    const ordered = /\d/.test(marker);
    const node = el(ordered ? 'ol' : 'ul');
    if (ordered && parseInt(marker, 10) !== 1) node.start = parseInt(marker, 10);
    return node;
  };
  const first = RE_ITEM.exec(lines[0]);
  const root = make(first[2]);
  const stack = [{ node: root, indent: indentOf(first[1]), li: null, parts: [] }];
  const commit = (lvl) => {
    if (lvl.li && lvl.parts.length) {
      const holder = el('span');
      inline(holder, lvl.parts.join(' '));
      lvl.li.insertBefore(holder, lvl.li.firstChild);
      while (holder.firstChild) lvl.li.insertBefore(holder.firstChild, holder);
      holder.remove();
    }
    lvl.parts = [];
  };
  for (const line of lines) {
    const m = RE_ITEM.exec(line);
    if (!m) {
      if (line.trim()) stack[stack.length - 1].parts.push(line.trim());
      continue;
    }
    const ind = indentOf(m[1]);
    while (stack.length > 1 && ind < stack[stack.length - 1].indent) { commit(stack[stack.length - 1]); stack.pop(); }
    let top = stack[stack.length - 1];
    if (ind >= top.indent + 2 && top.li) {
      commit(top);
      const child = make(m[2]);
      top.li.appendChild(child);
      top = { node: child, indent: ind, li: null, parts: [] };
      stack.push(top);
    } else {
      commit(top);
    }
    top.li = el('li');
    top.node.appendChild(top.li);
    const task = /^\[([ xX])\]\s+(.*)$/.exec(m[3]);
    top.parts = [task ? (task[1] === ' ' ? '☐ ' : '☑ ') + task[2] : m[3]];
  }
  while (stack.length) commit(stack.pop());
  return root;
}
function markdown(src) {
  const out = document.createDocumentFragment();
  const lines = src.replace(/\r\n?/g, '\n').split('\n');
  let i = 0;
  const startsBlock = (l, next) => RE_FENCE.test(l) || RE_HEAD.test(l) || RE_HR.test(l) || /^\s{0,3}>/.test(l) || RE_ITEM.test(l) ||
    (l.includes('|') && next !== undefined && RE_TSEP.test(next));
  while (i < lines.length) {
    const line = lines[i];
    if (!line.trim()) { i++; continue; }
    let m = RE_FENCE.exec(line);
    if (m) {
      const fence = m[1], lang = m[2], body = [];
      i++;
      while (i < lines.length && !(lines[i].trim().startsWith(fence[0].repeat(fence.length)) && /^\s*[`~]+\s*$/.test(lines[i]))) body.push(lines[i++]);
      i++;
      out.appendChild(codeBlock(body.join('\n'), lang));
      continue;
    }
    if ((m = RE_HEAD.exec(line))) {
      const hN = el('h' + Math.min(4, m[1].length));
      inline(hN, m[2]);
      out.appendChild(hN);
      i++;
      continue;
    }
    if (RE_HR.test(line)) { out.appendChild(el('hr')); i++; continue; }
    if (/^\s{0,3}>/.test(line)) {
      const body = [];
      while (i < lines.length && /^\s{0,3}>/.test(lines[i])) body.push(lines[i++].replace(/^\s{0,3}>\s?/, ''));
      const q = el('blockquote');
      q.appendChild(markdown(body.join('\n')));
      out.appendChild(q);
      continue;
    }
    if (line.includes('|') && i + 1 < lines.length && RE_TSEP.test(lines[i + 1]) && lines[i + 1].includes('-')) {
      const table = el('table'), thead = el('thead'), tbody = el('tbody'), hr = el('tr');
      for (const c of cells(line)) { const th = el('th'); inline(th, c); hr.appendChild(th); }
      thead.appendChild(hr);
      i += 2;
      while (i < lines.length && lines[i].includes('|') && lines[i].trim()) {
        const tr = el('tr');
        for (const c of cells(lines[i])) { const td = el('td'); inline(td, c); tr.appendChild(td); }
        tbody.appendChild(tr);
        i++;
      }
      table.appendChild(thead);
      table.appendChild(tbody);
      out.appendChild(table);
      continue;
    }
    if (RE_ITEM.test(line)) {
      const body = [];
      while (i < lines.length) {
        const l = lines[i];
        if (RE_ITEM.test(l) || (l.trim() && /^\s{2,}/.test(l) && !RE_FENCE.test(l))) { body.push(l); i++; continue; }
        if (!l.trim() && i + 1 < lines.length && (RE_ITEM.test(lines[i + 1]) || /^\s{2,}\S/.test(lines[i + 1]))) { i++; continue; }
        break;
      }
      out.appendChild(listNode(body));
      continue;
    }
    const para = [];
    while (i < lines.length && lines[i].trim() && !(para.length && startsBlock(lines[i], lines[i + 1]))) para.push(lines[i++].trim());
    const p = el('p');
    inline(p, para.join('\n'));
    out.appendChild(p);
  }
  return out;
}

// ---------- дифф ----------
function lineText(l) {
  const s = el('span', 'tx');
  if (l.h) {
    s.appendChild(document.createTextNode(l.h[0]));
    s.appendChild(el('mark', null, l.h[1]));
    s.appendChild(document.createTextNode(l.h[2]));
  } else {
    s.textContent = l.t || '';
  }
  return s;
}
function diffRows(d, split) {
  const rows = [];
  d.hunks.forEach((h, hi) => {
    if (hi > 0 || h.old_start > 1 || h.new_start > 1) rows.push(el('div', 'gap', '⋯ строка ' + (h.new_start || h.old_start)));
    if (!split) {
      for (const l of h.lines) {
        const r = el('div', 'dl' + (l.o === '+' ? ' add' : l.o === '-' ? ' del' : ''));
        r.appendChild(el('span', 'no', l.a != null ? String(l.a) : ''));
        r.appendChild(el('span', 'no', l.b != null ? String(l.b) : ''));
        r.appendChild(el('span', 'sg', l.o === ' ' ? '' : l.o === '-' ? '−' : '+'));
        r.appendChild(lineText(l));
        rows.push(r);
      }
      return;
    }
    let dels = [], adds = [];
    const pair = (a, b) => {
      const r = el('div', 'dl');
      r.appendChild(el('span', 'no', a ? String(a.a) : ''));
      const left = a ? lineText(a) : el('span', 'tx');
      left.classList.add(a ? (a.o === '-' ? 'l-del' : 'l-ctx') : 'l-none');
      r.appendChild(left);
      const no2 = el('span', 'no mid', b ? String(b.b) : '');
      r.appendChild(no2);
      const right = b ? lineText(b) : el('span', 'tx');
      right.classList.add(b ? (b.o === '+' ? 'l-add' : 'l-ctx') : 'l-none');
      r.appendChild(right);
      rows.push(r);
    };
    const flush = () => {
      for (let k = 0; k < Math.max(dels.length, adds.length); k++) pair(dels[k], adds[k]);
      dels = [];
      adds = [];
    };
    for (const l of h.lines) {
      if (l.o === '-') dels.push(l);
      else if (l.o === '+') adds.push(l);
      else { flush(); pair(l, l); }
    }
    flush();
  });
  return rows;
}
function diffView(d, limit, withHead, wide) {
  const host = el('div', 'diff-host');
  host._d = d;
  host._limit = limit;
  host._head = withHead !== false;
  host._wide = !!wide;
  paintDiff(host);
  return host;
}
function paintDiff(host) {
  // «Рядом» — только в панели «Изменения»: она под это расширяется. В ленте дифф всегда в один столбец,
  // иначе в узкой колонке строки кода рвутся на переносах.
  const d = host._d, split = S.split && host._wide && window.innerWidth > 1100;
  const box = el('div', 'diff' + (split ? ' split' : ''));
  if (host._head) {
    const head = el('div', 'diff-head');
    head.appendChild(el('span', 'diff-path', d.path));
    if (d.created) head.appendChild(el('span', 'tag', 'новый файл'));
    if (d.deleted) head.appendChild(el('span', 'tag', 'удалён'));
    head.appendChild(el('span', 'grow'));
    head.appendChild(el('span', 'plus', '+' + d.added));
    head.appendChild(el('span', 'minus', '−' + d.removed));
    box.appendChild(head);
  }
  const rows = diffRows(d, split);
  const lim = host._limit || rows.length;
  rows.slice(0, lim).forEach((r) => box.appendChild(r));
  if (rows.length > lim) {
    const rest = rows.length - lim;
    box.appendChild(btn('more', 'показать ещё ' + rest + ' ' + plural(rest, 'строку', 'строки', 'строк'), () => { host._limit = 0; paintDiff(host); }));
  }
  if (d.truncated) box.appendChild(el('div', 'gap', 'дифф обрезан: файл слишком большой, целиком — в панели «Изменения»'));
  host.replaceChildren(box);
}
function repaintDiffs() {
  $('panel').classList.toggle('wide', S.tab === 'view' || (S.tab === 'changes' && S.split));
  document.querySelectorAll('.diff-host').forEach(paintDiff);
  $('diff-mode').textContent = S.split ? 'в один столбец' : 'рядом';
}

// ---------- лента ----------
function add(node) {
  feed.appendChild(node);
  $('empty').hidden = true;
  scrollEnd();
  return node;
}
function scrollEnd(force) {
  if (S.replay && !force) return;
  if (S.stick || force) scroller.scrollTop = scroller.scrollHeight;
}
// Лента держится у конца, пока человек сам не прокрутил вверх. Рост содержимого прилипание не снимает:
// событие прокрутки приходит с опозданием, и к этому моменту снизу уже мог появиться новый блок.
let lastTop = 0;
scroller.addEventListener('scroll', () => {
  const top = scroller.scrollTop;
  if (scroller.scrollHeight - top - scroller.clientHeight < 90) S.stick = true;
  else if (top < lastTop - 2) S.stick = false;
  lastTop = top;
  $('to-bottom').hidden = S.stick;
});
$('to-bottom').addEventListener('click', () => { S.stick = true; scrollEnd(true); $('to-bottom').hidden = true; });

function closeText() {
  const t = S.text;
  if (!t) return;
  S.text = null;
  if (t.raf) cancelAnimationFrame(t.raf);
  if (!t.buf.trim()) { t.el.remove(); return; }
  t.md.replaceChildren(markdown(t.buf));
  t.el.classList.remove('live');
}
function closeThink() {
  const t = S.think;
  if (!t) return;
  S.think = null;
  t.el.classList.remove('live');
  const sec = t.started ? (performance.now() - t.started) / 1000 : 0;
  t.label.textContent = sec >= 1 ? 'Размышлял ' + fmtMs(sec * 1000) : 'Размышления';
  if (!t.body.textContent.trim()) t.el.remove();
}
function closeSegments() { closeThink(); closeText(); }

function onTextDelta(text) {
  closeThink();
  if (!S.text) {
    const box = el('div', 'text live'), md = el('div', 'md');
    box.appendChild(md);
    add(box);
    S.text = { el: box, md, buf: '', raf: 0 };
  }
  const t = S.text;
  t.buf += text;
  if (S.replay || t.raf) return;
  t.raf = requestAnimationFrame(() => {
    t.raf = 0;
    t.md.replaceChildren(markdown(t.buf));
    scrollEnd();
  });
}
function onThinkingDelta(text) {
  closeText();
  if (!S.think) {
    const box = el('div', 'think' + (S.showThinking ? ' open' : '') + (S.replay ? '' : ' live'));
    const head = btn('think-head', null, () => box.classList.toggle('open'));
    head.appendChild(ic('chev'));
    const label = el('span', null, S.replay ? 'Размышления' : 'Размышляет');
    head.appendChild(label);
    const body = el('div', 'think-body');
    box.appendChild(head);
    box.appendChild(body);
    add(box);
    S.think = { el: box, label, body, started: S.replay ? 0 : performance.now() };
  }
  S.think.body.appendChild(document.createTextNode(text));
  if (S.think.el.classList.contains('open')) { S.think.body.scrollTop = S.think.body.scrollHeight; scrollEnd(); }
}

function toolsBox() {
  const last = feed.lastElementChild;
  if (last && last.classList.contains('tools')) return last;
  return add(el('div', 'tools'));
}
function onToolStart(ev) {
  closeSegments();
  const box = toolsBox();
  const t = el('div', 'tool run');
  const row = btn('tool-row', null, () => { if (t._has) t.classList.toggle('open'); });
  row.appendChild(el('span', 'dot'));
  row.appendChild(el('span', 'tool-name', ev.tool));
  row.appendChild(el('span', 'tool-subj', clean(ev.subject).split('\n')[0]));
  const sum = el('span', 'tool-sum', '');
  row.appendChild(sum);
  const chev = ic('chev', 'chev');
  chev.hidden = true;
  row.appendChild(chev);
  const body = el('div', 'tool-body');
  t.appendChild(row);
  t.appendChild(body);
  box.appendChild(t);
  S.tools.set(ev.id, { el: t, sum, body, chev, row, tool: ev.tool, subject: ev.subject });
  if (ev.tool === 'task') {
    const log = el('div', 'sub-log');
    t.appendChild(log);
    S.agents.set(ev.id, { id: ev.id, name: clean(ev.subject) || 'субагент', kind: (ev.args && ev.args.kind) === 'verify' ? 'проверка' : 'поиск',
      state: 'run', calls: 0, last: '', log });
    renderTasksSoon();
  }
  scrollEnd();
}

// Работа субагента: счётчик вызовов и последние действия под строкой task и на вкладке «Задачи».
function onAgent(ev) {
  let a = S.agents.get(ev.agent);
  if (!a) {
    a = { id: ev.agent, name: ev.agent.startsWith('verifier') ? 'Независимая проверка результата' : 'субагент', kind: 'проверка', state: 'run', calls: 0, last: '', log: null };
    S.agents.set(ev.agent, a);
  }
  if (ev.kind === 'tool_start') {
    a.calls += 1;
    a.last = ev.tool + '  ' + clean(ev.subject || '').split('\n')[0];
    if (a.log) {
      a.log.appendChild(el('div', null, a.last));
      while (a.log.childNodes.length > 4) a.log.removeChild(a.log.firstChild);
    }
  } else if (ev.kind === 'tool_end') {
    if (ev.is_error && a.log && a.log.lastChild) a.log.lastChild.classList.add('bad');
  } else if (ev.kind === 'end') {
    a.state = ev.reason === 'done' ? 'done' : 'err';
    if (ev.reason !== 'done') a.last = 'остановлен: ' + ev.reason;
  } else if (ev.kind === 'error') {
    a.state = 'err';
    a.last = clean(ev.text);
  }
  renderTasksSoon();
  scrollEnd();
}
function onToolEnd(ev) {
  const t = S.tools.get(ev.id);
  if (!t) return;
  t.el.classList.remove('run');
  if (ev.is_error) t.el.classList.add('err');
  const content = clean(ev.content);
  let sum = ev.summary || '';
  if (!sum && content) {
    const n = content.split('\n').length;
    sum = n + ' ' + plural(n, 'строка', 'строки', 'строк');
  }
  if (ev.ms != null) sum += (sum ? ' · ' : '') + fmtMs(ev.ms);
  t.sum.textContent = sum;
  t.body.replaceChildren();
  let open = false;
  if (ev.diff) {
    t.body.appendChild(diffView(ev.diff, 60, false));
    open = true;
  } else if (content.trim()) {
    t.body.appendChild(el('pre', 'out', content));
    if (ev.content_cut) t.body.appendChild(el('div', 'out-note', 'показано начало вывода: модель получила его целиком'));
    open = ev.is_error || (t.tool === 'run_command' && content.split('\n').length <= 14);
  }
  const a = S.agents.get(ev.id);
  if (a) {
    a.state = ev.is_error ? 'err' : 'done';
    if (a.log) a.log.remove();
    renderTasksSoon();
  }
  // Правка файла, который можно показать: кнопка открывает его рядом с лентой.
  const shown = ev.diff && !ev.is_error && !ev.diff.deleted && previewable(ev.diff.path);
  if (shown && !t.open) {
    const path = ev.diff.path;
    t.open = el('span', 'tool-open', 'открыть');
    t.open.setAttribute('role', 'button');
    t.open.addEventListener('click', (e) => { e.stopPropagation(); openView(path); });
    t.row.insertBefore(t.open, t.chev);
  }
  if (ev.diff && !S.replay) viewChanged(ev.diff.path);
  t.el._has = t.body.childNodes.length > 0;
  t.chev.hidden = !t.el._has;
  if (open && !(S.replay && !ev.diff && !ev.is_error)) t.el.classList.add('open');
  scrollEnd();
}

const PERM_Q = { edit: 'Разрешить правку?', exec: 'Разрешить команду?', read: 'Разрешить чтение?' };
function onPermission(ev) {
  closeSegments();
  const card = el('div', 'perm');
  const head = el('div', 'perm-head');
  head.appendChild(el('span', 'perm-q', PERM_Q[ev.kind] || 'Разрешить?'));
  head.appendChild(el('span', 'tool-name', ev.tool));
  if (ev.kind !== 'exec') head.appendChild(el('span', 'perm-subj', clean(ev.subject)));
  if (ev.diff) {
    if (ev.diff.created) head.appendChild(el('span', 'tag', 'новый файл'));
    head.appendChild(el('span', 'grow'));
    head.appendChild(el('span', 'plus mono', '+' + ev.diff.added));
    head.appendChild(el('span', 'minus mono', '−' + ev.diff.removed));
  }
  card.appendChild(head);
  if (ev.reason) card.appendChild(el('div', 'out-note err', 'Необратимо: ' + clean(ev.reason) + '. Вопрос задаётся в любом режиме.'));
  if (ev.kind === 'exec') card.appendChild(el('pre', 'perm-cmd', clean(ev.subject)));
  if (ev.diff) card.appendChild(diffView(ev.diff, 200, false));
  const acts = el('div', 'perm-actions');
  const why = el('input', 'perm-why');
  why.type = 'text';
  why.placeholder = 'при отказе: что сказать агенту';
  const answer = (a) => api('/api/permission', { id: ev.id, answer: a, feedback: why.value });
  const key = (k) => el('kbd', null, k);
  const yes = btn('btn primary', 'Разрешить ', () => answer('yes'));
  yes.appendChild(key('1'));
  const always = btn('btn', 'Всегда ', () => answer('always'));
  always.title = ev.always_label ? 'Больше не спрашивать: ' + ev.always_label : '';
  always.appendChild(key('2'));
  const no = btn('btn', 'Нет ', () => answer('no'));
  no.appendChild(key('3'));
  why.addEventListener('keydown', (e) => {
    if (e.key === 'Enter') { e.preventDefault(); answer('no'); }
    e.stopPropagation();
  });
  acts.appendChild(yes);
  if (ev.always_label) acts.appendChild(always);
  acts.appendChild(no);
  acts.appendChild(why);
  card.appendChild(acts);
  if (ev.always_label) card.appendChild(el('div', 'out-note', '«Всегда» разрешит без вопроса: ' + ev.always_label));
  add(card);
  S.perm = { id: ev.id, el: card, answer, ev };
}
function onPermissionDone(ev) {
  const p = S.perm;
  if (!p || p.id !== ev.id) return;
  S.perm = null;
  const ok = ev.answer !== 'no';
  const line = el('div', 'perm-done ' + (ok ? 'yes' : 'no'));
  line.appendChild(ic(ok ? 'check' : 'x'));
  const what = p.ev.tool + '  ' + clean(p.ev.subject).split('\n')[0];
  let text = ev.answer === 'always' ? 'разрешено всегда: ' + (p.ev.always_label || what) : ok ? 'разрешено: ' + what : 'отклонено: ' + what;
  if (!ok && ev.feedback) text += ' — «' + ev.feedback + '»';
  line.appendChild(el('span', null, text));
  p.el.replaceWith(line);
}

const END_NOTE = { cancelled: 'прервано', max_steps: 'достигнут предел шагов', denied: 'вызов отклонён', error: 'ход оборвался ошибкой' };
function onTurnEnd(ev) {
  closeSegments();
  for (const t of S.tools.values()) if (t.el.classList.contains('run')) { t.el.classList.remove('run'); t.el.classList.add('wait'); }
  S.tools.clear();
  S.phase = '';
  if (ev.reason === 'history') return;
  const f = el('div', 'foot');
  const part = (text, cls) => { if (f.childNodes.length) f.appendChild(el('span', null, '·')); f.appendChild(el('span', cls, text)); };
  if (END_NOTE[ev.reason]) part(END_NOTE[ev.reason], 'warn');
  if (ev.steps) part(ev.steps + ' ' + plural(ev.steps, 'шаг', 'шага', 'шагов'));
  if (ev.ms != null) part(fmtMs(ev.ms));
  if (ev.prompt_tokens || ev.completion_tokens) {
    part('↑' + fmtCount(ev.prompt_tokens) + ' ↓' + fmtCount(ev.completion_tokens) + ' ток');
    if (ev.cached_tokens > 0 && ev.prompt_tokens > 0) part('кэш ' + Math.floor(ev.cached_tokens * 100 / ev.prompt_tokens) + '%');
    if (ev.tok_s) part(Math.round(ev.tok_s) + ' ток/с');
  }
  add(f);
}

function note(text, err) {
  closeSegments();
  add(el('div', 'note' + (err ? ' err' : ''), text));
}

function resetFeed() {
  feed.replaceChildren();
  S.text = null;
  S.think = null;
  S.perm = null;
  S.tools.clear();
  S.firstUser = '';
  S.phase = '';
  S.agents.clear();
  S.gate = [];
  S.replay = true;
  $('app').classList.add('replay');
}

function onEvent(ev) {
  switch (ev.type) {
    case 'reset': resetFeed(); break;
    case 'ready':
      S.replay = false;
      $('app').classList.remove('replay');
      if (S.text) { S.text.md.replaceChildren(markdown(S.text.buf)); }
      if (S.think) S.think.el.classList.add('live');
      $('empty').hidden = feed.childNodes.length > 0;
      S.stick = true;
      scrollEnd(true);
      renderMeta();
      break;
    case 'meta': S.meta = ev; if (ev.busy && ev.turn_ms != null) S.turnStart = performance.now() - ev.turn_ms; renderMeta(); break;
    case 'user':
      closeSegments();
      if (!S.firstUser) S.firstUser = ev.text;
      add(el('div', 'user', ev.text));
      if (!S.replay) { S.stick = true; scrollEnd(true); }
      break;
    case 'turn_start':
      S.turnStart = performance.now(); S.step = 0; S.phase = 'ждёт модель';
      S.agents.clear(); S.gate = []; renderTasksSoon();   // вкладка «Задачи» показывает текущий ход
      break;
    case 'step_start': S.step = ev.step; S.phase = 'ждёт модель'; break;
    case 'thinking_delta': S.phase = 'размышляет'; onThinkingDelta(ev.text); break;
    case 'text_delta': S.phase = 'пишет ответ'; onTextDelta(ev.text); break;
    case 'tool_pending': S.phase = ev.tool ? 'готовит вызов ' + ev.tool : 'готовит вызов инструмента'; break;
    case 'assistant_done': closeSegments(); break;
    case 'tool_start': S.phase = 'выполняет ' + ev.tool; onToolStart(ev); break;
    case 'tool_end': S.phase = 'ждёт модель'; onToolEnd(ev); break;
    case 'permission': S.phase = 'ждёт вашего решения'; onPermission(ev); break;
    case 'permission_done': onPermissionDone(ev); break;
    case 'notice':
      if (ev.text.startsWith('приёмка')) { S.gate.push(ev.text); renderTasksSoon(); }
      note(ev.text);
      break;
    case 'agent': onAgent(ev); break;
    case 'error': note(ev.text, true); break;
    case 'summary': closeSegments(); add(el('div', 'summary', ev.text)); break;
    case 'turn_end': onTurnEnd(ev); break;
    default: break;
  }
  if (!S.replay) renderStatus();
}

// ---------- шапка, список сессий, нижняя строка ----------
const MODES = [
  ['ask', 'спрашивать перед правками и командами'],
  ['auto-edit', 'правки без вопроса, команды — с вопросом'],
  ['plan', 'только чтение: агент изучает и предлагает план'],
  ['yolo', 'ничего не спрашивать'],
];
const MONTHS = ['января', 'февраля', 'марта', 'апреля', 'мая', 'июня', 'июля', 'августа', 'сентября', 'октября', 'ноября', 'декабря'];
function sessionDay(id) {
  const m = /^(\d{4})(\d\d)(\d\d)-(\d\d)(\d\d)/.exec(id);
  if (!m) return { day: '', time: '' };
  const d = new Date(+m[1], +m[2] - 1, +m[3]), now = new Date();
  const today = new Date(now.getFullYear(), now.getMonth(), now.getDate());
  const diff = Math.round((today - d) / 86400000);
  const day = diff === 0 ? 'Сегодня' : diff === 1 ? 'Вчера' : (+m[3]) + ' ' + MONTHS[+m[2] - 1] + (d.getFullYear() !== now.getFullYear() ? ' ' + m[1] : '');
  return { day, time: m[4] + ':' + m[5] };
}
function renderMeta() {
  const m = S.meta;
  if (!m.model) return;
  const segs = (m.root || '').split(/[\\/]/).filter(Boolean);
  $('project').textContent = segs.length > 2 ? '…/' + segs.slice(-2).join('/') : (m.root || '');
  $('project').title = m.root || '';
  $('project').title = m.root || '';
  $('version').textContent = m.version || '';
  const list = $('sessions');
  list.replaceChildren();
  const sessions = m.sessions || [];
  let current = sessions.find((s) => s.current);
  if (!current) {
    const b = el('button', 'session current', S.firstUser || 'Новая сессия');
    b.type = 'button';
    list.appendChild(b);
  }
  let lastDay = null;
  for (const s of sessions) {
    const when = sessionDay(s.id);
    if (when.day !== lastDay) { list.appendChild(el('div', 'day', when.day)); lastDay = when.day; }
    const b = btn('session' + (s.current ? ' current' : ''), null, () => { if (!s.current) api('/api/resume', { id: s.id }).then(closeSide); });
    b.appendChild(el('span', 'when', when.time));
    b.appendChild(document.createTextNode(s.title || 'без названия'));
    b.title = s.title || '';
    list.appendChild(b);
  }
  const title = (current && current.title) || S.firstUser || 'Новая сессия';
  $('title').textContent = title.split('\n')[0];
  $('subtitle').textContent = m.project || '';
  document.title = (m.project ? m.project + ' — ' : '') + 'promecode';

  const mode = $('mode');
  mode.dataset.mode = m.mode;
  mode.replaceChildren(el('span', 'sw'), document.createTextNode(m.mode));
  $('model').textContent = m.model;
  $('model').title = m.model;
  const win = m.context_window || 0, used = m.ctx_tokens || 0;
  const pct = win > 0 ? Math.min(100, used * 100 / win) : 0;
  $('ctx-fill').style.height = pct + '%';
  $('ctx-text').textContent = used === 0 ? 'контекст' : pct < 1 ? 'контекст <1%' : 'контекст ' + Math.round(pct) + '%';

  const ch = m.changes || [];
  $('changes-count').hidden = ch.length === 0;
  $('changes-count').textContent = String(ch.length);
  $('undo').hidden = !m.can_undo || m.busy;
  $('empty-sub').textContent = m.model + ' · режим ' + m.mode + (m.instructions ? ' · правила из ' + m.instructions : '');

  const send = $('send');
  send.classList.toggle('stop', !!m.busy && !input.value.trim());
  send.replaceChildren(ic(m.busy && !input.value.trim() ? 'stop' : 'up'));
  send.setAttribute('aria-label', m.busy && !input.value.trim() ? 'Прервать' : 'Отправить');

  const q = $('queue');
  q.replaceChildren();
  (m.queue || []).forEach((text, i) => {
    const item = el('div', 'q-item');
    item.appendChild(el('em', null, 'в очереди'));
    item.appendChild(el('span', null, text));
    const rm = btn('icon-btn', null, () => api('/api/queue/remove', { index: i }));
    rm.setAttribute('aria-label', 'Убрать из очереди');
    rm.appendChild(ic('x'));
    item.appendChild(rm);
    q.appendChild(item);
  });
  q.hidden = !(m.queue || []).length;
  renderStatus();
  const plan = m.plan || [];
  const done = plan.filter((p) => p.status === 'completed').length;
  $('tasks-btn').hidden = !plan.length && !S.agents.size && !S.gate.length;
  $('tasks-count').hidden = !plan.length;
  $('tasks-count').textContent = done + '/' + plan.length;
  if (!$('panel').hidden) renderTab();
}
function renderStatus() {
  const m = S.meta, st = $('status');
  if (!m.busy) { st.hidden = true; return; }
  st.hidden = false;
  let text;
  if (m.busy_what === 'compact') text = 'сжимает историю';
  else if (m.busy_what !== 'turn') text = 'выполняет команду';
  else {
    text = (S.step ? 'шаг ' + S.step + ' · ' : '') + (S.phase || 'работает');
    if (S.turnStart) text += ' · ' + fmtMs(performance.now() - S.turnStart);
    text += m.permission ? '' : ' · Esc — прервать';
  }
  $('status-text').textContent = text;
}
setInterval(() => {
  if (S.meta.busy) renderStatus();
  if (S.think && S.think.started) S.think.label.textContent = 'Размышляет ' + fmtMs(performance.now() - S.think.started);
}, 500);

// ---------- запросы к программе ----------
let toastTimer = 0;
function toast(text, err) {
  const t = $('toast');
  t.textContent = text;
  t.className = 'toast' + (err ? ' err' : '');
  t.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => { t.hidden = true; }, err ? 4200 : 2400);
}
async function api(path, body) {
  try {
    const r = await fetch(path, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body || {}) });
    const j = await r.json().catch(() => ({}));
    if (!r.ok || j.ok === false) { toast(j.error || 'ошибка ' + r.status, true); return null; }
    return j;
  } catch (e) {
    toast('нет связи с программой', true);
    return null;
  }
}
async function apiGet(path) {
  try {
    const r = await fetch(path);
    const j = await r.json().catch(() => ({}));
    if (!r.ok || j.ok === false) return { error: j.error || 'ошибка ' + r.status };
    return j;
  } catch (e) {
    return { error: 'нет связи с программой' };
  }
}

// ---------- всплывающие меню ----------
let popClose = null;
function closePop() {
  $('pop').hidden = true;
  $('pop').replaceChildren();
  if (popClose) { popClose(); popClose = null; }
}
function openPop(anchor, build, above) {
  const was = popClose && $('pop')._anchor === anchor;
  closePop();
  if (was) return null;
  const pop = $('pop');
  pop._anchor = anchor;
  build(pop);
  pop.hidden = false;
  const r = anchor.getBoundingClientRect(), w = pop.offsetWidth, hgt = pop.offsetHeight;
  let left = Math.max(8, Math.min(r.left, window.innerWidth - w - 8));
  let top = above ? r.top - hgt - 6 : r.bottom + 6;
  if (top < 8) top = Math.min(r.bottom + 6, window.innerHeight - hgt - 8);
  pop.style.left = left + 'px';
  pop.style.top = Math.max(8, top) + 'px';
  anchor.setAttribute('aria-expanded', 'true');
  popClose = () => anchor.setAttribute('aria-expanded', 'false');
  return pop;
}
document.addEventListener('mousedown', (e) => {
  if (!$('pop').hidden && !$('pop').contains(e.target) && !($('pop')._anchor && $('pop')._anchor.contains(e.target))) closePop();
});
function option(title, desc, on, fn) {
  const o = btn('opt' + (on ? ' on' : ''), null, () => { closePop(); fn(); });
  o.appendChild(el('b', null, title));
  if (desc) o.appendChild(el('span', null, desc));
  return o;
}

$('mode').addEventListener('click', () => openPop($('mode'), (pop) => {
  pop.appendChild(el('div', 'pop-title', 'Режим'));
  for (const [name, desc] of MODES) pop.appendChild(option(name, desc, S.meta.mode === name, () => api('/api/mode', { mode: name })));
}, true));
function cycleMode() {
  const names = MODES.map((x) => x[0]);
  api('/api/mode', { mode: names[(names.indexOf(S.meta.mode) + 1) % names.length] });
}
$('model').addEventListener('click', () => {
  const pop = openPop($('model'), (p) => {
    p.appendChild(el('div', 'pop-title', 'Модель'));
    p.appendChild(el('div', 'pop-note', 'загружаю список…'));
  }, true);
  if (!pop) return;
  apiGet('/api/models').then((res) => {
    if ($('pop').hidden || $('pop')._anchor !== $('model')) return;
    pop.replaceChildren(el('div', 'pop-title', 'Модель'));
    const prov = (S.meta.model || '').split('/')[0];
    if (res.error) pop.appendChild(el('div', 'pop-note', res.error));
    for (const name of res.models || []) {
      const spec = prov + '/' + name;
      pop.appendChild(option(spec, '', spec === S.meta.model, () => api('/api/model', { model: spec })));
    }
    if (!res.error && !(res.models || []).length) pop.appendChild(el('div', 'pop-note', 'сервер не вернул список моделей'));
    const inp = el('input', 'perm-why');
    inp.type = 'text';
    inp.placeholder = 'провайдер/модель и Enter';
    inp.addEventListener('keydown', (e) => {
      if (e.key === 'Enter' && inp.value.trim()) { closePop(); api('/api/model', { model: inp.value.trim() }); }
      e.stopPropagation();
    });
    const wrap = el('div', 'pop-note');
    wrap.appendChild(inp);
    pop.appendChild(wrap);
    pop.appendChild(el('div', 'pop-note', 'провайдеры: ' + (S.meta.providers || []).join(', ')));
  });
});
$('ctx').addEventListener('click', () => openPop($('ctx'), (pop) => {
  const m = S.meta, s = m.stats || {};
  const row = (k, v) => { const r = el('div', 'pop-row'); r.appendChild(el('span', null, k)); r.appendChild(el('span', null, v)); pop.appendChild(r); };
  pop.appendChild(el('div', 'pop-title', 'Сессия'));
  row('контекст', fmtCount(m.ctx_tokens || 0) + ' из ' + fmtCount(m.context_window || 0));
  row('ходов / запросов', (s.turns || 0) + ' / ' + (s.requests || 0));
  row('токенов на вход', fmtCount(s.prompt_tokens || 0) + (s.prompt_tokens > 0 ? ' · из кэша ' + Math.floor((s.cached_tokens || 0) * 100 / s.prompt_tokens) + '%' : ''));
  row('токенов на выход', fmtCount(s.completion_tokens || 0));
  row('время модели', fmtMs(s.model_ms || 0));
  row('инструменты', (s.tool_calls || 0) + ' · ' + fmtMs(s.tool_ms || 0));
  row('сессия', m.session || '');
}, true));
$('undo').addEventListener('click', () => openPop($('undo'), (pop) => {
  pop.appendChild(el('div', 'pop-note', 'Вернуть файлы к началу последнего хода с правками? Ход уйдёт и из истории.'));
  pop.appendChild(option('Откатить', '', true, () => api('/api/undo')));
  pop.appendChild(option('Отмена', '', false, () => {}));
}));

// ---------- панель изменений ----------
function renderPanel() {
  const ch = S.meta.changes || [];
  const files = $('panel-files'), body = $('panel-body');
  files.replaceChildren();
  let add_ = 0, rem = 0;
  for (const f of ch) { add_ += f.added; rem += f.removed; }
  $('panel-sum').textContent = ch.length ? ch.length + ' ' + plural(ch.length, 'файл', 'файла', 'файлов') + ' · +' + add_ + ' −' + rem : '';
  if (!ch.length) {
    files.hidden = true;
    body.replaceChildren(el('div', 'panel-empty', 'В этой сессии файлы ещё не менялись. Здесь появится всё, что агент изменит инструментами правки; изменения от команд оболочки сюда не попадают.'));
    S.panelFile = null;
    return;
  }
  files.hidden = false;
  if (!ch.some((f) => f.path === S.panelFile)) S.panelFile = ch[0].path;
  for (const f of ch) {
    const b = btn('file' + (f.path === S.panelFile ? ' sel' : ''), null, () => { S.panelFile = f.path; S.panelKey = ''; renderPanel(); });
    b.appendChild(el('span', null, f.path));
    b.title = f.path;
    if (f.created) b.appendChild(el('span', 'tag', 'новый'));
    if (f.deleted) b.appendChild(el('span', 'tag', 'удалён'));
    b.appendChild(el('span', 'plus', '+' + f.added));
    b.appendChild(el('span', 'minus', '−' + f.removed));
    files.appendChild(b);
  }
  const cur = ch.find((f) => f.path === S.panelFile);
  const key = cur.path + ':' + cur.added + ':' + cur.removed + ':' + ch.length;
  if (S.panelKey === key) return;
  S.panelKey = key;
  apiGet('/api/changes?path=' + encodeURIComponent(cur.path)).then((res) => {
    if (S.panelFile !== cur.path) return;
    if (res.error || !res.files || !res.files.length) { body.replaceChildren(el('div', 'panel-empty', res.error || 'изменений нет')); return; }
    body.replaceChildren(diffView(res.files[0], 600, false, true));
  });
}
// ---------- панель: вкладки ----------
const TAB_BTN = { changes: 'changes-btn', tasks: 'tasks-btn', files: 'files-btn' };
function renderTab() {
  for (const b of $('tabs').children) b.setAttribute('aria-selected', String(b.dataset.tab === S.tab));
  for (const name of ['changes', 'tasks', 'files', 'view']) $('tab-' + name).hidden = name !== S.tab;
  $('diff-mode').hidden = S.tab !== 'changes';
  const open = !$('panel').hidden;
  for (const name in TAB_BTN) $(TAB_BTN[name]).setAttribute('aria-expanded', String(open && S.tab === name));
  $('panel').classList.toggle('wide', S.tab === 'view' || (S.tab === 'changes' && S.split));
  if (!open) return;
  if (S.tab === 'changes') renderPanel();
  else if (S.tab === 'tasks') renderTasks();
  else if (S.tab === 'files') renderFiles();
  else renderView();
}
// show: true — открыть, false — закрыть, undefined — переключить (повторный клик по своей кнопке закрывает).
function togglePanel(show, tab) {
  const p = $('panel');
  const same = !tab || tab === S.tab;
  if (tab) S.tab = tab;
  p.hidden = show === undefined ? (same ? !p.hidden : false) : !show;
  S.panelKey = '';
  renderTab();
}
$('changes-btn').addEventListener('click', () => togglePanel(undefined, 'changes'));
$('tasks-btn').addEventListener('click', () => togglePanel(undefined, 'tasks'));
$('files-btn').addEventListener('click', () => togglePanel(undefined, 'files'));
$('panel-close').addEventListener('click', () => togglePanel(false));
for (const b of $('tabs').children) b.addEventListener('click', () => togglePanel(true, b.dataset.tab));

// ---------- вкладка «Задачи»: список задач, субагенты, внутренняя приёмка ----------
let tasksTimer = 0;
function renderTasksSoon() {
  if (tasksTimer) return;
  tasksTimer = setTimeout(() => {
    tasksTimer = 0;
    $('tasks-btn').hidden = !(S.meta.plan || []).length && !S.agents.size && !S.gate.length;
    if (!$('panel').hidden && S.tab === 'tasks') renderTasks();
  }, 60);
}
function section(title, noteText) {
  const s = el('div', 'sect');
  const h = el('div', 'sect-head');
  h.appendChild(el('span', 'sect-title', title));
  if (noteText) h.appendChild(el('span', 'sect-note', noteText));
  s.appendChild(h);
  return s;
}
function renderTasks() {
  const box = $('tab-tasks');
  const plan = S.meta.plan || [];
  box.replaceChildren();
  if (!plan.length && !S.agents.size && !S.gate.length) {
    box.appendChild(el('div', 'panel-empty', 'Здесь виден ход работы: список задач, который ведёт агент, его субагенты и внутренняя приёмка — проверки, без которых ответ «готово» не принимается.'));
    return;
  }
  if (plan.length) {
    const done = plan.filter((p) => p.status === 'completed').length;
    const s = section('Список задач', done + ' из ' + plan.length);
    const bar = el('div', 'bar');
    const fill = el('span');
    fill.style.width = Math.round(100 * done / plan.length) + '%';
    bar.appendChild(fill);
    s.appendChild(bar);
    for (const p of plan) {
      const row = el('div', 'task ' + p.status);
      const mark = el('span', 'tmark');
      mark.appendChild(icon('check'));
      row.appendChild(mark);
      row.appendChild(el('span', null, p.text));
      s.appendChild(row);
    }
    box.appendChild(s);
  }
  if (S.agents.size) {
    const running = [...S.agents.values()].filter((a) => a.state === 'run').length;
    const s = section('Субагенты', running ? 'работают: ' + running : 'все закончили');
    for (const a of S.agents.values()) {
      const card = el('div', 'agent ' + (a.state === 'run' ? 'run' : a.state === 'err' ? 'err' : ''));
      const top = el('div', 'agent-top');
      top.appendChild(el('span', 'dot'));
      top.appendChild(el('span', 'agent-name', a.name));
      top.appendChild(el('span', 'agent-kind', a.kind));
      top.appendChild(el('span', 'sect-note', a.calls + ' ' + plural(a.calls, 'вызов', 'вызова', 'вызовов')));
      card.appendChild(top);
      if (a.last) card.appendChild(el('div', 'agent-last', a.last));
      s.appendChild(card);
    }
    box.appendChild(s);
  }
  if (S.gate.length) {
    const back = S.gate.filter((g) => g.includes('вернула работу')).length;
    const s = section('Внутренняя приёмка', back ? 'возвратов: ' + back : 'замечаний нет');
    for (const g of S.gate) {
      const text = g.replace(/^приёмка:?\s*/, '');
      s.appendChild(el('div', 'gate-row' + (g.includes('вернула работу') ? ' back' : ''), text.charAt(0).toUpperCase() + text.slice(1)));
    }
    box.appendChild(s);
  }
}

// ---------- вкладка «Файлы» ----------
const EXT_LANG = { py: 'python', js: 'js', mjs: 'js', ts: 'ts', tsx: 'ts', jsx: 'js', json: 'json', html: 'html', htm: 'html', css: 'css',
  c: 'c', h: 'c', cpp: 'cpp', cc: 'cpp', hpp: 'cpp', rs: 'rust', go: 'go', java: 'java', sh: 'sh', bash: 'sh', ps1: 'sh', yml: 'yaml',
  yaml: 'yaml', toml: 'toml', md: 'md', sql: 'sql', xml: 'html', svg: 'html', cmake: 'sh', txt: '' };
const extOf = (p) => (/\.([^./\\]+)$/.exec(p) || [, ''])[1].toLowerCase();
const previewable = (p) => ['html', 'htm', 'svg', 'png', 'jpg', 'jpeg', 'gif', 'webp', 'md', 'pdf'].includes(extOf(p || ''));
const viewUrl = (p) => '/view/' + (S.meta.view_key || '') + '/' + p.split('/').map(encodeURIComponent).join('/');
function fmtSize(n) {
  if (n < 1024) return n + ' Б';
  if (n < 1024 * 1024) return (n / 1024).toFixed(n < 10240 ? 1 : 0).replace('.', ',') + ' КБ';
  return (n / 1024 / 1024).toFixed(1).replace('.', ',') + ' МБ';
}
function renderCrumbs(path, isFile) {
  const box = $('crumbs');
  box.replaceChildren();
  const parts = path ? path.split('/') : [];
  const root = btn('crumb' + (parts.length ? '' : ' last'), S.meta.project || 'проект', () => { S.fileOpen = null; S.filesDir = ''; renderFiles(); });
  box.appendChild(root);
  parts.forEach((name, i) => {
    box.appendChild(el('span', 'sep', '/'));
    const last = i === parts.length - 1;
    const to = parts.slice(0, i + 1).join('/');
    box.appendChild(btn('crumb' + (last ? ' last' : ''), name, () => {
      if (last && isFile) return;
      S.fileOpen = null; S.filesDir = to; renderFiles();
    }));
  });
}
async function renderFiles() {
  if (S.fileOpen) return renderFile();
  const dir = S.filesDir;
  renderCrumbs(dir, false);
  const body = $('files-body');
  const res = await apiGet('/api/files?dir=' + encodeURIComponent(dir));
  if (S.filesDir !== dir || S.fileOpen || S.tab !== 'files') return;
  if (res.error) {
    body.replaceChildren(el('div', 'panel-empty', res.error));
    if (dir) { S.filesDir = ''; }
    return;
  }
  const list = document.createDocumentFragment();
  for (const e of res.entries) {
    const path = (dir ? dir + '/' : '') + e.name;
    const b = btn('entry' + (e.dir ? ' dir' : ''), null, () => {
      if (e.dir) S.filesDir = path; else S.fileOpen = path;
      renderFiles();
    });
    b.appendChild(ic(e.dir ? 'folder' : 'doc'));
    b.appendChild(el('span', 'name', e.name));
    if (!e.dir) b.appendChild(el('span', 'size', fmtSize(e.size)));
    list.appendChild(b);
  }
  if (!res.entries.length) list.appendChild(el('div', 'panel-empty', 'Папка пуста.'));
  if (res.more) list.appendChild(el('div', 'panel-empty', 'Показана первая тысяча записей.'));
  body.replaceChildren(list);
}
async function renderFile() {
  const path = S.fileOpen;
  renderCrumbs(path, true);
  const body = $('files-body');
  const res = await apiGet('/api/file?path=' + encodeURIComponent(path));
  if (S.fileOpen !== path || S.tab !== 'files') return;
  if (res.error) { body.replaceChildren(el('div', 'panel-empty', res.error)); return; }
  const head = el('div', 'file-head');
  const back = btn('icon-btn', null, () => { S.fileOpen = null; renderFiles(); });
  back.setAttribute('aria-label', 'К списку файлов');
  back.appendChild(ic('back'));
  head.appendChild(back);
  head.appendChild(el('span', 'size', fmtSize(res.size) + (res.truncated ? ' · показано начало' : '')));
  head.appendChild(el('span', 'grow'));
  if (previewable(path)) head.appendChild(btn('ghost-btn', 'Просмотр', () => openView(path)));
  const out = document.createDocumentFragment();
  out.appendChild(head);
  if (res.kind === 'image') {
    const wrap = el('div', 'file-image');
    const img = el('img');
    img.alt = path;
    img.src = viewUrl(path);
    wrap.appendChild(img);
    out.appendChild(wrap);
  } else if (res.kind === 'binary') {
    out.appendChild(el('div', 'panel-empty', 'Двоичный файл: показать его текстом нельзя.'));
  } else {
    const pre = el('pre', 'file-text');
    const tmp = el('pre');
    highlight(tmp, res.text, EXT_LANG[extOf(path)] || '');
    // Подсветка даёт один поток узлов; режем его по строкам, чтобы у каждой был номер.
    let line = el('span', 'ln');
    const flush = () => { pre.appendChild(line); line = el('span', 'ln'); };
    for (const node of [...tmp.childNodes]) {
      const parts = node.textContent.split('\n');
      parts.forEach((part, i) => {
        if (i > 0) { line.appendChild(document.createTextNode('\n')); flush(); }
        if (!part) return;
        if (node.nodeType === 3) line.appendChild(document.createTextNode(part));
        else { const c = node.cloneNode(false); c.textContent = part; line.appendChild(c); }
      });
    }
    if (line.childNodes.length) flush();
    out.appendChild(pre);
  }
  body.replaceChildren(out);
  body.scrollTop = 0;
}

// ---------- вкладка «Просмотр»: результат работы рядом с лентой ----------
function openView(path) {
  S.viewPath = path;
  togglePanel(true, 'view');
}
function renderView() {
  const body = $('view-body');
  const path = S.viewPath;
  $('view-bar').hidden = !path;
  if (!path) {
    body.replaceChildren(el('div', 'panel-empty', 'Здесь открывается результат работы — страница, картинка или документ из проекта. Нажмите «открыть» у правки в ленте или «Просмотр» у файла на вкладке «Файлы».'));
    body._path = null;
    return;
  }
  if (body._path === path) return;
  body._path = path;
  $('view-path').textContent = path;
  $('view-open').href = viewUrl(path);
  if (extOf(path) === 'md') {
    apiGet('/api/file?path=' + encodeURIComponent(path)).then((res) => {
      if (S.viewPath !== path) return;
      const box = el('div', 'md');
      if (res.error) box.textContent = res.error; else box.appendChild(markdown(res.text || ''));
      body.replaceChildren(box);
    });
    return;
  }
  const frame = el('iframe');
  frame.setAttribute('sandbox', 'allow-scripts allow-forms allow-modals allow-pointer-lock');
  frame.setAttribute('title', 'Просмотр: ' + path);
  frame.src = viewUrl(path);
  body.replaceChildren(frame);
}
function reloadView() {
  $('view-body')._path = null;
  if (!$('panel').hidden && S.tab === 'view') renderView();
}
// Агент изменил файл: открытый просмотр перечитывается сам (страница может зависеть от любого файла проекта).
function viewChanged() {
  if (!S.viewPath || $('panel').hidden || S.tab !== 'view') return;
  clearTimeout(S.viewTimer);
  S.viewTimer = setTimeout(reloadView, 400);
}
$('view-reload').addEventListener('click', reloadView);
$('diff-mode').addEventListener('click', () => {
  S.split = !S.split;
  localStorage.setItem('pa.split', S.split ? '1' : '0');
  repaintDiffs();
});

// ---------- боковая панель и тема ----------
function closeSide() { $('app').classList.remove('side-open'); $('scrim').hidden = true; }
$('side-open').addEventListener('click', () => {
  if (window.innerWidth <= 820) { $('app').classList.add('side-open'); $('scrim').hidden = false; return; }
  const off = $('app').classList.toggle('no-side');
  localStorage.setItem('pa.side', off ? '0' : '1');
});
$('side-close').addEventListener('click', closeSide);
$('scrim').addEventListener('click', closeSide);
$('new-session').addEventListener('click', () => api('/api/clear').then(() => { closeSide(); input.focus(); }));
function applyTheme(t) {
  document.documentElement.dataset.theme = t;
  $('theme').replaceChildren(ic(t === 'light' ? 'sun' : 'moon'), el('span', null, t === 'light' ? 'Светлая тема' : 'Тёмная тема'));
}
$('theme').addEventListener('click', () => {
  const t = document.documentElement.dataset.theme === 'light' ? 'dark' : 'light';
  localStorage.setItem('pa.theme', t);
  applyTheme(t);
});

// ---------- ввод ----------
const COMMANDS = [
  ['/help', 'команды и клавиши'],
  ['/new', 'начать новую сессию'],
  ['/model', 'сменить модель: /model провайдер/модель'],
  ['/mode', 'сменить режим: ask, auto-edit, plan, yolo'],
  ['/undo', 'откатить последний ход с правками файлов'],
  ['/diff', 'открыть панель изменений'],
  ['/tasks', 'список задач, субагенты и приёмка'],
  ['/files', 'файлы проекта'],
  ['/compact', 'сжать историю в сводку'],
  ['/resume', 'продолжить прошлую сессию этого проекта'],
  ['/stats', 'токены, время и кэш за сессию'],
  ['/thinking', 'показывать размышления модели развёрнутыми'],
];
function showHelp() {
  closeSegments();
  const h = el('div', 'help');
  for (const [c, d] of COMMANDS) { h.appendChild(el('code', null, c)); h.appendChild(el('span', null, d)); }
  h.appendChild(el('div', 'sep'));
  const keys = [['Enter', 'отправить; во время работы — поставить в очередь'], ['Shift+Enter', 'новая строка'], ['Shift+Tab', 'следующий режим'],
    ['Esc', 'прервать ход или отклонить запрос разрешения'], ['1 / 2 / 3', 'ответ на запрос разрешения: да, всегда, нет'], ['↑', 'предыдущий запрос (в пустом поле)']];
  for (const [k, d] of keys) { h.appendChild(el('kbd', null, k)); h.appendChild(el('span', null, d)); }
  add(h);
  S.stick = true;
  scrollEnd(true);
}
function runCommand(line) {
  const sp = line.indexOf(' ');
  const cmd = sp < 0 ? line : line.slice(0, sp), arg = sp < 0 ? '' : line.slice(sp + 1).trim();
  switch (cmd) {
    case '/help': showHelp(); break;
    case '/new': case '/clear': api('/api/clear'); break;
    case '/model': if (arg) api('/api/model', { model: arg }); else $('model').click(); break;
    case '/mode': if (arg) api('/api/mode', { mode: arg }); else cycleMode(); break;
    case '/undo': api('/api/undo'); break;
    case '/diff': togglePanel(true, 'changes'); break;
    case '/tasks': togglePanel(true, 'tasks'); break;
    case '/files': togglePanel(true, 'files'); break;
    case '/compact': api('/api/compact'); break;
    case '/resume': {
      const prev = (S.meta.sessions || []).find((s) => !s.current);
      if (prev) api('/api/resume', { id: prev.id }); else toast('сохранённых сессий этого проекта нет');
      break;
    }
    case '/stats': $('ctx').click(); break;
    case '/thinking':
      S.showThinking = !S.showThinking;
      localStorage.setItem('pa.thinking', S.showThinking ? '1' : '0');
      document.querySelectorAll('.think').forEach((t) => t.classList.toggle('open', S.showThinking));
      toast(S.showThinking ? 'размышления развёрнуты' : 'размышления свёрнуты');
      break;
    default: toast('нет команды ' + cmd + ' — /help покажет список', true);
  }
}
function slashMatches() {
  const v = input.value;
  if (!v.startsWith('/') || /\s/.test(v)) return [];
  return COMMANDS.filter((c) => c[0].startsWith(v));
}
function renderSlash() {
  const box = $('slash'), list = slashMatches();
  box.replaceChildren();
  box.hidden = !list.length;
  if (!list.length) return;
  S.slashSel = Math.min(S.slashSel, list.length - 1);
  list.forEach((c, i) => {
    const o = btn('opt' + (i === S.slashSel ? ' sel' : ''), null, () => { input.value = c[0] + ' '; renderSlash(); input.focus(); });
    o.appendChild(el('b', null, c[0]));
    o.appendChild(el('span', null, c[1]));
    box.appendChild(o);
  });
}
function autosize() {
  input.style.height = 'auto';
  input.style.height = Math.min(input.scrollHeight, window.innerHeight * 0.38) + 'px';
}
function submit() {
  const text = input.value.trim();
  if (!text) { if (S.meta.busy) api('/api/cancel'); return; }
  input.value = '';
  autosize();
  renderSlash();
  S.history.push(text);
  if (S.history.length > 200) S.history.shift();
  S.histPos = -1;
  try { sessionStorage.setItem('pa.history', JSON.stringify(S.history)); } catch (e) { /* хранилище недоступно — история просто не сохранится */ }
  if (text.startsWith('/')) runCommand(text);
  else api('/api/prompt', { text });
  renderMeta();
}
$('composer').addEventListener('submit', (e) => { e.preventDefault(); submit(); });
input.addEventListener('input', () => { autosize(); S.slashSel = 0; renderSlash(); renderMeta(); });
input.addEventListener('keydown', (e) => {
  if (e.isComposing) return;
  const list = slashMatches();
  if (list.length) {
    if (e.key === 'ArrowDown' || e.key === 'ArrowUp') {
      e.preventDefault();
      S.slashSel = (S.slashSel + (e.key === 'ArrowDown' ? 1 : list.length - 1)) % list.length;
      renderSlash();
      return;
    }
    if (e.key === 'Tab' && !e.shiftKey) { e.preventDefault(); input.value = list[S.slashSel][0] + ' '; renderSlash(); return; }
    if (e.key === 'Enter' && !e.shiftKey && input.value !== list[S.slashSel][0]) {
      e.preventDefault();
      input.value = list[S.slashSel][0];
      submit();
      return;
    }
  }
  if (e.key === 'Enter' && !e.shiftKey) {
    if (S.perm && !input.value.trim()) return;  // ответ на запрос разрешения разбирает общий обработчик
    e.preventDefault();
    submit();
  } else if (e.key === 'Tab' && e.shiftKey) {
    e.preventDefault();
    cycleMode();
  } else if (e.key === 'ArrowUp' && !input.value && S.history.length) {
    e.preventDefault();
    S.histPos = S.histPos < 0 ? S.history.length - 1 : Math.max(0, S.histPos - 1);
    input.value = S.history[S.histPos];
    autosize();
  } else if (e.key === 'ArrowDown' && S.histPos >= 0 && input.selectionStart === input.value.length) {
    e.preventDefault();
    S.histPos++;
    input.value = S.histPos >= S.history.length ? '' : S.history[S.histPos];
    if (S.histPos >= S.history.length) S.histPos = -1;
    autosize();
  }
});
document.addEventListener('keydown', (e) => {
  if (e.key === 'Escape') {
    if (!$('pop').hidden) { closePop(); return; }
    if (!$('slash').hidden) { input.value = ''; renderSlash(); return; }
    if (S.perm) { S.perm.answer('no'); return; }
    if (S.meta.busy) { api('/api/cancel'); return; }
    if (!$('panel').hidden) togglePanel(false);
    return;
  }
  if (!S.perm || input.value.trim() || e.ctrlKey || e.metaKey || e.altKey) return;
  if (e.target && e.target.classList && e.target.classList.contains('perm-why')) return;
  const k = e.key.toLowerCase();
  const a = (k === '1' || k === 'y' || k === 'д' || k === 'enter') ? 'yes' : ((k === '2' || k === 'a' || k === 'в') && S.perm.ev.always_label) ? 'always' : (k === '3' || k === 'n' || k === 'н') ? 'no' : '';
  if (!a) return;
  e.preventDefault();
  S.perm.answer(a);
});

// ---------- запуск ----------
document.querySelectorAll('[data-ic]').forEach((s) => s.appendChild(icon(s.dataset.ic)));
$('side-close').appendChild(ic('x'));
applyTheme(localStorage.getItem('pa.theme') || (window.matchMedia('(prefers-color-scheme: light)').matches ? 'light' : 'dark'));
if (localStorage.getItem('pa.side') === '0') $('app').classList.add('no-side');
try { S.history = JSON.parse(sessionStorage.getItem('pa.history') || '[]'); } catch (e) { S.history = []; }
repaintDiffs();
for (const text of ['Разберись в проекте и расскажи, как он устроен', 'Найди падающие тесты и почини причину', 'Покажи, что изменено в рабочей папке, и объясни правки'])
  $('suggest').appendChild(btn(null, text, () => { input.value = text; autosize(); input.focus(); renderMeta(); }));
let resizeTimer = 0;
window.addEventListener('resize', () => {
  autosize();
  clearTimeout(resizeTimer);
  resizeTimer = setTimeout(repaintDiffs, 150);
});

const es = new EventSource('/api/events');
es.onopen = () => { $('conn').hidden = true; };
es.onerror = () => { $('conn').hidden = false; };
es.onmessage = (e) => {
  let ev;
  try { ev = JSON.parse(e.data); } catch (err) { return; }
  onEvent(ev);
};
input.focus();

})();
