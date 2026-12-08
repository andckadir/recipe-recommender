// Live recipe search for streamlit_app.py (an st.components.v2 component, mounted without a shadow root).
// The inline field opens a centred search panel; suggestions come straight from the API (GET /recipes/search)
// while typing, so Streamlit only reruns when a recipe is picked ("pick") or the pick is cleared ("unpick").
// Styles: app/style.css, section "live search".
//
// Motion: the panel is laid out at its centred spot and is moved onto the inline field with a transform, then
// released (transform + width animate back). The list below opens by animating its measured height. Streamlit calls
// the default export again whenever `data` or the theme changes, so one instance per element is kept and updated
// instead of rebuilt, which would cut a running animation short.

const ICON = '<svg viewBox="0 0 20 20" aria-hidden="true"><circle cx="8.5" cy="8.5" r="5.5"/><path d="m13 13 4 4"/></svg>';
const RECENT = "recipe-search-recent";
const EASE = 280;   // ms, matches --ls-move in style.css
const reduced = window.matchMedia("(prefers-reduced-motion: reduce)");

const el = (tag, cls, text) => {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text != null) e.textContent = text;
  return e;
};
const count = n => (n >= 1000 ? `${(n / 1000).toFixed(n >= 10000 ? 0 : 1)}k` : String(n));
const meta = r => [r.minutes ? `${r.minutes} min` : null, r.n_ratings ? `★ ${r.mean_rating}` : "new",
                   r.n_ratings ? `${count(r.n_ratings)} ratings` : null].filter(Boolean).join("  ·  ");

function highlight(name, q) {
  const words = q.toLowerCase().split(/\s+/).filter(w => w.length > 1).map(w => w.replace(/[.*+?^${}()|[\]\\]/g, "\\$&"));
  const frag = document.createDocumentFragment();
  if (!words.length) { frag.append(name); return frag; }
  name.split(new RegExp(`(${words.join("|")})`, "ig")).forEach((part, i) => frag.append(i % 2 ? el("mark", null, part) : part));
  return frag;
}

function loadRecent() {
  try { return JSON.parse(localStorage.getItem(RECENT)) || []; } catch (e) { return []; }
}
function saveRecent(item) {
  const list = [item, ...loadRecent().filter(r => r.recipe_id !== item.recipe_id)].slice(0, 5);
  try { localStorage.setItem(RECENT, JSON.stringify(list)); } catch (e) {}
}

function create(root, data, setTriggerValue) {
  const s = { data, trigger: setTriggerValue, q: "", items: [], active: -1, open: false, picked: data.picked || null,
              loading: false, ctrl: null, timer: 0, slowTimer: 0, hideTimer: 0 };
  const placeholder = () => s.data.placeholder || "Search a recipe by name";

  // inline field
  const wrap = el("div", "ls-wrap");
  const field = el("button", "ls-field");
  field.type = "button";
  field.innerHTML = ICON;
  const text = el("span", "ls-text");
  const kbd = el("kbd", null, "/");
  const clear = el("button", "ls-clear", "✕");
  clear.type = "button";
  clear.title = "Clear";
  field.append(text, kbd);
  wrap.append(field, clear);
  root.append(wrap);

  // overlay panel, attached to <body> so it can sit above Streamlit's layout
  const overlay = el("div", "ls-overlay");
  overlay.hidden = true;
  overlay.innerHTML = `<div class="ls-backdrop"></div>
    <div class="ls-panel" role="dialog" aria-label="Search recipes">
      <div class="ls-bar">${ICON}<input class="ls-input" type="text" autocomplete="off" spellcheck="false"
           role="combobox" aria-expanded="true" aria-autocomplete="list"><kbd>esc</kbd></div>
      <div class="ls-drop"><div class="ls-drop-in">
        <div class="ls-body" role="listbox"></div>
        <div class="ls-foot"><span><kbd>↑</kbd> <kbd>↓</kbd> move</span><span><kbd>↵</kbd> pick</span><span class="ls-count"></span></div>
      </div></div>
    </div>`;
  document.body.append(overlay);
  const panel = overlay.querySelector(".ls-panel");
  const input = overlay.querySelector(".ls-input");
  const drop = overlay.querySelector(".ls-drop");
  const dropIn = overlay.querySelector(".ls-drop-in");
  const body = overlay.querySelector(".ls-body");
  const foot = overlay.querySelector(".ls-count");

  const paintField = () => {
    text.textContent = s.picked || placeholder();
    text.classList.toggle("picked", !!s.picked);
    wrap.classList.toggle("has-pick", !!s.picked);
    input.placeholder = placeholder();
  };

  // ---------------------------------------------------------------- motion
  const target = () => {
    const w = Math.min(680, window.innerWidth - 24);
    return { left: (window.innerWidth - w) / 2, top: window.innerWidth < 640 ? 12 : Math.max(56, window.innerHeight * 0.12), width: w };
  };
  const settle = (t) => Object.assign(panel.style, { left: `${t.left}px`, top: `${t.top}px` });
  // show the panel over rect r while it stays laid out at its settled spot
  const cover = (r) => Object.assign(panel.style, {
    width: `${r.width}px`,
    transform: `translate(${r.left - parseFloat(panel.style.left)}px, ${r.top - parseFloat(panel.style.top)}px)`,
  });
  const release = (t) => Object.assign(panel.style, { width: `${t.width}px`, transform: "none" });
  const fitDrop = () => { drop.style.height = s.open ? `${dropIn.offsetHeight}px` : "0px"; };

  // ---------------------------------------------------------------- rendering
  const setActive = (i) => {
    s.active = i;
    body.querySelectorAll(".ls-row").forEach((row, j) => {
      row.classList.toggle("on", j === i);
      row.setAttribute("aria-selected", j === i);
      if (j === i) row.scrollIntoView({ block: "nearest" });
    });
  };

  const rows = (list, q) => list.forEach((r, i) => {
    const row = el("div", "ls-row");
    row.setAttribute("role", "option");
    const name = el("span", "ls-name");
    name.append(highlight(r.name, q));
    row.append(name, el("span", "ls-meta", meta(r)));
    row.addEventListener("mousedown", e => { e.preventDefault(); pick(r); });
    row.addEventListener("mousemove", () => s.active !== i && setActive(i));
    body.append(row);
  });

  const render = (error) => {
    body.replaceChildren();
    const q = s.q.trim();
    if (error) {
      body.append(el("div", "ls-empty", `Could not reach the API at ${s.data.api}. Is it running?`));
    } else if (!q) {
      s.items = loadRecent();
      if (s.items.length) {
        body.append(el("div", "ls-group", "Recently picked"));
        rows(s.items, "");
      }
      body.append(el("div", "ls-group", "Try"));
      const chips = el("div", "ls-chips");
      (s.data.examples || []).forEach(ex => {
        const c = el("button", "ls-chip", ex);
        c.type = "button";
        c.addEventListener("mousedown", e => { e.preventDefault(); input.value = ex; onInput(); });
        chips.append(c);
      });
      body.append(chips);
    } else if (!s.items.length) {
      body.append(el("div", "ls-empty", s.loading ? "" : `No recipe matches “${q}”. Try fewer words.`));
    } else {
      rows(s.items, q);
    }
    foot.textContent = !q || !s.items.length ? "" :
      s.items.length === 25 ? "Top 25, most rated first" : `${s.items.length} match${s.items.length > 1 ? "es" : ""}, most rated first`;
    setActive(s.items.length ? 0 : -1);
    fitDrop();
  };

  // ---------------------------------------------------------------- search
  // The progress line only shows for a slow request; most answers take ~20 ms and it would just flicker per keystroke.
  const loading = (on) => {
    s.loading = on;
    clearTimeout(s.slowTimer);
    if (on) s.slowTimer = setTimeout(() => overlay.classList.add("ls-loading"), 350);
    else overlay.classList.remove("ls-loading");
  };

  const search = async (q) => {
    s.ctrl?.abort();
    s.ctrl = new AbortController();
    if (!s.loading) loading(true);
    try {
      const res = await fetch(`${s.data.api}/recipes/search?q=${encodeURIComponent(q)}&limit=25`, { signal: s.ctrl.signal });
      if (!res.ok) throw new Error(res.status);
      s.items = await res.json();
      loading(false);
      render();
    } catch (e) {
      if (e.name === "AbortError") return;
      loading(false);
      render(true);
    }
  };

  const onInput = () => {
    s.q = input.value;
    clearTimeout(s.timer);
    if (!s.q.trim()) { s.ctrl?.abort(); loading(false); s.items = []; render(); return; }
    s.timer = setTimeout(() => search(s.q.trim()), 90);
  };

  // ---------------------------------------------------------------- open / close
  const open = (initial) => {
    if (s.open) return;
    s.open = true;
    clearTimeout(s.hideTimer);
    const t = target();
    if (overlay.hidden) {                       // fresh open: start exactly on top of the inline field
      overlay.hidden = false;
      panel.classList.add("ls-still");
      settle(t);
      cover(field.getBoundingClientRect());
      drop.style.height = "0px";
      panel.offsetWidth;                        // commit the start frame before transitions come back
      panel.classList.remove("ls-still");
    }                                           // else: reopened mid-close, carry on from where it is
    wrap.classList.add("ls-away");
    overlay.classList.add("ls-in");
    release(t);
    input.value = initial ?? s.q;
    input.focus({ preventScroll: true });
    if (initial == null) input.select();        // like an address bar: typing replaces the last query
    onInput();
    fitDrop();
  };

  const close = (then) => {
    if (!s.open) return;
    s.open = false;
    clearTimeout(s.timer);
    overlay.classList.remove("ls-in");
    fitDrop();
    const r = field.getBoundingClientRect();
    if (r.width) cover(r);
    s.hideTimer = setTimeout(() => {
      overlay.hidden = true;
      wrap.classList.remove("ls-away");
      then?.();
    }, reduced.matches ? 0 : EASE);
    field.focus({ preventScroll: true });
  };

  const pick = (item) => {
    if (!item) return;
    saveRecent(item);
    s.picked = item.name;
    paintField();
    // tell Python once the panel has landed, so the rerun does not reshuffle the page mid-animation
    close(() => s.trigger("pick", item));
  };

  // ---------------------------------------------------------------- events
  field.addEventListener("click", () => open());
  field.addEventListener("keydown", e => {
    if (e.key.length === 1 && !e.ctrlKey && !e.metaKey && !e.altKey && e.key !== " ") { e.preventDefault(); open(e.key); }
  });
  clear.addEventListener("click", () => { s.picked = null; s.q = ""; paintField(); s.trigger("unpick", true); });
  overlay.querySelector(".ls-backdrop").addEventListener("mousedown", () => close());
  input.addEventListener("input", onInput);
  input.addEventListener("keydown", e => {
    if (e.key === "ArrowDown" || e.key === "ArrowUp") {
      e.preventDefault();
      if (s.items.length) setActive((s.active + (e.key === "ArrowDown" ? 1 : -1) + s.items.length) % s.items.length);
    } else if (e.key === "Enter") {
      e.preventDefault();
      pick(s.items[Math.max(s.active, 0)]);
    } else if (e.key === "Escape") {
      e.preventDefault();
      close();
    }
  });
  const onSlash = e => {
    const t = e.target;
    if (e.key !== "/" || s.open || !field.offsetParent || t.isContentEditable || /^(INPUT|TEXTAREA|SELECT)$/.test(t.tagName)) return;
    e.preventDefault();
    open("");
  };
  const onResize = () => {
    if (!s.open) return;
    const t = target();
    settle(t);
    release(t);
    fitDrop();
  };
  document.addEventListener("keydown", onSlash);
  window.addEventListener("resize", onResize);

  paintField();
  return {
    update(data, setTriggerValue) {
      s.data = data;
      s.trigger = setTriggerValue;
      if (!s.open) s.picked = data.picked || null;
      paintField();
    },
    destroy() {
      s.ctrl?.abort();
      clearTimeout(s.timer);
      clearTimeout(s.hideTimer);
      clearTimeout(s.slowTimer);
      document.removeEventListener("keydown", onSlash);
      window.removeEventListener("resize", onResize);
      overlay.remove();
      wrap.remove();
    },
  };
}

export default function (component) {
  const { data, parentElement, setTriggerValue } = component;
  let inst = parentElement.__liveSearch;
  if (inst) {
    inst.update(data || {}, setTriggerValue);
  } else {
    inst = parentElement.__liveSearch = create(parentElement, data || {}, setTriggerValue);
  }
  // Streamlit only runs the cleanup returned last, when the element unmounts
  return () => {
    inst.destroy();
    if (parentElement.__liveSearch === inst) delete parentElement.__liveSearch;
  };
}
