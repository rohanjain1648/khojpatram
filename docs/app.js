// Links in the page header. Leave a value empty ("") to hide that link.
const LINKS = {
  repo: "https://github.com/rohanjain1648/khojpatram", // empty: worked out from the GitHub Pages address
  colab: "https://colab.research.google.com/github/rohanjain1648/khojpatram/blob/main/notebook/khojpatram_colab.ipynb",
  writeup: "writeup.pdf", // files next to this page stay hidden until they are published
  video: "https://youtu.be/wlag39ehw8g",
};

const INDEX_URL = "data/index.json";
const ANSWERS_URL = "data/answers.json";
const TRANSFORMERS_URL = "https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.4.0";
const DEFAULT_MODEL = "Xenova/multilingual-e5-small";
const MODEL_MB = 135; // quantised weights plus tokenizer
const PAGES_SHOWN = 5;
const RECORDED_LABEL = "Recorded answer from the Patram 1.5 GPU run";

const $ = (id) => document.getElementById(id);
const state = { docs: {}, chunks: [], vecs: null, bm25: null, answers: [], byQuestion: new Map(), run: 0, last: "" };
const meaning = { status: "off", loading: null, embed: null }; // off | loading | on | failed

/* ---------- small helpers ---------- */

// Builds DOM nodes. Strings always become text nodes, so document text is never parsed as HTML.
function el(tag, props = {}, ...kids) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(props)) {
    if (v === undefined || v === null || v === false) continue;
    if (k === "class") node.className = v;
    else if (k.startsWith("on")) node.addEventListener(k.slice(2), v);
    else node.setAttribute(k, v === true ? "" : v);
  }
  node.append(...kids.flat().filter((x) => x !== null && x !== undefined && x !== false));
  return node;
}

const isHindi = (s) => /\p{Script=Devanagari}/u.test(s);
const isLatin = (s) => !/\p{L}/u.test(s.replace(/\p{Script=Latin}/gu, ""));
const langOf = (s) => (isHindi(s) ? "hi" : undefined);
const asText = (v) => (Array.isArray(v) ? v.join(", ") : v === null || v === undefined ? "" : String(v));
const plural = (n, one) => `${n} ${one}${n === 1 ? "" : "s"}`;

function safeUrl(u) {
  try {
    const url = new URL(u, document.baseURI);
    return /^https?:$/.test(url.protocol) ? url.href : null;
  } catch {
    return null;
  }
}

function pageUrl(docId, page) {
  const base = state.docs[docId]?.pdf_url;
  const url = base && safeUrl(base);
  return url ? `${url.split("#")[0]}#page=${page}` : null;
}

const titleOf = (docId) => state.docs[docId]?.title || docId;

function pageLink(docId, page, text) {
  const href = pageUrl(docId, page);
  return href ? el("a", { href, target: "_blank", rel: "noopener" }, text) : el("span", {}, text);
}

/* ---------- word search (BM25) ---------- */

const STOP = new Set(
  ("a an the of in on at to for from by with and or is are was were be been do does did how many much what which who whom whose when where why that this these those it its as there " +
    "का की के को में से पर और या है हैं था थे थी हो क्या कौन कौनसा कितने कितनी कितना कब कहाँ किस किसने किन ने यह वह ये वे इस उस इन उन एक").split(" ")
);

const WORD = /\d+(?:[.,]\d+)+|[\p{L}\p{M}\p{N}]+/gu;

function stem(word) {
  let w = word.normalize("NFC").toLowerCase();
  if (/^\d/.test(w)) return w.replace(/,/g, "");
  if (/^[a-z]{4,}$/.test(w)) w = /ies$/.test(w) ? w.replace(/ies$/, "y") : w.replace(/([^su])s$/, "$1");
  return w;
}

const terms = (s) => (s.match(WORD) || []).map(stem).filter((w) => !STOP.has(w));

function buildBM25(chunks) {
  const postings = new Map();
  const lengths = [];
  let total = 0;
  chunks.forEach((chunk, i) => {
    const words = terms(chunk.text);
    const counts = new Map();
    for (const w of words) counts.set(w, (counts.get(w) || 0) + 1);
    for (const [w, n] of counts) {
      if (!postings.has(w)) postings.set(w, []);
      postings.get(w).push([i, n]);
    }
    lengths.push(words.length);
    total += words.length;
  });
  const N = chunks.length;
  const avg = total / Math.max(N, 1) || 1;
  const k1 = 1.2;
  const b = 0.75;
  return (query) => {
    const scores = new Map();
    for (const w of new Set(terms(query))) {
      const list = postings.get(w);
      if (!list) continue;
      const idf = Math.log(1 + (N - list.length + 0.5) / (list.length + 0.5));
      for (const [i, n] of list) {
        const part = (idf * n * (k1 + 1)) / (n + k1 * (1 - b + (b * lengths[i]) / avg));
        scores.set(i, (scores.get(i) || 0) + part);
      }
    }
    return [...scores].sort((x, y) => y[1] - x[1]).map(([i]) => i);
  };
}

/* ---------- meaning search (multilingual embeddings) ---------- */

function decodeVector(b64) {
  const raw = atob(b64);
  const v = new Float32Array(raw.length);
  let sum = 0;
  for (let i = 0; i < raw.length; i++) {
    const x = (raw.charCodeAt(i) << 24) >> 24; // unsigned byte to signed int8
    v[i] = x;
    sum += x * x;
  }
  const norm = Math.sqrt(sum) || 1;
  for (let i = 0; i < v.length; i++) v[i] /= norm;
  return v;
}

function loadMeaning() {
  if (meaning.loading) return meaning.loading;
  meaning.status = "loading";
  const files = new Map();
  showMode(0);
  meaning.loading = (async () => {
    const { pipeline, env } = await import(TRANSFORMERS_URL);
    env.allowLocalModels = false;
    env.useWasmCache = false; // the normal browser cache already keeps the runtime
    const extract = await pipeline("feature-extraction", state.model, {
      dtype: "q8",
      progress_callback: (e) => {
        if (e.status !== "progress" || !e.file) return;
        files.set(e.file, e.loaded || 0);
        let done = 0;
        for (const n of files.values()) done += n;
        showMode(done / 1e6);
      },
    });
    meaning.embed = async (q) => (await extract(`query: ${q}`, { pooling: "mean", normalize: true })).data;
    meaning.status = "on";
    showMode();
  })();
  meaning.loading.catch((err) => {
    console.warn("Meaning search did not load:", err?.message || err);
    meaning.loading = null;
    meaning.status = "failed";
    showMode();
  });
  return meaning.loading;
}

function rankByMeaning(q) {
  return state.vecs
    .map((v, i) => {
      if (!v || v.length !== q.length) return null;
      let s = 0;
      for (let k = 0; k < v.length; k++) s += v[k] * q[k];
      return [i, s];
    })
    .filter(Boolean)
    .sort((a, b) => b[1] - a[1])
    .map(([i]) => i);
}

// Reciprocal rank fusion: a chunk scores 1/(60 + rank) in each list it appears in.
function fuse(...lists) {
  const scores = new Map();
  for (const list of lists) list.slice(0, 50).forEach((i, r) => scores.set(i, (scores.get(i) || 0) + 1 / (61 + r)));
  return [...scores].sort((a, b) => b[1] - a[1]).map(([i]) => i);
}

function topPages(order) {
  const out = new Map();
  for (const i of order) {
    const { doc, page } = state.chunks[i];
    const key = `${doc}|${page}`;
    if (!out.has(key)) out.set(key, { doc, page, chunk: i });
    if (out.size === PAGES_SHOWN) break;
  }
  return [...out.values()];
}

/* ---------- snippets ---------- */

// Tidies table pipes and markup for display. The result is only ever shown as text.
const tidy = (t) =>
  t
    .replace(/<\/?[a-zA-Z][^<>]*>/g, " ")
    .replace(/^[\s|:-]+$/gm, " ")
    .replace(/\s*\|\s*/g, "  ")
    .replace(/\*\*|__|`+|^#{1,6}\s/gm, "")
    .replace(/[^\S ]+/g, "  ")
    .replace(/ {3,}/g, "  ")
    .trim();

function snippet(text, wanted) {
  const full = tidy(text);
  const size = 320;
  const hits = [...full.matchAll(WORD)].map((m) => ({ at: m.index, end: m.index + m[0].length, w: stem(m[0]) })).filter((h) => wanted.has(h.w));
  let start = 0;
  let best = 0;
  for (const h of hits) {
    const from = Math.max(0, h.at - 60);
    const seen = new Set(hits.filter((x) => x.at >= from && x.end <= from + size).map((x) => x.w)).size;
    if (seen > best) [best, start] = [seen, from];
  }
  if (start > 0) start = full.indexOf(" ", start) + 1 || start;
  let end = Math.min(full.length, start + size);
  if (end < full.length) end = Math.max(full.lastIndexOf(" ", end), start + 1);

  const p = el("p", { class: "snippet", lang: langOf(full.slice(start, end)) });
  if (start > 0) p.append("… ");
  let at = start;
  for (const h of hits) {
    if (h.at < start || h.end > end) continue;
    p.append(full.slice(at, h.at), el("mark", {}, full.slice(h.at, h.end)));
    at = h.end;
  }
  p.append(full.slice(at, end));
  if (end < full.length) p.append(" …");
  return p;
}

/* ---------- drawing the page ---------- */

function showMode(mb) {
  const box = $("mode");
  if (!state.vecs) return box.replaceChildren(el("p", {}, "Matching by words."));
  const turnOn = (label) => el("button", { type: "button", class: "text-button", onclick: () => ask(state.last, { useMeaning: true }) }, label);
  if (meaning.status === "loading") {
    if (!box.querySelector("progress")) {
      box.replaceChildren(el("p", { id: "mode-text" }), el("progress", { max: MODEL_MB, value: 0, "aria-labelledby": "mode-text" }));
    }
    const done = Math.min(Math.round(mb || 0), MODEL_MB);
    $("mode-text").textContent = done >= MODEL_MB ? "Starting the meaning model…" : `Loading the meaning model: ${done} of ${MODEL_MB} MB`;
    box.querySelector("progress").value = done;
  } else if (meaning.status === "on") {
    box.replaceChildren(el("p", {}, "Matching by words and meaning."));
  } else if (meaning.status === "failed") {
    box.replaceChildren(el("p", {}, "The meaning model did not load, so this is matching by words only. ", turnOn("Try again")));
  } else {
    box.replaceChildren(el("p", {}, "Matching by words. ", turnOn("Match by meaning too"), ` (loads ${MODEL_MB} MB once)`));
  }
}

function drawAnswer(rec) {
  const box = $("answer");
  box.hidden = !rec;
  if (!rec) return box.replaceChildren();
  const text = rec.found ? asText(rec.answer) : "Not found";
  const cites = (rec.found ? rec.pages || [] : []).map((p) => el("li", {}, pageLink(p.doc, p.page, `Page ${p.page}, ${titleOf(p.doc)}`)));
  const gold = asText(rec.gold);
  const verdict = rec.correct === true ? "Marked correct." : rec.correct === false ? "Marked wrong." : null;
  const parts = [
    el("h2", { id: "answer-h", class: "label" }, RECORDED_LABEL),
    el("p", { class: "answer-text", lang: langOf(text) }, text),
    rec.found ? null : el("p", {}, "Patram did not find an answer to this question in these documents."),
    cites.length ? el("ul", { class: "cites", "aria-label": "Cited pages" }, cites) : null,
    gold ? el("p", { class: "check" }, `Expected answer: ${gold}. `, verdict && el("strong", {}, verdict)) : null,
  ];
  box.replaceChildren(...parts.filter(Boolean)); // replaceChildren would print a null as text
}

function drawPages(question, rec, pages, waiting) {
  const box = $("pages");
  box.hidden = false;
  const cited = new Set((rec?.found ? rec.pages || [] : []).map((p) => `${p.doc}|${p.page}`));
  const wanted = new Set(terms(question));
  const kids = [];

  if (!pages.length) {
    if (waiting) {
      kids.push(el("h2", { id: "pages-h" }, "Search results"), el("p", { class: "quiet" }, "This question shares no words with the documents. Results will appear when the meaning model has loaded."));
    } else {
      kids.push(el("h2", { id: "pages-h" }, rec ? "Search results" : "Not found"), el("p", { class: "quiet" }, noMatchText(question)));
    }
  } else {
    const note = rec
      ? "Found by the search on this page, for comparison."
      : "Search results only. Patram has not answered this question, because this page has no GPU to run it.";
    kids.push(
      el("h2", { id: "pages-h" }, "Search results"),
      el("p", { class: "quiet" }, note, !rec && LINKS.colab ? [" ", el("a", { href: safeUrl(LINKS.colab), target: "_blank", rel: "noopener" }, "Ask Patram in the Colab notebook")] : null),
      el(
        "ol",
        {},
        pages.map((p) => {
          const count = state.docs[p.doc]?.pages;
          return el(
            "li",
            {},
            el("div", { class: "folio" }, el("span", { class: "folio-word" }, "Page "), el("b", {}, p.page), count ? el("span", {}, ` of ${count}`) : null),
            el(
              "div",
              { class: "found" },
              el("h3", { lang: langOf(titleOf(p.doc)) }, titleOf(p.doc)),
              snippet(state.chunks[p.chunk].show || state.chunks[p.chunk].text, wanted),
              el("p", { class: "found-foot" }, pageLink(p.doc, p.page, `Open page ${p.page} in the PDF`), cited.has(`${p.doc}|${p.page}`) ? el("span", { class: "tag" }, "Cited in the recorded answer") : null)
            )
          );
        })
      )
    );
  }
  box.replaceChildren(...kids);
  drawShelf(pages, cited);
}

function noMatchText(question) {
  if (isLatin(question)) return "No page in these documents shares any words with that question.";
  if (!state.vecs) return "This page can only match by words, and the documents are not in the language of your question.";
  return "The meaning model did not load. Questions that are not in the language of the documents need it.";
}

function drawShelf(pages = [], cited = new Set()) {
  const hits = new Set(pages.map((p) => `${p.doc}|${p.page}`));
  const items = Object.entries(state.docs).map(([id, doc]) => {
    const ticks = [];
    const lit = [];
    for (let n = 1; n <= (doc.pages || 0); n++) {
      const key = `${id}|${n}`;
      const kind = cited.has(key) ? "cited" : hits.has(key) ? "hit" : "";
      if (kind) lit.push(n);
      ticks.push(el("i", { class: kind || false }));
    }
    const href = doc.pdf_url && safeUrl(doc.pdf_url);
    const name = doc.title || id;
    return el(
      "li",
      {},
      href ? el("a", { href, target: "_blank", rel: "noopener", lang: langOf(name) }, name) : el("span", {}, name),
      el("div", { class: "ticks", "aria-hidden": "true" }, ticks),
      el("p", { class: "quiet" }, lit.length ? `${lit.length > 1 ? "Pages" : "Page"} ${lit.join(", ")} of ${doc.pages}` : plural(doc.pages || 0, "page"))
    );
  });
  $("shelf-list").replaceChildren(...items);
}

const LANGS = { en: "In English", hi: "हिन्दी में", mr: "मराठी", bn: "বাংলা", ta: "தமிழ்", te: "తెలుగు", gu: "ગુજરાતી", kn: "ಕನ್ನಡ", ml: "മലയാളം", pa: "ਪੰਜਾਬੀ" };

function drawSamples() {
  const groups = new Map();
  const add = (name, rec) => (groups.has(name) ? groups.get(name).push(rec) : groups.set(name, [rec]));
  for (const rec of state.answers) if (rec.found && rec.correct !== false) add(LANGS[rec.lang] || rec.lang || LANGS.en, rec);
  for (const rec of state.answers) if (!rec.found && rec.correct !== false) add("The answer is not in the documents", rec);
  for (const rec of state.answers) if (rec.correct === false) add("Patram got these wrong", rec);
  if (!groups.size) return;

  const pick = (rec) => {
    $("q").value = rec.question;
    fitBox();
    ask(rec.question);
    $("ask").scrollIntoView({ block: "start" });
  };
  const blocks = [...groups].map(([name, list]) => {
    const rows = list.map((rec, i) => el("li", { hidden: i >= 3 }, el("button", { type: "button", lang: langOf(rec.question), onclick: () => pick(rec) }, rec.question)));
    const more =
      list.length > 3 &&
      el(
        "button",
        {
          type: "button",
          class: "text-button",
          onclick: (e) => {
            rows.forEach((r) => (r.hidden = false));
            rows[3].querySelector("button").focus();
            e.currentTarget.remove();
          },
        },
        `Show ${list.length - 3} more`
      );
    return el("div", { class: "sample-group" }, el("h3", { lang: langOf(name) }, name), el("ul", {}, rows), more);
  });
  $("samples").replaceChildren(el("h2", { id: "samples-h" }, "Questions with a recorded answer"), el("div", { class: "sample-grid" }, blocks));
  $("samples").hidden = false;
}

async function drawLinks() {
  const m = location.hostname.match(/^([\w-]+)\.github\.io$/);
  const guessed = m ? `https://github.com/${m[1]}/${location.pathname.split("/")[1] || ""}` : "";
  const items = [
    ["Code", LINKS.repo || guessed],
    ["Colab notebook", LINKS.colab],
    ["Write-up", LINKS.writeup],
    ["Video", LINKS.video],
  ];
  const links = await Promise.all(
    items.map(async ([name, u]) => {
      const href = u && safeUrl(u);
      if (!href) return null;
      const local = new URL(href).origin === location.origin;
      const exists = !local || (await fetch(href, { method: "HEAD" }).then((r) => r.ok, () => false));
      return exists ? el("a", { href }, name) : null;
    })
  );
  $("links").replaceChildren(...links.filter(Boolean));
}

/* ---------- asking ---------- */

// Exact match only (ignoring case, spacing and punctuation). The benchmark has near-identical
// question pairs where only one is answerable, so a fuzzy match could show the wrong answer.
const questionKey = (s) => (s.normalize("NFC").toLowerCase().match(/[\p{L}\p{M}\p{N}]+/gu) || []).join(" ");

const say = (text) => ($("status").textContent = text);

async function ask(question, { useMeaning = false } = {}) {
  const q = (question || "").trim();
  if (!state.bm25) return;
  if (!q) {
    if (useMeaning) return void loadMeaning().catch(() => {});
    say("Type a question first, or pick one below.");
    $("q").focus();
    return;
  }
  const run = ++state.run;
  state.last = q;
  const hash = `#q=${encodeURIComponent(q)}`;
  if (location.hash !== hash) history.replaceState(null, "", hash);

  const rec = state.byQuestion.get(questionKey(q));
  const byWords = state.bm25(q);
  const wantMeaning = state.vecs && (useMeaning || meaning.status === "on" || meaning.status === "loading" || !isLatin(q));
  drawAnswer(rec);
  drawPages(q, rec, topPages(byWords), wantMeaning);
  const report = (pages) => say(`${rec ? (rec.found ? "Recorded answer shown. " : "Recorded answer: not found. ") : ""}${pages.length ? `${plural(pages.length, "page")} found by the search.` : "The search found no matching page."}`);
  if (!wantMeaning) return report(topPages(byWords));

  try {
    if (meaning.status !== "on") say("Loading the meaning model. This happens once.");
    await loadMeaning();
    const vector = await meaning.embed(q);
    if (run !== state.run) return;
    const pages = topPages(fuse(byWords, rankByMeaning(vector)));
    drawPages(q, rec, pages, false);
    report(pages);
  } catch {
    if (run !== state.run) return;
    drawPages(q, rec, topPages(byWords), false);
    say("The meaning model did not load. These results match by words only.");
  }
}

function fitBox() {
  const box = $("q");
  box.style.height = "auto";
  box.style.height = `${box.scrollHeight + 4}px`;
}

function askFromAddress() {
  const m = location.hash.match(/^#q=(.+)$/);
  if (!m) return;
  try {
    const q = decodeURIComponent(m[1]);
    if (q === state.last) return;
    $("q").value = q;
    fitBox();
    ask(q);
  } catch {
    /* a badly encoded link: ignore it */
  }
}

async function getJson(url) {
  const res = await fetch(url, { cache: "no-cache" });
  if (!res.ok) throw new Error(`${url}: ${res.status}`);
  return res.json();
}

async function start() {
  drawLinks();
  $("ask").addEventListener("submit", (e) => {
    e.preventDefault();
    ask($("q").value);
  });
  $("q").addEventListener("input", fitBox);
  $("q").addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey && !e.isComposing) {
      e.preventDefault();
      ask(e.target.value);
    }
  });

  const [index, answers] = await Promise.allSettled([getJson(INDEX_URL), getJson(ANSWERS_URL)]);
  if (index.status === "rejected" || !index.value?.chunks?.length) {
    say("The document index has not been added to this page yet, so there is nothing to search. Please check back later.");
    $("status").classList.add("problem");
    document.querySelector(".go").disabled = true;
    return;
  }

  state.docs = index.value.docs || {};
  state.chunks = index.value.chunks.map((c) => ({ ...c, text: asText(c.text) }));
  state.model = index.value.embed_model || DEFAULT_MODEL;
  state.bm25 = buildBM25(state.chunks);
  if (state.chunks.some((c) => c.vec)) state.vecs = state.chunks.map((c) => (c.vec ? decodeVector(c.vec) : null));

  if (answers.status === "fulfilled" && Array.isArray(answers.value)) {
    state.answers = answers.value.filter((a) => a && a.question);
    for (const a of state.answers) state.byQuestion.set(questionKey(a.question), a);
  }

  const docs = Object.values(state.docs);
  const pageCount = docs.reduce((n, d) => n + (d.pages || 0), 0);
  $("shelf-note").textContent = `${plural(docs.length, "document")}, ${plural(pageCount, "page")}. ${index.value.reader ? `Read by ${index.value.reader}. ` : ""}Pages light up when a search finds them.`;
  $("shelf").hidden = false;
  drawShelf();
  showMode();
  drawSamples();
  say(state.answers.length ? "" : "Recorded answers are not available, so this page will show search results only.");
  askFromAddress();
  addEventListener("hashchange", askFromAddress);
}

start();
