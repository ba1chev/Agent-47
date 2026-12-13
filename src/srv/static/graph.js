const NS = "http://www.w3.org/2000/svg";
const ORDER = ["agent", "context", "memory", "message", "model", "tool", "trace", "srv"];
const COLORS = {
  agent: "#9b7bff",
  context: "#f2a93b",
  memory: "#2fbf8f",
  message: "#ee5fa7",
  model: "#1fb6d3",
  tool: "#8cc63f",
  trace: "#ff8540",
  srv: "#98a2b3"
};
const KINDS = {class: "class", model: "pydantic model", abstract: "abstract base", enum: "enum"};
const HEIGHT = 24;
const ROW = 32;
const INDENT = 22;
const TITLE = 46;
const PAD = 18;
const GAP = 28;
const MAX_ROWS = 14;
const SIDE_ROWS = 12;
const STEP = 50;

const toggle = document.getElementById("graph-toggle");
const svg = document.getElementById("graph-canvas");
const panel = document.getElementById("graph-info");
const search = document.getElementById("graph-search");
const summary = document.getElementById("graph-summary");
const chips = document.getElementById("graph-families");
const allUses = document.getElementById("graph-uses");
const nav = document.getElementById("graph-nav");
const heading = document.getElementById("graph-title");

const state = {
  nodes: [],
  edges: [],
  byId: new Map(),
  families: [],
  blocks: new Map(),
  hidden: new Set(),
  view: {x: 0, y: 0, k: 1},
  mode: "overview",
  focus: null,
  history: [],
  hovered: null,
  loading: null
};
let viewport, blockLayer, edgeLayer, nodeLayer, pan = null, moving = 0, viewing = 0;

function make(name, attributes = {}, parent = null) {
  const node = document.createElementNS(NS, name);
  for (const [key, value] of Object.entries(attributes)) node.setAttribute(key, value);
  parent?.appendChild(node);
  return node;
}

function add(parent, tag, className = "", text = "") {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text) node.textContent = text;
  parent.appendChild(node);
  return node;
}

function color(family) {
  return COLORS[family] ?? COLORS.srv;
}

function byName(a, b) {
  return a.name.localeCompare(b.name);
}

function unique(nodes) {
  return [...new Set(nodes)];
}

/* Data */

async function load() {
  const response = await fetch("/static/graph.json", {cache: "no-store"});
  if (!response.ok) throw new Error(`graph.json returned ${response.status}`);
  const data = await response.json();
  const context = document.createElement("canvas").getContext("2d");
  context.font = "500 12px ui-sans-serif, system-ui, sans-serif";
  state.nodes = data.nodes.map(node => ({
    ...node,
    w: Math.ceil(context.measureText(node.name).width) + 36,
    x: 0, y: 0, tx: 0, ty: 0, shown: false, where: null,
    parents: [], children: [], uses: [], usedBy: []
  }));
  state.byId = new Map(state.nodes.map(node => [node.id, node]));
  state.edges = data.edges
    .map(edge => ({...edge, source: state.byId.get(edge.source), target: state.byId.get(edge.target)}))
    .filter(edge => edge.source && edge.target);
  for (const edge of state.edges) {
    if (edge.type === "inherits") {
      edge.target.parents.push(edge);
      edge.source.children.push(edge);
    } else {
      edge.target.uses.push(edge);
      edge.source.usedBy.push(edge);
    }
  }
  state.families = unique([...ORDER, ...state.nodes.map(node => node.family)])
    .filter(family => state.nodes.some(node => node.family === family));
}

/* Overview: every family is a panel with its inheritance trees */

function trees(family) {
  const members = state.nodes.filter(node => node.family === family);
  const seen = new Set();
  const walk = (node, depth, rows) => {
    if (seen.has(node)) return rows;
    seen.add(node);
    rows.push({node, depth});
    const children = node.children.map(edge => edge.target).filter(child => child.family === family);
    for (const child of children.sort(byName)) walk(child, depth + 1, rows);
    return rows;
  };
  return members
    .filter(node => !node.parents.some(edge => edge.source.family === family))
    .sort(byName)
    .map(root => walk(root, 0, []))
    .sort((a, b) => Math.min(b.length, 2) - Math.min(a.length, 2) || b.length - a.length);
}

function layoutOverview() {
  for (const node of state.nodes) {
    node.shown = false;
    node.where = null;
  }
  const blocks = [];
  for (const family of state.families) {
    if (state.hidden.has(family)) continue;
    const columns = [];
    let current = [];
    for (const tree of trees(family)) {
      if (current.length && current.length + tree.length > MAX_ROWS) {
        columns.push(current);
        current = [];
      }
      current.push(...tree);
    }
    if (current.length) columns.push(current);
    let x = PAD;
    for (const column of columns) {
      column.forEach(({node, depth}, index) => {
        node.tx = x + depth * INDENT;
        node.ty = TITLE + index * ROW;
        node.shown = true;
      });
      x += Math.max(...column.map(({node, depth}) => depth * INDENT + node.w)) + GAP;
    }
    const rows = Math.max(...columns.map(column => column.length));
    blocks.push({family, columns, w: x - GAP + PAD, h: TITLE + (rows - 1) * ROW + HEIGHT + PAD});
  }
  const rect = svg.getBoundingClientRect();
  const aspect = rect.width / Math.max(rect.height, 1);
  const area = blocks.reduce((sum, block) => sum + (block.w + 36) * (block.h + 36), 0);
  const width = Math.max(...blocks.map(block => block.w), Math.sqrt(area * aspect));
  let x = 0;
  let y = 0;
  let line = 0;
  state.blocks.clear();
  for (const block of blocks) {
    if (x > 0 && x + block.w > width) {
      x = 0;
      y += line + 36;
      line = 0;
    }
    block.x = x;
    block.y = y;
    for (const column of block.columns) {
      for (const {node} of column) {
        node.tx += x;
        node.ty += y;
      }
    }
    state.blocks.set(block.family, block);
    x += block.w + 36;
    line = Math.max(line, block.h);
  }
}

/* Focus: one class in the middle, bases above, subclasses below, uses left and users right */

function row(nodes, y, place) {
  const width = nodes.reduce((sum, node) => sum + node.w, 0) + (nodes.length - 1) * 24;
  let x = -width / 2;
  for (const node of nodes) {
    place(node, x, y);
    x += node.w + 24;
  }
  return width / 2;
}

function side(items, direction, start, place) {
  const columns = [];
  for (let i = 0; i < items.length; i += SIDE_ROWS) columns.push(items.slice(i, i + SIDE_ROWS));
  let edge = start;
  for (const column of columns) {
    const width = Math.max(...column.map(([node]) => node.w));
    column.forEach(([node, where], index) => {
      const y = (index - (column.length - 1) / 2) * STEP - HEIGHT / 2;
      place(node, direction < 0 ? edge - node.w : edge, y, where, direction < 0 ? "end" : "start");
    });
    edge += direction * (width + 70);
  }
}

function layoutFocus(focus) {
  const placed = new Set();
  for (const node of state.nodes) {
    node.shown = false;
    node.where = null;
  }
  const place = (node, x, y, where = null, align = "start") => {
    if (placed.has(node)) return;
    placed.add(node);
    node.shown = true;
    node.tx = x;
    node.ty = y;
    node.where = where;
    node.align = align;
  };
  place(focus, -focus.w / 2, -HEIGHT / 2);
  let half = focus.w / 2;
  let level = [focus];
  state.ancestors = new Set([focus]);
  for (let depth = 1; ; depth++) {
    const parents = unique(level.flatMap(node => node.parents.map(edge => edge.source))).filter(node => !placed.has(node));
    if (!parents.length) break;
    half = Math.max(half, row(parents, -HEIGHT / 2 - depth * 90, place));
    parents.forEach(node => state.ancestors.add(node));
    level = parents;
  }
  const children = focus.children.map(edge => edge.target).filter(node => !placed.has(node)).sort(byName);
  for (let i = 0; i < children.length; i += 4) half = Math.max(half, row(children.slice(i, i + 4), HEIGHT / 2 + 66 + i / 4 * STEP, place));
  const order = ([a], [b]) => state.families.indexOf(a.family) - state.families.indexOf(b.family) || byName(a, b);
  const uses = focus.uses.map(edge => [edge.source, edge.where]).filter(([node]) => !placed.has(node)).sort(order);
  const users = focus.usedBy.map(edge => [edge.target, edge.where]).filter(([node]) => !placed.has(node)).sort(order);
  side(uses, -1, -half - 170, place);
  side(users, 1, half + 170, place);
}

/* Drawing */

function icon(kind, parent) {
  if (kind === "enum") return make("polygon", {class: "icon", points: "13,6.5 18.5,12 13,17.5 7.5,12"}, parent);
  if (kind === "model") return make("rect", {class: "icon", x: 8.5, y: 7.5, width: 9, height: 9, rx: 2}, parent);
  return make("circle", {class: `icon${kind === "abstract" ? " hollow" : ""}`, cx: 13, cy: 12, r: kind === "abstract" ? 4 : 4.5}, parent);
}

function build() {
  svg.replaceChildren();
  const defs = make("defs", {}, svg);
  for (const type of ["inherits", "uses"]) {
    const marker = make("marker", {
      id: `arrow-${type}`, class: `arrow ${type}`, viewBox: "0 0 10 10", refX: "9", refY: "5",
      markerWidth: "8", markerHeight: "8", markerUnits: "userSpaceOnUse", orient: "auto"
    }, defs);
    make("path", {d: "M0,1 L10,5 L0,9 Z"}, marker);
  }
  viewport = make("g", {}, svg);
  blockLayer = make("g", {}, viewport);
  edgeLayer = make("g", {}, viewport);
  nodeLayer = make("g", {}, viewport);
  for (const family of state.families) {
    const group = make("g", {class: "family", "data-family": family}, blockLayer);
    group.style.setProperty("--c", color(family));
    const count = state.nodes.filter(node => node.family === family).length;
    make("rect", {class: "family-box", rx: 14}, group);
    make("text", {class: "family-title", x: PAD, y: 28}, group).textContent = `${family.toUpperCase()} · ${count}`;
  }
  for (const edge of state.edges) {
    edge.el = make("path", {class: `edge ${edge.type}`, "marker-end": `url(#arrow-${edge.type})`}, edgeLayer);
  }
  for (const node of state.nodes) {
    node.el = make("g", {class: "node", "data-id": node.id}, nodeLayer);
    node.el.style.setProperty("--c", color(node.family));
    make("rect", {class: "pill", width: node.w, height: HEIGHT, rx: 7}, node.el);
    icon(node.kind, node.el);
    make("text", {class: "label", x: 24, y: 16}, node.el).textContent = node.name;
    node.whereEl = make("text", {class: "where", x: 4, y: HEIGHT + 13}, node.el);
  }
}

function anchor(node, side) {
  if (side === "left") return [node.x, node.y + HEIGHT / 2];
  if (side === "right") return [node.x + node.w, node.y + HEIGHT / 2];
  if (side === "top") return [node.x + node.w / 2, node.y];
  return [node.x + node.w / 2, node.y + HEIGHT];
}

function path(edge) {
  const {source, target} = edge;
  if (state.mode === "overview" && edge.type === "inherits" && source.family === target.family) {
    const x = source.x + 13;
    const y = target.y + HEIGHT / 2;
    return `M${x},${source.y + HEIGHT} V${y - 6} Q${x},${y} ${x + 6},${y} H${target.x - 2}`;
  }
  let from, to, horizontal = true;
  if (target.x > source.x + source.w + 20) {
    from = anchor(source, "right");
    to = anchor(target, "left");
  } else if (target.x + target.w < source.x - 20) {
    from = anchor(source, "left");
    to = anchor(target, "right");
  } else {
    horizontal = false;
    const below = target.y > source.y;
    from = anchor(source, below ? "bottom" : "top");
    to = anchor(target, below ? "top" : "bottom");
  }
  const [ax, ay] = from;
  const [bx, by] = to;
  if (horizontal) {
    const bend = Math.max(40, Math.abs(bx - ax) / 2);
    const sign = bx > ax ? 1 : -1;
    return `M${ax},${ay} C${ax + bend * sign},${ay} ${bx - bend * sign},${by} ${bx},${by}`;
  }
  const bend = Math.max(24, Math.abs(by - ay) / 2);
  const sign = by > ay ? 1 : -1;
  return `M${ax},${ay} C${ax},${ay + bend * sign} ${bx},${by - bend * sign} ${bx},${by}`;
}

function shows(edge) {
  if (!edge.source.shown || !edge.target.shown) return false;
  if (state.mode === "focus") {
    const focus = state.focus;
    if (edge.source === focus || edge.target === focus) return true;
    return edge.type === "inherits" && state.ancestors.has(edge.source) && state.ancestors.has(edge.target);
  }
  if (edge.type === "inherits") return true;
  const hovered = state.byId.get(state.hovered);
  return allUses.checked || edge.source === hovered || edge.target === hovered;
}

function draw() {
  for (const node of state.nodes) node.el.setAttribute("transform", `translate(${node.x.toFixed(1)},${node.y.toFixed(1)})`);
  for (const edge of state.edges) {
    if (edge.visible) edge.el.setAttribute("d", path(edge));
  }
}

function drawBlocks() {
  for (const group of blockLayer.children) {
    const block = state.blocks.get(group.dataset.family);
    group.classList.toggle("gone", state.mode !== "overview" || !block);
    if (!block) continue;
    group.setAttribute("transform", `translate(${block.x},${block.y})`);
    const box = group.querySelector("rect");
    box.setAttribute("width", block.w);
    box.setAttribute("height", block.h);
  }
}

function move() {
  const id = ++moving;
  const start = new Map(state.nodes.map(node => [node, [node.x, node.y]]));
  for (const node of state.nodes) {
    if (node.shown && node.el.dataset.was === "gone") start.set(node, [node.tx, node.ty]);
  }
  const begin = performance.now();
  const step = now => {
    if (id !== moving) return;
    const t = Math.min(1, (now - begin) / 450);
    const ease = 1 - Math.pow(1 - t, 3);
    for (const node of state.nodes) {
      const [x, y] = start.get(node);
      node.x = x + (node.tx - x) * ease;
      node.y = y + (node.ty - y) * ease;
    }
    draw();
    if (t < 1) requestAnimationFrame(step);
  };
  requestAnimationFrame(step);
}

/* View */

function apply() {
  const {x, y, k} = state.view;
  viewport.setAttribute("transform", `translate(${x},${y}) scale(${k})`);
}

function animate(target) {
  const start = {...state.view};
  const begin = performance.now();
  const id = ++viewing;
  const step = now => {
    if (id !== viewing) return;
    const t = Math.min(1, (now - begin) / 450);
    const ease = 1 - Math.pow(1 - t, 3);
    for (const key of ["x", "y", "k"]) state.view[key] = start[key] + (target[key] - start[key]) * ease;
    apply();
    if (t < 1) requestAnimationFrame(step);
  };
  requestAnimationFrame(step);
}

function fit(smooth = true) {
  const nodes = state.nodes.filter(node => node.shown);
  if (!nodes.length) return;
  const boxes = [
    ...nodes.map(node => [node.tx, node.ty, node.tx + node.w, node.ty + HEIGHT + (node.where ? 16 : 0)]),
    ...(state.mode === "overview" ? [...state.blocks.values()].map(block => [block.x, block.y, block.x + block.w, block.y + block.h]) : [])
  ];
  const left = Math.min(...boxes.map(box => box[0]));
  const top = Math.min(...boxes.map(box => box[1]));
  const right = Math.max(...boxes.map(box => box[2]));
  const bottom = Math.max(...boxes.map(box => box[3]));
  const rect = svg.getBoundingClientRect();
  const offset = state.mode === "focus" ? 56 : 0;
  const width = rect.width - (panel.hidden ? 0 : panel.offsetWidth + 32);
  const height = rect.height - offset - 44;
  const k = Math.max(0.2, Math.min(1.4, Math.min(width / (right - left + 60), height / (bottom - top + 60))));
  const target = {k, x: width / 2 - (left + right) / 2 * k, y: offset + height / 2 - (top + bottom) / 2 * k};
  if (smooth) animate(target);
  else {
    state.view = target;
    apply();
  }
}

/* State */

function matches(node) {
  const query = search.value.trim().toLowerCase();
  return query !== "" && node.shown && node.name.toLowerCase().includes(query);
}

function refresh() {
  const hovered = state.byId.get(state.hovered) ?? null;
  let lit = null;
  if (hovered) {
    lit = new Set([hovered]);
    for (const edge of state.edges) {
      if (edge.source.shown && edge.target.shown && (edge.source === hovered || edge.target === hovered)) {
        lit.add(edge.source);
        lit.add(edge.target);
      }
    }
  } else if (state.mode === "overview" && search.value.trim()) {
    lit = new Set(state.nodes.filter(matches));
  }
  for (const node of state.nodes) {
    node.el.dataset.was = node.el.classList.contains("gone") ? "gone" : "";
    node.el.classList.toggle("gone", !node.shown);
    node.el.classList.toggle("dim", lit !== null && !lit.has(node));
    node.el.classList.toggle("lit", lit?.has(node) ?? false);
    node.el.classList.toggle("focus", node === state.focus);
    node.whereEl.textContent = node.where ? `in ${node.where.join(", ")}` : "";
    node.whereEl.setAttribute("x", node.align === "end" ? node.w - 4 : 4);
    node.whereEl.setAttribute("text-anchor", node.align === "end" ? "end" : "start");
  }
  for (const edge of state.edges) {
    edge.visible = shows(edge);
    edge.el.classList.toggle("gone", !edge.visible);
    edge.el.classList.toggle("lit", hovered !== null && (edge.source === hovered || edge.target === hovered));
    edge.el.classList.toggle("dim", hovered !== null && edge.source !== hovered && edge.target !== hovered);
  }
  nav.hidden = state.mode !== "focus";
  if (state.mode === "focus") {
    const focus = state.focus;
    heading.textContent = focus.name;
    summary.textContent = `${focus.parents.length} bases · ${focus.children.length} subclasses · uses ${focus.uses.length} · used by ${focus.usedBy.length}`;
  } else {
    const shown = state.nodes.filter(node => node.shown).length;
    const found = search.value.trim() ? ` · ${state.nodes.filter(matches).length} found` : "";
    summary.textContent = `${shown} classes · ${state.edges.filter(edge => edge.type === "inherits" && edge.visible).length} inherits${found}`;
  }
  draw();
}

function overview() {
  state.mode = "overview";
  state.focus = null;
  state.history = [];
  state.hovered = null;
  panel.hidden = true;
  layoutOverview();
  drawBlocks();
  refresh();
  move();
  fit();
}

function enter(node, remember = true) {
  if (remember && state.mode === "focus" && state.focus !== node) state.history.push(state.focus.id);
  state.mode = "focus";
  state.focus = node;
  state.hovered = null;
  layoutFocus(node);
  drawBlocks();
  describe(node);
  refresh();
  move();
  fit();
}

function back() {
  const previous = state.byId.get(state.history.pop());
  if (previous) enter(previous, false);
  else overview();
}

/* Panel */

function link(parent, node, where = null) {
  const button = add(parent, "button", "info-link");
  button.type = "button";
  add(button, "i", "dot").style.setProperty("--c", color(node.family));
  add(button, "span", "", node.name);
  if (where) add(button, "small", "", where.join(", "));
  button.addEventListener("click", () => enter(node));
}

function section(title, count, type = "") {
  if (!count) return null;
  const box = add(panel, "section", "info-section");
  const label = add(box, "h4");
  if (type) add(label, "i", `line ${type}`);
  add(label, "span", "", `${title} · ${count}`);
  return box;
}

function describe(node) {
  panel.replaceChildren();
  panel.hidden = false;
  const head = add(panel, "div", "info-head");
  add(head, "h3", "", node.name);
  const tags = add(panel, "div", "info-tags");
  const family = add(tags, "span", "tag");
  add(family, "i", "dot").style.setProperty("--c", color(node.family));
  add(family, "span", "", node.family);
  add(tags, "span", "tag", KINDS[node.kind] ?? node.kind);
  for (const base of node.external_bases) add(tags, "span", "tag muted", base);
  add(panel, "code", "info-file", `${node.file}:${node.line}`);
  if (node.doc) add(panel, "p", "info-doc", node.doc.split("\n").map(line => line.trim()).join(" "));
  const groups = [
    ["Inherits from", node.parents.map(edge => [edge.source]), "inherits"],
    ["Inherited by", node.children.map(edge => [edge.target]), "inherits"],
    ["Uses", node.uses.map(edge => [edge.source, edge.where]), "uses"],
    ["Used by", node.usedBy.map(edge => [edge.target, edge.where]), "uses"]
  ];
  for (const [title, items, type] of groups) {
    const box = section(title, items.length, type);
    for (const [other, where] of items.sort((a, b) => byName(a[0], b[0]))) link(box, other, where);
  }
  const fields = section("Fields", node.fields.length);
  if (fields) {
    const list = add(fields, "div", "info-code");
    for (const field of node.fields) add(list, "code", "", field);
  }
  const methods = section("Methods", node.methods.length);
  if (methods) {
    const list = add(methods, "div", "info-code");
    for (const method of node.methods) add(list, "code", method.abstract ? "abstract" : "", method.name);
  }
  panel.scrollTop = 0;
}

/* Controls */

function renderChips() {
  chips.replaceChildren();
  for (const family of state.families) {
    const chip = add(chips, "button", `graph-chip${state.hidden.has(family) ? " off" : ""}`);
    chip.type = "button";
    add(chip, "i", "dot").style.setProperty("--c", color(family));
    add(chip, "span", "", family);
    add(chip, "small", "", String(state.nodes.filter(node => node.family === family).length));
    chip.addEventListener("click", () => {
      if (state.hidden.has(family)) state.hidden.delete(family);
      else state.hidden.add(family);
      renderChips();
      overview();
    });
  }
}

async function start() {
  summary.textContent = "Loading…";
  await load();
  build();
  renderChips();
  layoutOverview();
  for (const node of state.nodes) {
    node.x = node.tx;
    node.y = node.ty;
  }
  drawBlocks();
  refresh();
  fit(false);
}

function close() {
  document.body.classList.remove("graph-open");
  toggle.classList.remove("active");
}

function open() {
  if (document.body.classList.contains("graph-open")) return close();
  document.body.classList.add("graph-open");
  toggle.classList.add("active");
  if (!state.loading) {
    state.loading = start().catch(error => {
      state.loading = null;
      summary.textContent = `Could not load the graph (${error.message}). Run python scripts/graph.py and try again.`;
    });
  }
}

toggle.addEventListener("click", open);
document.getElementById("new").addEventListener("click", close);
document.getElementById("toggle").addEventListener("click", () => {
  if (!document.body.classList.contains("graph-open")) return;
  close();
  document.body.classList.remove("trace-hidden");
});
document.getElementById("graph-fit").addEventListener("click", () => fit());
document.getElementById("graph-back").addEventListener("click", back);
document.getElementById("graph-overview").addEventListener("click", overview);
allUses.addEventListener("change", refresh);
search.addEventListener("input", refresh);
search.addEventListener("keydown", event => {
  const query = search.value.trim().toLowerCase();
  if (event.key !== "Enter" || !query) return;
  const node = state.nodes.filter(other => other.name.toLowerCase().includes(query)).sort(byName)[0];
  if (node) enter(node);
});

document.addEventListener("keydown", event => {
  if (event.key !== "Escape" || !document.body.classList.contains("graph-open")) return;
  if (state.mode === "focus") back();
  else if (search.value) {
    search.value = "";
    refresh();
  } else close();
});

window.addEventListener("resize", () => {
  if (!document.body.classList.contains("graph-open") || !viewport) return;
  if (state.mode === "overview") overview();
  else fit();
});

svg.addEventListener("wheel", event => {
  event.preventDefault();
  viewing++;
  const rect = svg.getBoundingClientRect();
  const k = Math.max(0.15, Math.min(4, state.view.k * Math.exp(-event.deltaY * 0.0015)));
  const x = event.clientX - rect.left;
  const y = event.clientY - rect.top;
  state.view.x = x - (x - state.view.x) * k / state.view.k;
  state.view.y = y - (y - state.view.y) * k / state.view.k;
  state.view.k = k;
  apply();
}, {passive: false});

svg.addEventListener("pointerdown", event => {
  const element = event.target.closest(".node");
  svg.setPointerCapture(event.pointerId);
  viewing++;
  pan = {
    node: element ? state.byId.get(element.dataset.id) : null,
    x: event.clientX,
    y: event.clientY,
    view: {...state.view},
    moved: false
  };
});

svg.addEventListener("pointermove", event => {
  if (!pan) {
    const id = event.target.closest(".node")?.dataset.id ?? null;
    if (id !== state.hovered) {
      state.hovered = id;
      refresh();
    }
    return;
  }
  const dx = event.clientX - pan.x;
  const dy = event.clientY - pan.y;
  if (!pan.moved && Math.hypot(dx, dy) < 4) return;
  pan.moved = true;
  svg.classList.add("panning");
  state.view.x = pan.view.x + dx;
  state.view.y = pan.view.y + dy;
  apply();
});

svg.addEventListener("pointerup", () => {
  if (pan && !pan.moved && pan.node) enter(pan.node);
  pan = null;
  svg.classList.remove("panning");
});

svg.addEventListener("pointerleave", () => {
  if (pan || !state.hovered) return;
  state.hovered = null;
  refresh();
});
