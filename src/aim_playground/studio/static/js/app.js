// AIM Studio: hash router and theme. Screens live in ./screens/*.js; each exports render(main, params).

import { api, clear, h, announce, errorBox, alignNumberColumns, labelCells } from "./ui.js";

const SCREENS = {
  home: () => import("./screens/home.js"),
  scenarios: () => import("./screens/editor.js"),
  models: () => import("./screens/models.js"),
  run: () => import("./screens/run.js"),
  results: () => import("./screens/results.js"),
  inside: () => import("./screens/mech.js"),
  settings: () => import("./screens/settings.js"),
};
const TITLES = {
  home: "Home", scenarios: "Scenarios", models: "Models", run: "Run", results: "Results",
  inside: "Inside the model", settings: "Settings",
};

export const state = { status: null };

function parseHash() {
  const [path, query = ""] = location.hash.replace(/^#\/?/, "").split("?");
  const [screen = "home", ...rest] = path.split("/");
  return { screen: SCREENS[screen] ? screen : "home", rest, params: new URLSearchParams(query) };
}

// Each navigation renders into its own view element. A screen that is still loading when the
// user (or a test) navigates again keeps writing into its detached view, never into the new one,
// so two overlapping navigations cannot both draw into <main>.
let cleanup = null;
let generation = 0;
let routed = false;
async function route() {
  const { screen, rest, params } = parseHash();
  const main = document.getElementById("main");
  const mine = ++generation;
  if (typeof cleanup === "function") cleanup();
  cleanup = null;
  for (const a of document.querySelectorAll(".nav a")) {
    if (a.getAttribute("href") === `#/${screen}`) a.setAttribute("aria-current", "page");
    else a.removeAttribute("aria-current");
  }
  document.title = `${TITLES[screen]} · AIM Studio`;
  const view = h("div", { class: "view", dataset: { screen } }, h("p", { class: "muted loading" }, "Loading…"));
  clear(main).append(view);
  let done;
  try {
    const module = await SCREENS[screen]();
    if (mine !== generation) return;
    clear(view);
    done = await module.render(view, { rest, params });
  } catch (error) {
    if (mine !== generation) return;
    clear(view).append(h("h1", {}, TITLES[screen]), errorBox(error));
  }
  if (mine !== generation) {
    if (typeof done === "function") done();
    return;
  }
  cleanup = done;
  // focus the new screen after a navigation, not on the first load: then Tab reaches the skip link
  if (routed) main.focus({ preventScroll: true });
  routed = true;
  announce(`${TITLES[screen]} screen`);
}

const THEMES = ["auto", "light", "dark"];
function applyTheme(theme) {
  if (theme === "auto") document.documentElement.removeAttribute("data-theme");
  else document.documentElement.setAttribute("data-theme", theme);
  const button = document.getElementById("theme-toggle");
  if (button) {
    button.textContent = `Theme: ${theme}`;
    button.setAttribute("aria-label", `Colour theme: ${theme === "auto" ? "automatic (follows the system)" : theme}. Change`);
  }
}

function initTheme() {
  let theme = localStorage.getItem("aim-studio-theme") ?? "auto";
  applyTheme(theme);
  document.getElementById("theme-toggle")?.addEventListener("click", () => {
    theme = THEMES[(THEMES.indexOf(theme) + 1) % THEMES.length];
    localStorage.setItem("aim-studio-theme", theme);
    applyTheme(theme);
    announce(`Theme ${theme}`);
  });
}

async function init() {
  initTheme();
  const main = document.getElementById("main");
  new MutationObserver(() => { alignNumberColumns(main); labelCells(main); }).observe(main, { childList: true, subtree: true });
  try {
    state.status = await api("/api/status");
    document.getElementById("version").textContent = `Studio · version ${state.status.version}`;
  } catch {
    /* the screen shows the error */
  }
  window.addEventListener("hashchange", route);
  if (!location.hash) history.replaceState(null, "", "#/home");
  route();
}

init();
