// AIM Studio: hash router and theme. Screens live in ./screens/*.js; each exports render(main, params).

import { api, clear, h, announce, errorBox } from "./ui.js";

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

let cleanup = null;
async function route() {
  const { screen, rest, params } = parseHash();
  const main = document.getElementById("main");
  if (typeof cleanup === "function") cleanup();
  cleanup = null;
  for (const a of document.querySelectorAll(".nav a")) {
    if (a.getAttribute("href") === `#/${screen}`) a.setAttribute("aria-current", "page");
    else a.removeAttribute("aria-current");
  }
  document.title = `${TITLES[screen]} · AIM Studio`;
  clear(main).append(h("p", { class: "muted" }, "Loading…"));
  try {
    const module = await SCREENS[screen]();
    clear(main);
    cleanup = await module.render(main, { rest, params });
  } catch (error) {
    clear(main).append(h("h1", {}, TITLES[screen]), errorBox(error));
  }
  main.focus({ preventScroll: true });
  announce(`${TITLES[screen]} screen`);
}

const THEMES = ["auto", "light", "dark"];
function applyTheme(theme) {
  if (theme === "auto") document.documentElement.removeAttribute("data-theme");
  else document.documentElement.setAttribute("data-theme", theme);
  const button = document.getElementById("theme-toggle");
  if (button) button.textContent = `Theme: ${theme}`;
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
  try {
    state.status = await api("/api/status");
    document.getElementById("version").textContent = `Studio · version ${state.status.version}`;
  } catch {
    /* the screen shows the error */
  }
  window.addEventListener("hashchange", route);
  if (!location.hash) location.hash = "#/home";
  else route();
}

init();
