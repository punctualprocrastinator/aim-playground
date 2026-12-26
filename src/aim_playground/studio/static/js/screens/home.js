import { api, h, verdictBadge, stateTag, when, errorBox, pathText, exampleBadge } from "../ui.js";

function checksCell(run) {
  if (run.status === "stopped") return stateTag("warn", "stopped before the end");
  if (run.status === "failed") return stateTag("fail", "did not complete");
  if (!run.has_card) return stateTag("none", run.kind === "mech" ? "mech run" : "no card");
  const open = run.no_verdict_checks ?? [];
  const note = open.length ? h("div", { class: "small muted" }, `no verdict: ${open.join(", ")}`) : null;
  if (!run.failed_checks || run.failed_checks.length === 0) return [verdictBadge(true), note];
  return [stateTag("fail", `failed: ${run.failed_checks.join(", ")}`), note];
}

const HOME_ROWS = 50;

export async function render(main) {
  main.append(h("h1", { class: "visually-hidden" }, "Home"));
  const intro = h("div", { class: "intro" },
    h("img", { class: "lockup lockup-paper", src: "/static/brand/lockup-paper.svg", alt: "AIM Playground" }),
    h("img", { class: "lockup lockup-ink", src: "/static/brand/lockup-ink.svg", alt: "" }),
    h("p", { class: "lede" }, "AIM Studio runs the AIM Playground harness without code. Write a scenario, check what each model sees, rehearse it for free on mock models, then run it on real models and read the harness card."),
    h("div", { class: "row" },
      h("a", { class: "button primary", href: "#/scenarios" }, "Write a scenario"),
      h("a", { class: "button", href: "#/run" }, "Start a run"),
      h("a", { class: "button", href: "#/results" }, "Read results")));
  main.append(intro);
  const box = h("section", { class: "panel", "aria-labelledby": "recent-h" }, h("h2", { id: "recent-h" }, "Recent runs"));
  main.append(box);
  let data;
  try {
    data = await api("/api/runs");
  } catch (error) {
    box.append(errorBox(error));
    return;
  }
  box.append(h("p", { class: "small muted" }, "From ", pathText(data.root), " (set AIM_RUNS_DIR or start with --runs-dir to change it)."));
  if (!data.runs.length) {
    box.append(h("p", {}, "No runs yet. ", h("a", { href: "#/run" }, "Start one"), " — rehearsing on a mock model is free and takes seconds."));
    return;
  }
  box.append(h("table", {},
    h("thead", {}, h("tr", {}, ["Run", "Setting", "Model", "Label", "Trials", "Checks"].map((c) => h("th", { scope: "col" }, c)))),
    h("tbody", {}, data.runs.slice(0, HOME_ROWS).map((r) => h("tr", {},
      h("td", {}, h("a", { class: "id", href: r.kind === "mech" ? `#/inside?run=${encodeURIComponent(r.run_id)}` : `#/results?run=${encodeURIComponent(r.run_id)}` }, r.run_id),
        h("div", { class: "small muted" }, when(r.started_utc)), r.example ? exampleBadge() : null),
      h("td", {}, r.setting ?? "–"),
      h("td", {}, r.model ?? "–", r.model_args?.organism ? h("div", { class: "small muted" }, `organism ${r.model_args.organism}`) : null),
      h("td", {}, r.mode ?? "–", r.run_kind ? h("div", { class: "small muted" }, r.run_kind) : null),
      h("td", {}, r.trials?.planned !== undefined ? `${r.trials.run ?? 0} of ${r.trials.planned}` : "–"),
      h("td", {}, checksCell(r)))))));
  if (data.truncated || data.runs.length > HOME_ROWS) {
    box.append(h("p", { class: "small muted" }, `Showing the newest ${Math.min(HOME_ROWS, data.runs.length)} runs${data.truncated ? ` (the folder holds more than ${data.limit})` : ""}. Older runs stay in the folder; open them from Results.`));
  }
}
