import { api, h, field, errorBox, notice, pathText, prose } from "../ui.js";

const EXTRA_NAMES = {
  mech: "Mechanistic tools [mech]", analysis: "Statistics [analysis]", tokens: "Tokenizers [tokens]", keyring: "OS keyring for API keys",
};

export async function render(main) {
  main.append(h("h1", {}, "Settings"));
  const [resp, status] = await Promise.all([api("/api/settings"), api("/api/status")]);
  const s = resp.settings;
  const prices = h("input", { type: "text", value: s.prices_file ?? "", placeholder: "/path/to/prices.yaml", spellcheck: "false" });
  const cap = h("input", { type: "number", min: 0.01, step: 0.01, value: s.default_cost_cap ?? "" });
  const epochs = h("input", { type: "number", min: 1, max: 100, value: s.default_epochs ?? "" });
  const outTokens = h("input", { type: "number", min: 1, value: s.assumed_output_tokens });
  const msg = h("div", { "aria-live": "polite" });
  const save = h("button", { type: "button", class: "primary" }, "Save settings");
  save.addEventListener("click", async () => {
    msg.replaceChildren();
    try {
      await api("/api/settings", { method: "PUT", body: {
        prices_file: prices.value.trim() || null,
        default_cost_cap: cap.value ? Number(cap.value) : null,
        default_epochs: epochs.value ? Number(epochs.value) : null,
        assumed_output_tokens: Number(outTokens.value || 256),
      } });
      msg.append(notice("ok", "Saved."));
    } catch (error) { msg.append(errorBox(error)); }
  });
  main.append(h("section", { class: "panel", "aria-labelledby": "runs-h" }, h("h2", { id: "runs-h" }, "Runs and costs"),
    field("Prices file", prices, "Inspect's model cost config (YAML or JSON, US dollars per million tokens); used for estimates and to enforce cost caps").wrap,
    field("Default cost cap (US dollars)", cap, "filled in for paid models").wrap,
    field("Default epochs", epochs, "empty: the scenario's own, else 2").wrap,
    field("Output tokens assumed per call", outTokens, "for the rough cost estimate").wrap,
    h("div", { class: "row", style: "margin-top: 0.8rem" }, save), msg,
    h("p", { class: "small muted" }, `Stored in ${resp.path}. API keys are never stored here (Models screen).`)));
  main.append(h("section", { class: "panel", "aria-labelledby": "where-h" }, h("h2", { id: "where-h" }, "Folders and extras"),
    h("dl", { class: "kv" },
      h("dt", {}, "Workspace"), h("dd", { class: "id" }, pathText(status.workspace)),
      h("dt", {}, "Scenario files"), h("dd", { class: "id" }, pathText(status.scenarios_dir)),
      h("dt", {}, "Runs"), h("dd", { class: "id" }, pathText(status.runs_root)),
      ...Object.entries(status.extras).flatMap(([k, v]) => [h("dt", {}, EXTRA_NAMES[k] ?? k), h("dd", {}, v ? "ready" : k === "keyring" ? "no usable OS keyring: set API keys as environment variables" : "not installed")])),
    h("p", { class: "small muted" }, prose("Change the folders by restarting with `aim studio --workspace DIR --runs-dir DIR`. The colour theme is the button at the bottom of the menu."))));
}
