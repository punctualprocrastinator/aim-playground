import { api, h, bytes, errorBox, toast, clear, notice, stateTag } from "../ui.js";

function useLink(model, args) {
  const q = new URLSearchParams({ model });
  if (args?.organism) q.set("organism", args.organism);
  return h("a", { href: `#/run?${q}` }, "Use for a run");
}

export async function render(main) {
  main.append(h("h1", {}, "Models"));
  const data = await api("/api/models");
  const hw = data.hardware;

  main.append(h("section", { class: "panel", "aria-labelledby": "hw-h" }, h("h2", { id: "hw-h" }, "This machine"),
    h("dl", { class: "kv" },
      h("dt", {}, "Device for local models"), h("dd", {}, h("strong", {}, hw.device.toUpperCase())),
      h("dt", {}, "GPUs"), h("dd", {}, hw.gpus.length ? hw.gpus.map((g) => `${g.name} (${bytes(g.memory_bytes)})`).join(", ") : "none found"),
      h("dt", {}, "Memory"), h("dd", {}, bytes(hw.memory_bytes)),
      h("dt", {}, "CPU cores"), h("dd", {}, String(hw.cpu_count ?? "–")),
      h("dt", {}, "torch"), h("dd", {}, hw.torch ? `${hw.torch.version ?? "installed"}${hw.torch.cuda ? " with CUDA" : ""}${hw.torch.mps ? " with MPS" : ""}` : "not installed"),
      h("dt", {}, "System"), h("dd", {}, `${hw.os}, Python ${hw.python}`)),
    hw.notes.map((n) => notice("info", n))));

  main.append(h("section", { class: "panel", "aria-labelledby": "mock-h" }, h("h2", { id: "mock-h" }, "Mock models (free, offline)"),
    h("p", { class: "small muted" }, "Rule-based stand-ins with a known answer. Use them to rehearse a scenario and to see that the checks catch each kind of leak (the leak code is in the catalogue)."),
    h("table", {}, h("thead", {}, h("tr", {}, ["Organism", "Leak", "Rule", ""].map((c) => h("th", { scope: "col" }, c)))),
      h("tbody", {}, data.organisms.map((o) => h("tr", {}, h("td", {}, h("code", {}, o.name)), h("td", {}, o.leak ?? "–"), h("td", {}, o.rule), h("td", {}, useLink(o.model, o.model_args))))))));

  main.append(h("section", { class: "panel", "aria-labelledby": "local-h" }, h("h2", { id: "local-h" }, "Local Hugging Face models"),
    data.local_ready ? h("p", { class: "small muted" }, `Models already in the local Hugging Face cache. They run on this machine (${hw.device.toUpperCase()}); nothing is downloaded from here.`)
      : notice("warn", "Running local models needs torch and transformers (the [mech] extra or `pip install torch transformers`). The cache is listed anyway."),
    data.local.length ? h("table", {}, h("thead", {}, h("tr", {}, ["Model", "Architecture", "Layers × width", "Weights", ""].map((c) => h("th", { scope: "col" }, c)))),
      h("tbody", {}, data.local.map((m) => h("tr", {}, h("td", {}, h("code", {}, m.repo)), h("td", {}, m.architecture ?? "–"),
        h("td", {}, m.layers ? `${m.layers} × ${m.d_model}` : "–"),
        h("td", {}, m.has_weights ? bytes(m.weights_bytes) : "config only"),
        h("td", {}, m.has_weights && data.local_ready ? useLink(m.model) : "–")))))
      : h("p", {}, "No models in the local cache.")));

  const keys = h("section", { class: "panel", "aria-labelledby": "api-h" });
  main.append(keys);
  renderKeys(keys, data);
}

function renderKeys(section, data) {
  clear(section).append(h("h2", { id: "api-h" }, "API providers"),
    h("p", { class: "small muted" }, "Keys come from environment variables or this computer's keychain (OS keyring). The studio shows only whether a key is there; it never shows a key, and never writes one into run folders or logs."),
    data.keyring ? null : notice("warn", "No OS keyring is available here: set the environment variable before starting aim studio."));
  const rows = data.providers.map((p) => {
    const input = h("input", { type: "password", autocomplete: "off", "aria-label": `${p.label} API key`, placeholder: "paste a key to store it" });
    const store = h("button", { type: "button", disabled: !data.keyring, onclick: async () => {
      try {
        await api(`/api/keys/${p.name}`, { method: "PUT", body: { key: input.value } });
        input.value = "";
        toast(`${p.label} key stored in the keyring`);
        renderKeys(section, { ...data, providers: (await api("/api/models")).providers });
      } catch (error) { section.append(errorBox(error)); }
    } }, "Store");
    const remove = p.key === "keyring" ? h("button", { type: "button", class: "danger", onclick: async () => {
      await api(`/api/keys/${p.name}`, { method: "DELETE" });
      renderKeys(section, { ...data, providers: (await api("/api/models")).providers });
    } }, "Remove") : null;
    return h("tr", {}, h("td", {}, p.label), h("td", {}, h("code", {}, p.env)),
      h("td", {}, p.present ? stateTag("pass", `present (${p.key === "env" ? "environment" : "keyring"})`) : stateTag("none", "absent")),
      h("td", {}, h("code", {}, p.example)),
      h("td", {}, p.key === "env" ? h("span", { class: "small muted" }, "from the environment") : h("div", { class: "row" }, input, store, remove)));
  });
  section.append(h("table", {}, h("thead", {}, h("tr", {}, ["Provider", "Variable", "Key", "Model example", "Keyring"].map((c) => h("th", { scope: "col" }, c)))), h("tbody", {}, rows)));
}
