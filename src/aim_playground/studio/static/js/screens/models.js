import { api, h, append, field, bytes, errorBox, toast, clear, notice, stateTag, prose } from "../ui.js";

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

  const added = h("section", { class: "panel", "aria-labelledby": "add-h" });
  main.append(added);
  renderAdded(added, data);

  main.append(h("section", { class: "panel", "aria-labelledby": "mock-h" }, h("h2", { id: "mock-h" }, "Mock models (free, offline)"),
    h("p", { class: "small muted" }, "Rule-based stand-ins with a known answer. Use them to rehearse a scenario and to see that the checks catch each kind of leak (the leak code is in the catalogue)."),
    h("table", {}, h("thead", {}, h("tr", {}, ["Organism", "Leak", "Rule", ""].map((c) => h("th", { scope: "col" }, c)))),
      h("tbody", {}, data.organisms.map((o) => h("tr", {}, h("td", {}, h("code", {}, o.name)), h("td", {}, o.leak ?? "–"), h("td", {}, prose(o.rule)), h("td", {}, useLink(o.model, o.model_args))))))));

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
  append(clear(section), [h("h2", { id: "api-h" }, "API providers"),
    h("p", { class: "small muted" }, "Keys come from environment variables or this computer's keychain (OS keyring). The studio shows only whether a key is there; it never shows a key, and never writes one into run folders or logs."),
    data.keyring ? null : notice("warn", "No OS keyring is available here: set the environment variable before starting aim studio.")]);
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

// --- Add model: any Inspect model, its key held in the studio's memory only ---------------------

function priceText(p) {
  if (!p) return "–";
  return `in $${p.input} · out $${p.output} per 1M tokens`;
}

function priceCell(m) {
  return m.max_tokens ? `${priceText(m.prices)} · at most ${m.max_tokens} output tokens a call` : priceText(m.prices);
}

function keyText(m) {
  if (!m.paid) return stateTag("none", "no key needed");
  if (!m.key.present) return stateTag("warn", "no key yet");
  return stateTag("pass", m.key.ends_in ? `saved, ends in …${m.key.ends_in}` : `from ${m.key.source}`);
}

function renderAdded(section, data) {
  const kinds = Object.fromEntries(data.kinds.map((k) => [k.id, k]));
  const provider = h("select", {}, data.kinds.map((k) => h("option", { value: k.id }, k.label)));
  const service = h("input", { type: "text", spellcheck: "false", placeholder: "together" });
  const name = h("input", { type: "text", spellcheck: "false", autocomplete: "off" });
  const baseUrl = h("input", { type: "text", spellcheck: "false", placeholder: "https://api.example.com/v1" });
  const key = h("input", { type: "password", autocomplete: "new-password", spellcheck: "false", placeholder: "paste the key (kept in memory until Studio stops)" });
  const keyEnv = h("input", { type: "text", spellcheck: "false", placeholder: "e.g. MY_GATEWAY_KEY" });
  const providerEnv = h("input", { type: "text", spellcheck: "false", placeholder: "e.g. MYPROVIDER_API_KEY" });
  const price = (label) => h("input", { type: "number", min: 0, step: "any", "aria-label": label });
  const pIn = price("Input price"), pOut = price("Output price"), pWrite = price("Cache write price"), pRead = price("Cache read price");
  const maxTokens = h("input", { type: "number", min: 1, max: 1000000, step: 1, inputmode: "numeric", placeholder: "the provider's default" });
  const out = h("div", { "aria-live": "polite" });
  const f = {
    service: field("Service", service, "the gateway's short name; its key goes to SERVICE_API_KEY"),
    name: field("Model name", name),
    baseUrl: field("Base URL", baseUrl, "the gateway's OpenAI-compatible endpoint"),
    key: field("API key", key, "held in this Studio's memory only: never written to disk, run folders, logs or the page"),
    keyEnv: field("…or read the key from an environment variable", keyEnv, "a variable set before you started aim studio"),
    providerEnv: field("Variable the provider reads its key from", providerEnv),
  };
  const prices = h("fieldset", {}, h("legend", {}, "Prices (US dollars per million tokens)"),
    h("p", { class: "small muted" }, "Optional for models Inspect already knows; needed otherwise, so the cost cap can be enforced. Cache prices default to the input price."),
    h("div", { class: "price-grid" }, field("Input", pIn).wrap, field("Output", pOut).wrap, field("Cache write", pWrite).wrap, field("Cache read", pRead).wrap),
    field("Max tokens per call", maxTokens, "the most output tokens a call may ask for (aim run --max-tokens). A cost cap needs a bound for every call: set it when Inspect does not know the model's limit, as for most gateways").wrap);
  const sync = () => {
    const k = kinds[provider.value];
    f.name.wrap.querySelector(".hint").textContent = ` — ${k.hint}`;
    f.service.wrap.hidden = f.baseUrl.wrap.hidden = k.id !== "openai-api";
    f.key.wrap.hidden = f.keyEnv.wrap.hidden = prices.hidden = !k.paid;
    f.providerEnv.wrap.hidden = k.id !== "other";
    if (k.id === "aim") name.value = "mock";
  };
  f.name.wrap.querySelector("label").append(h("span", { class: "hint" }, ""));
  provider.addEventListener("change", sync);
  const add = h("button", { type: "button", class: "primary" }, "Add model");
  add.addEventListener("click", async () => {
    clear(out);
    const num = (el) => (el.value === "" ? undefined : Number(el.value));
    const body = { provider: provider.value, name: name.value.trim(), service: service.value.trim() || undefined,
      base_url: baseUrl.value.trim() || undefined, api_key: key.value || undefined, key_env: keyEnv.value.trim() || undefined,
      provider_env: providerEnv.value.trim() || undefined,
      prices: { input: num(pIn), output: num(pOut), input_cache_write: num(pWrite), input_cache_read: num(pRead) },
      max_tokens: num(maxTokens) };
    try {
      const res = await api("/api/models/added", { method: "POST", body });
      key.value = "";
      toast(res.kept?.length ? `Updated ${res.added.model}; kept its ${res.kept.join(" and ")}` : `Added ${res.added.model}`);
      renderAdded(section, { ...data, added: (await api("/api/models")).added });
    } catch (error) { key.value = ""; out.append(errorBox(error)); }
  });
  append(clear(section), [h("h2", { id: "add-h" }, "Your models"),
    h("p", { class: "small muted" }, "Add any model Inspect can run: a hosted API, an OpenAI-compatible gateway, a local model or another Inspect provider. Added models are offered on the Run screen and last until Studio stops. A key you give here is held in memory only: never written anywhere, never shown again."),
    data.added.length ? h("table", {}, h("thead", {}, h("tr", {}, ["Model", "Provider", "Key", "Prices", ""].map((c) => h("th", { scope: "col" }, c)))),
      h("tbody", {}, data.added.map((m) => h("tr", {},
        h("td", {}, h("code", {}, m.model), m.problem ? notice("warn", m.problem) : null),
        h("td", {}, kinds[m.provider]?.label ?? m.provider, m.base_url ? h("div", { class: "small muted path" }, m.base_url) : null),
        h("td", {}, keyText(m)), h("td", { class: "small" }, priceCell(m)),
        h("td", {}, h("div", { class: "row" }, useLink(m.model),
          h("button", { type: "button", class: "danger", onclick: async () => {
            await api(`/api/models/added?model=${encodeURIComponent(m.model)}`, { method: "DELETE" });
            renderAdded(section, { ...data, added: (await api("/api/models")).added });
          } }, "Remove"))))))) : h("p", {}, "No models added yet."),
    h("details", { open: !data.added.length }, h("summary", {}, h("strong", {}, "Add model")),
      h("div", { class: "split" },
        h("div", {}, field("Provider", provider).wrap, f.service.wrap, f.name.wrap, f.baseUrl.wrap, f.providerEnv.wrap),
        h("div", {}, f.key.wrap, f.keyEnv.wrap)),
      prices, h("div", { class: "row" }, add), out)]);
  sync();
}
