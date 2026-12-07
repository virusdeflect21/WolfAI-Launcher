"use strict";
const el = id => document.getElementById(id);
const token = location.hash.slice(1);
const inputs = ["folder", "ai", "seed", "episode", "floor", "difficulty", "pace", "model", "benchmark_count"];
let initialized = false;
let pending = null;
let state = null;
let closed = false;
let communicating = false;
function feedback(value, error = false) {
  el("feedback").textContent = value;
  el("feedback").classList.toggle("error", error);
}
function showMode() {
  const on = el("ai").checked;
  el("start").textContent = on ? "Watch WolfAI" : "Play manually";
  el("mode-description").textContent = on
    ? "Watch the selected model play from pixels."
    : "You control the game directly. No model is loaded.";
  el("pace").disabled = !initialized || !on || Boolean(state?.running || pending);
}
function lockState() {
  const busy = Boolean(state?.running || pending);
  for (const id of inputs) el(id).disabled = !initialized || busy;
  for (const id of ["browse", "start", "benchmark", "setup", "validate", "random"])
    el(id).disabled = !initialized || busy;
  el("stop").disabled = !state?.can_stop || Boolean(pending);
  el("quit").disabled = !initialized || Boolean(pending)
    || Boolean(state?.running && !state?.can_stop);
  if (busy) el("state-label").textContent = state?.running || "Working";
  showMode();
}
async function api(action, data) {
  const options = { headers: { "X-Wolf-Token": token }};
  if (data !== undefined) {
    options.method = "POST";
    options.headers["Content-Type"] = "application/json";
    options.body = JSON.stringify(data);
  }
  const response = await fetch("/api/" + action, options);
  if (!response.ok) {
    const payload = await response.json().catch(() => ({}));
    throw new Error(payload.error || "Cannot reach the local launcher. Reopen the URL printed by the executable.");
  }
  return response.json();
}
function apply(value) {
  state = value;
  if (!initialized) {
    for (const id of inputs) {
      if (id === "ai") el(id).checked = value.settings[id];
      else el(id).value = value.settings[id];
    }
    if (value.windows) el("platform").textContent =
      "This Windows launcher uses WSL2 and WSLg to open the game. Ubuntu 24.04 is recommended.";
    initialized = true;
  }
  const rendered = value.logs.join("\n") || "No sessions yet.";
  if (el("logs").textContent !== rendered) {
    el("logs").textContent = rendered;
    el("logs").scrollTop = el("logs").scrollHeight;
  }
  el("state").classList.remove("offline");
  el("state-label").textContent = value.running || "Ready";
  if (communicating && !pending && !el("feedback").classList.contains("error"))
    feedback(value.message);
  lockState();
}
async function poll() {
  if (closed || communicating) return;
  communicating = true;
  try { apply(await api("status")); }
  catch (error) {
    el("state").classList.add("offline");
    el("state-label").textContent = "Disconnected";
    if (!pending) feedback(error.message, true);
  } finally { communicating = false; }
}
function settings() {
  return {
    folder: el("folder").value.trim(), ai: el("ai").checked,
    seed: el("seed").value === "" ? 0 : Number(el("seed").value),
    episode: Number(el("episode").value), floor: Number(el("floor").value),
    difficulty: Number(el("difficulty").value), pace: el("pace").value,
    model: el("model").value.trim(), benchmark_count: Number(el("benchmark_count").value),
  };
}
async function act(name, data = {}) {
  if (pending) return;
  pending = name;
  feedback(name === "browse" ? "Choose a folder in the file picker…" : "Working…");
  lockState();
  try {
    const out = await api(name, data);
    if (name === "browse" && out.folder) {
      el("folder").value = out.folder;
      el("folder-status").textContent = "Folder selected. Use Check folder to validate it.";
      el("folder-status").classList.remove("error");
    }
    if (name === "validate") {
      el("folder-status").textContent = out.message;
      el("folder-status").classList.remove("error");
    } else if (out.settings) apply(out);
    if (name === "quit") {
      closed = true;
      initialized = false;
      state = null;
      el("state").classList.add("offline");
      el("state-label").textContent = "Closed";
      feedback("Launcher closed. You can close this tab.");
    } else feedback(out.message || "Ready.");
  } catch (e) {
    if (name === "validate") {
      el("folder-status").textContent = e.message;
      el("folder-status").classList.add("error");
    }
    feedback(e.message, true);
  } finally {
    pending = null;
    lockState();
  }
}
el("ai").addEventListener("change", showMode);
el("folder").addEventListener("input", () => { el("folder-status").textContent = "Check the folder after editing."; el("folder-status").classList.remove("error"); });
el("random").addEventListener("click", () => {
  el("seed").value = crypto.getRandomValues(new Uint32Array(1))[0] & 0x7fff_ffff;
});
el("browse").addEventListener("click", () => act("browse"));
el("validate").addEventListener("click", () => act("validate", settings()));
el("setup").addEventListener("click", () => act("setup"));
el("start").addEventListener("click", () => act("start", settings()));
el("benchmark").addEventListener("click", () => act("benchmark", settings()));
el("stop").addEventListener("click", () => act("stop"));
el("quit").addEventListener("click", () => act("quit"));
lockState();
if (!/^[a-f0-9]{32}$/.test(token)) feedback("Open the full launcher URL printed by the executable.", true);
else { poll(); setInterval(poll, 1100); }
