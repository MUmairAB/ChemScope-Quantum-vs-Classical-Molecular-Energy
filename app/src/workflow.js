// Keeps the current step and the chosen saved settings.

const stages = ["Molecule", "Budget", "Compare", "Cost", "Reliability", "Summary"];
function selection(data, state) {
  const replicate = data.replicates.find(item => item.replicate === state.replicate);
  const setting = replicate?.settings[`S${state.draws}_k${state.cap}`];
  const geometry = setting?.geometries.find(item => item.instance_id === state.geometry);
  const group = geometry?.groups.find(item => item.method === state.method);
  if (!replicate || !setting || !geometry || !group) throw Error("This selection is not in the saved archive.");
  const preparation = replicate.preparation.find(item => item.instance_id === geometry.instance_id);
  if (!preparation) throw Error("Saved preparation details are missing.");
  return { replicate, setting, geometry, group, preparation };
}
function initialState(data) {
  const setting = data.replicates.find(item => item.replicate === data.defaults.replicate)
    .settings[`S${data.defaults.draws}_k${data.defaults.cap}`];
  const geometry = setting.geometries.find(item => item.spacing_angstrom === 1.8) || setting.geometries[0];
  return { ...data.defaults, geometry: geometry.instance_id, method: "circuit_optimized",
    stage: 0, visited: [0], mode: "guided", chart: "chart", reliability: "overview", failure: 0, openDetails: [] };
}
function transition(data, state, action) {
  let next = { ...state };
  if (action.type === "reset") return initialState(data);
  if (action.type === "select") {
    const choices = {
      replicate: data.choices.replicates, cap: data.choices.caps, draws: data.choices.draws,
      geometry: selection(data, state).setting.geometries.map(item => item.instance_id),
      method: data.methods.map(item => item.id), chart: ["chart", "table"],
      reliability: ["overview", "failures", "preparation"],
      failure: selection(data, state).replicate.failed_rows.map((_, index) => index),
    };
    if (!choices[action.name]?.includes(action.value)) throw Error("Only saved choices are available.");
    next[action.name] = action.value;
  } else if (["next", "back", "stage"].includes(action.type)) {
    const target = action.type === "next" ? state.stage + 1 : action.type === "back" ? state.stage - 1 : action.value;
    if (!Number.isInteger(target) || target < 0 || target >= stages.length) return state;
    if (action.type === "stage" && !state.visited.includes(target)) return state;
    next = { ...next, stage: target, mode: "guided", visited: [...new Set([...state.visited, target])].sort() };
  } else if (action.type === "mode") {
    if (!["guided", "evidence"].includes(action.value)) return state;
    next.mode = action.value;
  } else if (action.type === "inspect") {
    next = { ...next, stage: 4, mode: "guided", reliability: action.value === "preparation" ? "preparation" : "failures",
      visited: [...new Set([...state.visited, 4])].sort() };
  } else if (action.type === "detail") {
    next.openDetails = action.open ? [...new Set([...state.openDetails, action.id])] : state.openDetails.filter(id => id !== action.id);
  }
  selection(data, next);
  return next;
}

export { stages, initialState, transition, selection };
