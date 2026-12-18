(() => {
  const check = document.getElementById('updates-check');
  const apply = document.getElementById('updates-apply');
  const ref = document.getElementById('update-ref');
  const message = document.getElementById('updates-message');
  const statusText = {
    idle: 'No update pending.', pending: 'Update ready. Restart pending.',
    activating: 'Installing update…', trial: 'Update installed. Checking startup…',
    applied: 'Update installed.', rolled_back: 'Using the previous version.',
  };
  function describe(state) {
    if (state.busy) return 'Downloading and validating…';
    if (state.message && !['pending', 'activating', 'trial', 'rolled_back'].includes(state.status)) return `Update failed. ${state.message}`;
    return [statusText[state.status] || 'Update status unavailable.', state.message].filter(Boolean).join(' ');
  }
  let candidate = null, watching = false, restartAwaited = false;
  function finishWatching() {watching = false; check.disabled = ref.disabled = false;}
  function awaitRestart(runtimeId) {
    if (!restartAwaited) {restartAwaited = true; window.awaitISpyRestart(runtimeId);}
  }
  async function json(url, body) {
    const response = await fetch(url, body === undefined ? {cache: 'no-store'} : {
      method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body),
    });
    const result = await response.json();
    if (!response.ok) throw Error(result.error || 'Update request failed');
    return result;
  }
  ref.oninput = () => {candidate = null; apply.disabled = true;};
  check.onclick = async () => {
    check.disabled = ref.disabled = true; apply.disabled = true; candidate = null;
    message.textContent = 'Checking for updates…';
    try {
      const choice = ref.value.trim();
      const result = await json('/api/updates/check', choice ? {ref: choice} : {});
      candidate = result.commit ? result : null;
      message.textContent = result.message || `Selected ${result.ref} (${result.commit.slice(0, 7)}).`;
      if (candidate && !result.apply_supported) message.textContent += ' Run ispy start to enable Apply.';
      apply.disabled = !candidate || !result.apply_supported;
    } catch (error) {message.textContent = error.message;}
    finally {check.disabled = ref.disabled = false;}
  };
  async function watch(runtimeId, deadline) {
    try {
      const state = await json('/api/updates/status');
      message.textContent = describe(state);
      if (state.message && !state.busy) {finishWatching(); return;}
      if (runtimeId && ['pending', 'activating', 'trial'].includes(state.status)) awaitRestart(runtimeId);
      if (!state.busy && ['applied', 'rolled_back'].includes(state.status)) {finishWatching(); return;}
      if (!state.busy && state.status === 'idle') {finishWatching(); return;}
    } catch (_) {
      message.textContent = 'Reconnecting…';
    }
    if (Date.now() > deadline) {finishWatching(); message.textContent = 'Update status unavailable. Check the supervisor before retrying.'; return;}
    setTimeout(() => watch(runtimeId, deadline), 1000);
  }
  apply.onclick = async () => {
    if (!candidate || watching) return;
    apply.disabled = check.disabled = ref.disabled = true;
    try {
      const runtime = await json('/api/runtime');
      await json('/api/updates/apply', {commit: candidate.commit});
      watching = true; restartAwaited = false;
      await watch(runtime.runtime_id, Date.now() + 180000);
    } catch (error) {message.textContent = error.message;}
    finally {if (!watching) check.disabled = ref.disabled = false;}
  };
  // Local status is safe to read; no release check or archive download on load.
  json('/api/updates/status').then(state => {
    if (state.status !== 'idle') message.textContent = describe(state);
    if (state.busy || ['pending', 'activating', 'trial'].includes(state.status)) {
      watching = true;
      check.disabled = apply.disabled = ref.disabled = true;
      watch(null, Date.now() + 180000);
    }
  }).catch(() => {});
})();
