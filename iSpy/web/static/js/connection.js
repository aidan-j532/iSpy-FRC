(() => {
  let overlay = null;
  let retryTimer = null;
  let probing = false;
  let lost = false;
  let awaitingRuntime = null;
  let controlPending = null;
  const reasons = new Set();

  const CONTROL_LABELS = {
    stop: 'Stop iSpy',
    restart: 'Restart iSpy',
  };
  const CONTROL_PENDING_LABELS = {
    stop: 'Stopping...',
    restart: 'Restarting...',
  };

  function titleCase(text) {
    return String(text || '')
      .replace(/\b([a-z])/g, function (letter) { return letter.toUpperCase(); })
      .replace(/\bUI\b/gi, 'UI')
      .replace(/\bISpy\b/g, 'iSpy');
  }

  function setControlLabel(button, text) {
    if (!button || typeof button.setAttribute !== 'function') return;
    button.setAttribute('aria-label', text);
    button.setAttribute('title', text);
  }

  function controlActionButtons() {
    return document.querySelectorAll('[data-ispy-control-action]');
  }

  // When the control stack is closed the Stop/Restart buttons are only hidden
  // visually (opacity). Keep them out of the keyboard tab order and the
  // accessibility tree while closed so keyboard users cannot land on invisible,
  // destructive controls.
  function setControlActionsVisible(visible) {
    const actions = document.getElementById('ispy-control-actions');
    const buttons = controlActionButtons();
    if (actions) {
      if (visible) {
        actions.removeAttribute('inert');
      } else {
        actions.setAttribute('inert', '');
      }
    }
    buttons.forEach(function (button) {
      if (visible) {
        button.removeAttribute('tabindex');
      } else {
        button.setAttribute('tabindex', '-1');
      }
    });
  }

  function resetControl() {
    controlPending = null;
    controlActionButtons().forEach(function (button) {
      button.disabled = false;
      const action = button.getAttribute('data-ispy-control-action');
      setControlLabel(button, CONTROL_LABELS[action] || action || '');
    });
    const control = document.getElementById('ispy-control');
    if (control) {
      control.classList.remove('open');
      setControlActionsVisible(false);
      const toggle = document.getElementById('ispy-control-toggle');
      if (toggle) toggle.setAttribute('aria-expanded', 'false');
    }
  }

  function closeControl() {
    const control = document.getElementById('ispy-control');
    if (!control) return;
    control.classList.remove('open');
    setControlActionsVisible(false);
    const toggle = document.getElementById('ispy-control-toggle');
    if (toggle) toggle.setAttribute('aria-expanded', 'false');
  }

  function clearConnection() {
    const recovered = lost;
    lost = false;
    reasons.clear();
    document.querySelectorAll('.conn-overlay').forEach(element => element.remove());
    overlay = null;
    document.body.classList.remove('connection-lost');
    clearTimeout(retryTimer);
    retryTimer = null;
    resetControl();
    if (recovered) {
      document.querySelectorAll('img').forEach(img => {
        const url = new URL(img.src, location.href);
        if (url.origin === location.origin && url.pathname.startsWith('/video/')) {
          url.searchParams.set('_reconnect', Date.now());
          img.src = url.href;
        }
      });
      window.dispatchEvent(new Event('ispy:reconnected'));
    }
  }

  function clearIfHealthy() {
    if (reasons.size === 0 && !awaitingRuntime) clearConnection();
  }

  function needsRuntimeProbe() {
    return awaitingRuntime !== null || reasons.has('generic');
  }

  async function probe() {
    if (probing || !needsRuntimeProbe()) return;
    probing = true;
    try {
      const response = await fetch('/api/runtime', {
        cache: 'no-store', signal: AbortSignal.timeout(2500),
      });
      if (!response.ok) throw new Error('Unavailable');
      const runtime = await response.json();
      if (!runtime.runtime_id || runtime.restarting || runtime.runtime_id === awaitingRuntime) return;
      if (awaitingRuntime) {
        awaitingRuntime = null;
        reasons.delete('restart');
      } else {
        reasons.delete('generic');
      }
      clearIfHealthy();
    } catch (_) {
      // A failed probe keeps the overlay visible and retries independently
      // of each page's SSE, polling, and video connection state.
    } finally {
      probing = false;
      if (needsRuntimeProbe()) retryTimer = setTimeout(probe, 1500);
    }
  }

  window.connLost = (title, subtitle, reason) => {
    reasons.add(reason || 'generic');
    lost = true;
    document.body.classList.add('connection-lost');
    if (!overlay) {
      overlay = document.createElement('div');
      overlay.className = 'conn-overlay';
      overlay.setAttribute('role', 'status');
      const template = document.getElementById?.('connection-overlay-template');
      overlay.innerHTML = template?.innerHTML || '<div class="conn-overlay-content"><div class="conn-overlay-title">Connection Lost</div><div class="conn-overlay-subtitle">Reconnecting…</div></div>';
      document.body.appendChild(overlay);
    }
    if (typeof overlay.querySelector === 'function') {
      const titleElement = overlay.querySelector('.conn-overlay-title');
      const subtitleElement = overlay.querySelector('.conn-overlay-subtitle');
      if (title && titleElement) titleElement.textContent = titleCase(title);
      if (subtitle && subtitleElement) {
        const subtitleText = titleCase(subtitle);
        const dotted = window.ispyDottedTextHTML?.(subtitleText);
        if (dotted) subtitleElement.innerHTML = dotted;
        else subtitleElement.textContent = subtitleText;
      }
    }
    overlay.classList.add('visible');
    if (needsRuntimeProbe() && !probing && !retryTimer) probe();
  };
  window.connOk = reason => {
    reasons.delete(reason || 'generic');
    clearIfHealthy();
  };
  window.connTracker = (threshold = 2) => {
    let failures = 0;
    return {
      fail() { if (++failures >= threshold) window.connLost(); },
      ok() { failures = 0; window.connOk(); },
    };
  };
  // Supervisor detection is shared by the sidebar (which only shows the
  // direct self-restart button when no supervisor manages this process) and
  // the Settings Supervisor tab.
  let supervisor = null;
  function applySupervisorDetection(data) {
    supervisor = data || null;
    window.ispySupervisorState = supervisor;
    if (data && typeof data.detected === 'boolean') {
      document.querySelectorAll('#ispy-control').forEach(function (element) {
        if (element && element.dataset) {
          element.dataset.supervised = data.detected ? 'true' : 'false';
        }
      });
    }
    if (data && typeof window.dispatchEvent === 'function') {
      if (typeof CustomEvent === 'function') {
        window.dispatchEvent(new CustomEvent('ispy:supervisor', {detail: data}));
      } else {
        window.dispatchEvent({type: 'ispy:supervisor', detail: data});
      }
    }
    return data || null;
  }
  window.ispySupervisorState = null;
  window.ispyApplySupervisor = applySupervisorDetection;
  window.ispyDetectSupervisor = async () => {
    const response = await fetch('/api/supervisor/detect', {
      cache: 'no-store', signal: AbortSignal.timeout(2500),
    });
    if (!response.ok) throw new Error('HTTP ' + response.status);
    const result = await response.json();
    return applySupervisorDetection(result);
  };

  // Called by the Settings update flow when the app restarts itself.
  window.awaitISpyRestart = runtimeId => {
    awaitingRuntime = runtimeId;
    window.connLost('iSpy is restarting', 'This page reconnects automatically.', 'restart');
  };

  // Circular control actions: the Stop/Restart buttons act. A supervised
  // process uses the supervisor control channel; an unsupervised one
  // uses the local web app routes.
  function isSupervised() {
    const state = window.ispySupervisorState;
    if (state && typeof state.detected === 'boolean') return state.detected;
    const control = document.getElementById('ispy-control');
    if (control) return control.dataset.supervised === 'true';
    return false;
  }

  async function controlAction(action) {
    if (controlPending) return;
    if (action !== 'stop' && action !== 'restart') return;
    if (typeof window.confirm === 'function' && !window.confirm(
      action === 'stop'
        ? 'Stop iSpy now? Vision, trackers and the device connection will stop until iSpy is started again.'
        : 'Restart iSpy now? Vision, trackers and the device connection will drop for a few seconds. Do not do this during operation.'
    )) return;
    const button = document.querySelector('[data-ispy-control-action="' + action + '"]');
    if (!button) return;
    controlPending = action;
    button.disabled = true;
    setControlLabel(button, CONTROL_PENDING_LABELS[action]);
    const url = isSupervised() ? '/api/supervisor/' + action : '/api/' + action;
    try {
      const response = await fetch(url, {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: '{}',
        signal: AbortSignal.timeout(5000),
      });
      let result = {};
      try { result = await response.json(); } catch (e) {}
      if (!response.ok || result.ok === false || result.success === false) {
        throw new Error(result.error || result.message || ('HTTP ' + response.status));
      }
      if (isSupervised()) {
        if (action === 'stop') {
          window.connLost('iSpy Is Stopping', 'The Web UI Will Return Shortly.', 'supervisor');
        } else {
          window.connLost('iSpy Is Restarting', 'This Page Reconnects Automatically.', 'supervisor');
        }
      } else if (action === 'restart') {
        awaitingRuntime = result.runtime_id || null;
        window.connLost('iSpy Is Restarting', 'This Page Reconnects Automatically.', 'restart');
      } else {
        window.connLost('iSpy Is Stopping', 'The Web UI Will Return Shortly.', 'generic');
      }
    } catch (error) {
      controlPending = null;
      button.disabled = false;
      setControlLabel(button, CONTROL_LABELS[action]);
      if (typeof window.showToast === 'function') {
        window.showToast(error.message || String(error), 'error');
      }
    }
  }
  window.ispyControlAction = controlAction;

  // Circular control wiring: the toggle opens/closes the Stop/Restart
  // stack; a click outside or Escape closes it.
  function initControl() {
    if (typeof document === 'undefined' || typeof document.getElementById !== 'function') return;
    const control = document.getElementById('ispy-control');
    if (!control) return;
    const toggle = document.getElementById('ispy-control-toggle');
    if (toggle) {
      toggle.addEventListener('click', function (event) {
        event.stopPropagation();
        const open = control.classList.toggle('open');
        toggle.setAttribute('aria-expanded', open ? 'true' : 'false');
        setControlActionsVisible(open);
      });
    }
    control.querySelectorAll('[data-ispy-control-action]').forEach(function (button) {
      if (typeof button.addEventListener !== 'function') return;
      button.addEventListener('click', function () {
        controlAction(button.getAttribute('data-ispy-control-action'));
      });
    });
    document.addEventListener('click', function (event) {
      if (typeof control.contains !== 'function' || !control.contains(event.target)) {
        closeControl();
      }
    });
    document.addEventListener('keydown', function (event) {
      if (event.key === 'Escape') closeControl();
    });
    // The stack renders closed by default; keep the actions out of the tab
    // order until the user opens it.
    setControlActionsVisible(false);
  }

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', initControl);
  } else {
    initControl();
  }
})();
