(() => {
  let overlay = null;
  let retryTimer = null;
  let probing = false;
  let lost = false;
  let awaitingRuntime = null;
  let restartButton = null;
  const reasons = new Set();

  function setRestartLabel(button, text) {
    const label = button.querySelector?.('[data-restart-label]') || button;
    label.textContent = text;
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
    if (restartButton) {
      restartButton.disabled = false;
      setRestartLabel(restartButton, 'Restart iSpy');
      restartButton = null;
    }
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
      if (title && titleElement) titleElement.textContent = title;
      if (subtitle && subtitleElement) {
        const dotted = window.ispyDottedTextHTML?.(subtitle);
        if (dotted) subtitleElement.innerHTML = dotted;
        else subtitleElement.textContent = subtitle;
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
      document.querySelectorAll('.sidebar-bottom').forEach(element => {
        element.hidden = data.detected;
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

  // Direct, unsupervised restart path. Supervisor-managed processes use the
  // /api/supervisor/* controls in Settings instead.
  window.awaitISpyRestart = runtimeId => {
    awaitingRuntime = runtimeId;
    window.connLost('iSpy is restarting', 'This page reconnects automatically.', 'restart');
  };
  window.restartISpy = async button => {
    if (restartButton) return;
    restartButton = button;
    button.disabled = true;
    setRestartLabel(button, 'Restarting…');
    try {
      const response = await fetch('/api/restart', {
        method: 'POST', headers: {'Content-Type': 'application/json'}, body: '{}',
        signal: AbortSignal.timeout(5000),
      });
      const result = await response.json();
      if (!response.ok) throw new Error(result.error || 'Restart failed');
      window.awaitISpyRestart(result.runtime_id);
    } catch (error) {
      button.disabled = false;
      setRestartLabel(button, 'Restart iSpy');
      restartButton = null;
      showToast(error.message, 'error');
    }
  };
})();
