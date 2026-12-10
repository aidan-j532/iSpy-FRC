(() => {
  let overlay = null;
  let retryTimer = null;
  let probing = false;
  let lost = false;
  let awaitingRuntime = null;
  let restartButton = null;

  function setRestartLabel(button, text) {
    const label = button.querySelector?.('[data-restart-label]') || button;
    label.textContent = text;
  }

  function clearConnection() {
    const recovered = lost;
    lost = false;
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

  async function probe() {
    if (probing || !lost) return;
    probing = true;
    try {
      const response = await fetch('/api/runtime', {
        cache: 'no-store', signal: AbortSignal.timeout(2500),
      });
      if (!response.ok) throw new Error('Unavailable');
      const runtime = await response.json();
      if (!runtime.runtime_id || runtime.restarting || runtime.runtime_id === awaitingRuntime) return;
      awaitingRuntime = null;
      clearConnection();
    } catch (_) {
      // A failed probe keeps the overlay visible and retries independently
      // of each page's SSE, polling, and video connection state.
    } finally {
      probing = false;
      if (lost) retryTimer = setTimeout(probe, 1500);
    }
  }

  window.connLost = () => {
    lost = true;
    document.body.classList.add('connection-lost');
    if (!overlay) {
      overlay = document.createElement('div');
      overlay.className = 'conn-overlay';
      overlay.setAttribute('role', 'status');
      overlay.innerHTML = '<div class="conn-overlay-content"><div class="conn-overlay-title">Connection Lost</div><div class="conn-overlay-subtitle">Reconnecting…</div></div>';
      document.body.appendChild(overlay);
    }
    overlay.classList.add('visible');
    if (!probing && !retryTimer) probe();
  };
  window.connOk = () => {
    if (!awaitingRuntime) clearConnection();
  };
  window.connTracker = (threshold = 2) => {
    let failures = 0;
    return {
      fail() { if (++failures >= threshold) window.connLost(); },
      ok() { failures = 0; window.connOk(); },
    };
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
      awaitingRuntime = result.runtime_id;
      window.connLost();
    } catch (error) {
      button.disabled = false;
      setRestartLabel(button, 'Restart iSpy');
      restartButton = null;
      showToast(error.message, 'error');
    }
  };
})();
