/* Shared browser helpers. Load before the page script. */
(() => {
  'use strict';

  async function read(response) {
    const data = await response.json().catch(() => ({detail: 'Invalid server response'}));
    if (!response.ok) {
      throw new Error(typeof data.detail === 'string' ? data.detail : JSON.stringify(data.detail));
    }
    return data;
  }

  function esc(value) {
    return String(value ?? '').replace(
      /[&<>"']/g,
      c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'}[c])
    );
  }

  function number(value, places = 4) {
    return Number.isFinite(Number(value)) ? Number(value).toFixed(places) : '—';
  }

  function apiClient(prefix) {
    return async function api(path, options = {}) {
      const r = await fetch(prefix + path, {cache: 'no-store', ...options});
      if (!r.ok) {
        let d;
        try { d = await r.json(); } catch { /* non-JSON error body */ }
        throw Error(d?.detail || 'HTTP ' + r.status);
      }
      return r.json();
    };
  }

  globalThis.AppCommon = {read, esc, number, apiClient};
})();
