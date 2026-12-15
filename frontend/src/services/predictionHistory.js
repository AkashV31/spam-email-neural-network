/**
 * predictionHistory.js
 * --------------------
 * Client-side history of predictions made in this browser, stored in
 * localStorage so the Dashboard displays real session statistics and recent
 * predictions without requiring a backend database.
 */

const KEY = "spamguard_prediction_history_v1";
const MAX_ENTRIES = 50;

export function getHistory() {
  try {
    const raw = localStorage.getItem(KEY);
    return raw ? JSON.parse(raw) : [];
  } catch {
    return [];
  }
}

export function addToHistory(entry) {
  const history = getHistory();
  const newEntry = {
    id: `${Date.now()}-${Math.random().toString(36).slice(2, 8)}`,
    timestamp: new Date().toISOString(),
    ...entry,
  };
  const updated = [newEntry, ...history].slice(0, MAX_ENTRIES);
  try {
    localStorage.setItem(KEY, JSON.stringify(updated));
  } catch {
    // localStorage may be unavailable (private browsing etc.) — fail silently
  }
  return updated;
}

export function clearHistory() {
  try {
    localStorage.removeItem(KEY);
  } catch {
    // ignore
  }
}

export function getStats() {
  const history = getHistory();
  const spamCount = history.filter((h) => h.label === "SPAM").length;
  const hamCount = history.filter((h) => h.label === "HAM").length;
  return {
    total: history.length,
    spamCount,
    hamCount,
  };
}
