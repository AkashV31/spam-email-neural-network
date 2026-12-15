/**
 * api.js
 * ------
 * Thin wrapper around the Flask backend API. All network calls to the
 * ML backend go through this module so components stay clean.
 *
 * In development, Vite proxies "/api/*" to http://localhost:5000 (see
 * vite.config.js), so relative URLs work both in dev and once built.
 */

const BASE_URL = "/api";

async function handleResponse(res) {
  let data;
  try {
    data = await res.json();
  } catch {
    throw new Error(`Server returned an unreadable response (status ${res.status}).`);
  }
  if (!res.ok) {
    // Surface backend's structured error message or HTTP status fallback
    const err = new Error(
      data?.error || data?.message || `Request failed (status ${res.status}).`
    );
    err.status = res.status;
    throw err;
  }
  return data;
}

export async function checkHealth() {
  try {
    const res = await fetch(`${BASE_URL}/health`);
    return await handleResponse(res);
  } catch (err) {
    return { status: "unreachable", model_loaded: false, error: err.message };
  }
}

export async function predictEmail(subject, body) {
  const res = await fetch(`${BASE_URL}/predict`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ subject, body }),
  });
  return handleResponse(res);
}

export async function getMetrics() {
  const res = await fetch(`${BASE_URL}/metrics`);
  return handleResponse(res);
}

export async function getModelInfo() {
  const res = await fetch(`${BASE_URL}/model-info`);
  return handleResponse(res);
}
