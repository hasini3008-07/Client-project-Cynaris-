/**
 * ShopSmart Retail ML — Global JS
 * Loads navbar model version badge and shared utilities.
 */

document.addEventListener("DOMContentLoaded", () => {
  loadNavBadge();
});

async function loadNavBadge() {
  try {
    const r = await fetch("/api/model/metadata?version=latest");
    if (!r.ok) return;
    const d = await r.json();
    const badge = document.getElementById("nav-version");
    if (badge && d.version) {
      badge.textContent = d.version + " · " + (d.model_name || "").replace(/_/g, " ");
    }
  } catch (e) {
    // Silently fail — not critical
  }
}

/** Shared formatting helpers */
function formatPct(val) {
  return val != null ? (val * 100).toFixed(2) + "%" : "—";
}
function formatDate(iso) {
  if (!iso) return "—";
  return new Date(iso).toLocaleString();
}
