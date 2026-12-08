/* Fills every [data-gh-stars] with the repository's live star count (116K style); keeps "Star" if offline. */
(() => {
  const REPO = "SVJSimplify/Ecto-Inference-Engine";
  const KEY = "ecto-gh-stars";
  const fmt = (n) => n >= 1e6 ? (n / 1e6).toFixed(n < 1e7 ? 1 : 0).replace(/\.0$/, "") + "M"
    : n >= 1e3 ? (n / 1e3).toFixed(n < 1e4 ? 1 : 0).replace(/\.0$/, "") + "K" : String(n);
  const show = (n) => document.querySelectorAll("[data-gh-stars]").forEach((el) => {
    el.textContent = fmt(n);
    const a = el.closest("a");
    if (a) a.setAttribute("aria-label", `Star Ecto on GitHub, ${n.toLocaleString("en")} stars`);
  });
  try {
    const hit = JSON.parse(sessionStorage.getItem(KEY) || "null");
    if (hit && Date.now() - hit.t < 10 * 60 * 1000) { show(hit.n); return; }
  } catch (e) {}
  fetch(`https://api.github.com/repos/${REPO}`, { headers: { Accept: "application/vnd.github+json" } })
    .then((r) => (r.ok ? r.json() : null))
    .then((d) => {
      if (!d || typeof d.stargazers_count !== "number") return;
      show(d.stargazers_count);
      try { sessionStorage.setItem(KEY, JSON.stringify({ n: d.stargazers_count, t: Date.now() })); } catch (e) {}
    })
    .catch(() => {});
})();
