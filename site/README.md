# Medical Risk Pool Lab — Static Website & Monte Carlo Simulator

Zero-dependency static web application combining the full actuarial article (*Solvency Pricing and Catastrophic Reinsurance in Mutual Medical Risk Pools*) with an interactive analytical and compound-Poisson Monte Carlo simulation dashboard.

## Files

- `index.html` — Interactive parameter control dashboard, live KPI cards, 4 visual analytics panels, full typeset article, worked examples with one-click simulator presets, and verified 12-item academic bibliography.
- `styles.css` — Responsive dashboard and publication-grade article stylesheet.
- `simulation.js` — Client-side analytical pricing rules (Central Limit Theorem, Cornish–Fisher skewness + discrete Poisson jump quantile, Cramér–Lundberg reserve diffusion, and Cantelli distribution-free bounds) plus a fast shifted-Gamma + compound-Poisson multi-year Monte Carlo engine tracking both accrual solvency and pay-and-reimburse cash liquidity.

## Local Preview

Open `index.html` directly in any modern browser, or serve the static directory over local HTTP:

```bash
python3 -m http.server 8080 --directory /home/dberns/Projects/obra_social/site
```

Then visit `http://localhost:8080`.
