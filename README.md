# Digital Financial Inclusion in Sub-Saharan Africa (2011–2024)

Reproducible analysis for the paper **"Digital Financial Inclusion in Sub-Saharan
Africa: Measuring the Gaps and Their Cross-Country Correlates, 2011–2024"**
(S. O. Yusuff and A. K. Adedeji).

## Data
All data are public and pulled directly from the World Bank API:
- **Global Findex database** — account ownership and demographic breakdowns
- **World Development Indicators** — internet use, mobile subscriptions, GDP per
  capita (PPP), urbanization

Accessed **14 December 2026**.

## Reproduce

```bash
pip install -r requirements.txt
python findex_analysis.py
```

This pulls the data, prints every statistic in the paper (Tables 1–3,
convergence, bivariate correlations, cross-sectional OLS, and the country
fixed-effects model), and writes the three figures
(`fig1_growth.png`, `fig2_gaps.png`, `fig3_connectivity.png`).

## Files
- `findex_analysis.py` — pulls the data and reproduces every statistic and figure
- `requirements.txt` — Python dependencies

## License
MIT — see `LICENSE`.
