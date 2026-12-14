"""
Reproducible analysis for:
  "Digital Financial Inclusion in Sub-Saharan Africa:
   Measuring the Gaps and Their Cross-Country Correlates, 2011-2024"

Data: World Bank Global Findex + World Development Indicators, via the World Bank API.
Requires: wbgapi, pandas, numpy, statsmodels, scipy, matplotlib
    pip install wbgapi pandas numpy statsmodels scipy matplotlib

Run:  python findex_analysis.py
Produces: fig1_growth.png, fig2_gaps.png, fig3_connectivity.png, and prints all statistics.
Accessed: 14 December 2026.
"""
import numpy as np, pandas as pd, wbgapi as wb
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor
from scipy import stats
import matplotlib.pyplot as plt

SSF = wb.region.members('SSF')                      # 48 Sub-Saharan Africa economies
WAVES = [2011, 2014, 2017, 2021, 2024]              # Findex survey waves (2022 off-cycle excluded)

# ---- 1. Account ownership + demographic breakdowns (Global Findex) ----
ACC = {'FX.OWN.TOTL.ZS':'all','FX.OWN.TOTL.FE.ZS':'female','FX.OWN.TOTL.MA.ZS':'male',
       'FX.OWN.TOTL.40.ZS':'poor40','FX.OWN.TOTL.60.ZS':'rich60',
       'FX.OWN.TOTL.PL.ZS':'prim_less','FX.OWN.TOTL.SO.ZS':'sec_more'}
raw = wb.data.DataFrame(list(ACC), economy=SSF, time=range(2011,2025),
                        labels=False, skipBlanks=False).reset_index()
long = raw.melt(id_vars=['economy','series'], var_name='yr', value_name='v')
long['year'] = long['yr'].str.replace('YR','').astype(int)
long['ind']  = long['series'].map(ACC)
long = long[long['year'].isin(WAVES) & long['ind'].notna()]
wide = long.pivot_table(index=['economy','year'], columns='ind', values='v').reset_index()

# ---- 2. Country covariates (World Development Indicators) ----
COV = {'IT.NET.USER.ZS':'internet_pct','IT.CEL.SETS.P2':'mobile_subs_100',
       'NY.GDP.PCAP.PP.KD':'gdp_pc_ppp','SP.URB.TOTL.IN.ZS':'urban_pct'}
cov = wb.data.DataFrame(list(COV), economy=SSF, time=range(2009,2025),
                        labels=False, skipBlanks=False).reset_index()
covl = cov.melt(id_vars=['economy','series'], var_name='yr', value_name='v')
covl['year'] = covl['yr'].str.replace('YR','').astype(int)
covl['cov']  = covl['series'].map(COV)
covl = covl.dropna(subset=['v']).sort_values(['economy','cov','year'])
cov_latest = covl.groupby(['economy','cov']).tail(1).pivot_table(index='economy', columns='cov', values='v')

# ---- 3. Latest wave per economy + gaps ----
latest = wide.sort_values(['economy','year']).dropna(subset=['all']).groupby('economy').tail(1).set_index('economy')
latest['gender_gap'] = latest['male']   - latest['female']     # men - women
latest['wealth_gap'] = latest['rich60'] - latest['poor40']     # richest 60% - poorest 40%
latest['edu_gap']    = latest['sec_more']- latest['prim_less'] # secondary+ - primary-
merged = latest.join(cov_latest, how='left')
merged['log_gdp'] = np.log(merged['gdp_pc_ppp'])

# ---- 4. Growth + convergence (RQ1) ----
print("TABLE 1  account ownership by wave")
for w in WAVES:
    s = wide[wide.year==w]['all'].dropna()
    print(f"  {w}: N={len(s)} median={s.median():.1f} IQR=[{s.quantile(.25):.1f},{s.quantile(.75):.1f}] CV={s.std()/s.mean():.3f}")
# balanced panel
bal = set(wide[(wide.year==2011)&wide['all'].notna()].economy) & set(wide[(wide.year==2024)&wide['all'].notna()].economy)
print(f"Balanced panel ({len(bal)} economies): "
      f"2011 median={wide[(wide.year==2011)&wide.economy.isin(bal)]['all'].median():.1f}, "
      f"2024 median={wide[(wide.year==2024)&wide.economy.isin(bal)]['all'].median():.1f}")
# beta-convergence
bc = (wide[wide.year==2011][['economy','all']].rename(columns={'all':'y0'})
      .merge(wide[wide.year==2024][['economy','all']].rename(columns={'all':'y1'}), on='economy').dropna())
bc['chg'] = bc['y1']-bc['y0']
r_bc = sm.OLS(bc['chg'], sm.add_constant(bc['y0'])).fit(cov_type='HC3')
print(f"Beta-convergence slope={r_bc.params['y0']:+.3f} p={r_bc.pvalues['y0']:.3f} n={len(bc)}")

# ---- 5. Gaps (RQ2) ----
print("\nGAPS (latest wave)")
for g in ['gender_gap','wealth_gap','edu_gap']:
    s = merged[g].dropna()
    print(f"  {g}: median={s.median():.1f} IQR=[{s.quantile(.25):.1f},{s.quantile(.75):.1f}] n={len(s)}")

# ---- 6. Cross-country correlates (RQ3) ----
preds = ['internet_pct','mobile_subs_100','log_gdp','urban_pct']
print("\nBIVARIATE (account vs covariate)")
for x in ['internet_pct','mobile_subs_100','gdp_pc_ppp','urban_pct']:
    dd = merged[['all',x]].dropna(); r,p = stats.pearsonr(dd['all'],dd[x])
    print(f"  {x}: r={r:+.2f} p={p:.4f} n={len(dd)}")

def zreg(y):
    dd = merged[[y]+preds].dropna()
    X = (dd[preds]-dd[preds].mean())/dd[preds].std()
    return sm.OLS(dd[y], sm.add_constant(X)).fit(cov_type='HC3'), dd

res, d2 = zreg('all')
Xv = sm.add_constant(d2[preds])
print("\nTABLE 2  account ownership ~ standardized covariates (HC3)")
print(f"  n={len(d2)} R2={res.rsquared:.3f} adjR2={res.rsquared_adj:.3f} F={res.fvalue:.2f} p={res.f_pvalue:.4f}")
ci = res.conf_int()
for i,k in enumerate(res.params.index):
    vif = variance_inflation_factor(Xv.values, preds.index(k)+1) if k in preds else np.nan
    print(f"  {k:16s} beta={res.params[k]:+6.2f} SE={res.bse[k]:.2f} p={res.pvalues[k]:.3f} "
          f"CI=[{ci.loc[k,0]:+.2f},{ci.loc[k,1]:+.2f}] VIF={vif:.2f}")
for g in ['gender_gap','wealth_gap','edu_gap']:
    r,_ = zreg(g); print(f"  {g}: R2={r.rsquared:.2f} n={int(r.nobs)}")

# ---- 6b. Country fixed-effects (within) panel model ----
covp = covl.pivot_table(index=['economy','year'], columns='cov', values='v').reset_index()
inc  = wide[wide.year.isin(WAVES)][['economy','year','all']].dropna()
pan  = inc.merge(covp, on=['economy','year'], how='left')
pan['log_gdp'] = np.log(pan['gdp_pc_ppp'])
pan  = pan.dropna(subset=['all']+preds).copy()
for c in preds: pan[c+'_z'] = (pan[c]-pan[c].mean())/pan[c].std()
G = pan.groupby('economy')
for c in ['all']+[p+'_z' for p in preds]: pan[c+'_w'] = pan[c]-G[c].transform('mean')
fe = sm.OLS(pan['all_w'], pan[[p+'_z_w' for p in preds]]).fit(cov_type='cluster', cov_kwds={'groups':pan['economy']})
wR2 = 1 - np.sum(fe.resid**2)/np.sum(pan['all_w']**2)
print(f"\nTABLE 3  country fixed-effects (within): obs={len(pan)} entities={pan.economy.nunique()} within-R2={wR2:.3f}")
for k in fe.params.index:
    print(f"  {k.replace('_z_w',''):16s} beta={fe.params[k]:+6.2f} clustSE={fe.bse[k]:.2f} p={fe.pvalues[k]:.3f}")

# ---- 7. Figures (plain matplotlib) ----
def fig1():
    med=[wide[wide.year==w]['all'].median() for w in WAVES]
    q1=[wide[wide.year==w]['all'].quantile(.25) for w in WAVES]
    q3=[wide[wide.year==w]['all'].quantile(.75) for w in WAVES]
    fig,ax=plt.subplots(figsize=(5.2,3.4))
    ax.fill_between(WAVES,q1,q3,color='#cfd8e3',alpha=.8,lw=0,label='middle 50% of economies')
    ax.plot(WAVES,med,'-o',color='#1b3b6f',lw=2.4,ms=5,label='regional median')
    for c,nm in {'KEN':'Kenya','ZAF':'South Africa','NGA':'Nigeria','ETH':'Ethiopia'}.items():
        sub=wide[(wide.economy==c)&wide.year.isin(WAVES)].dropna(subset=['all']).sort_values('year')
        ax.plot(sub.year,sub['all'],'-',color='#9aa0a6',lw=1); ax.text(sub.year.iloc[-1]+0.2,sub['all'].iloc[-1],nm,fontsize=8,va='center')
    ax.set_xticks(WAVES); ax.set_ylim(0,100); ax.set_xlim(2010.3,2028.5)
    ax.set_ylabel('Adults with an account (%)'); ax.set_xlabel('Global Findex wave')
    ax.set_title('Account ownership rose across Sub-Saharan Africa'); ax.legend(loc='upper left',fontsize=7)
    for s in ('top','right'): ax.spines[s].set_visible(False)
    fig.savefig('fig1_growth.png',dpi=400,bbox_inches='tight'); plt.close(fig)

def fig2():
    groups=['Gender\n(men - women)','Wealth\n(rich - poor)','Education\n(sec+ - prim-)']
    vals=[merged['gender_gap'].dropna(),merged['wealth_gap'].dropna(),merged['edu_gap'].dropna()]
    fig,ax=plt.subplots(figsize=(5.0,3.4))
    for i,v in enumerate(vals):
        x=np.random.default_rng(0).normal(i,0.06,len(v))
        ax.scatter(x,v,s=12,color='#6b7280',alpha=.6)
        ax.plot([i-0.25,i+0.25],[v.median()]*2,color='k',lw=2)
    ax.axhline(0,color='#c3c3c3',lw=.8); ax.set_xticks(range(3)); ax.set_xticklabels(groups,fontsize=8)
    ax.set_ylabel('Inclusion gap (percentage points)')
    ax.set_title('Education and wealth divide account ownership more than gender')
    for s in ('top','right'): ax.spines[s].set_visible(False)
    fig.savefig('fig2_gaps.png',dpi=400,bbox_inches='tight'); plt.close(fig)

def fig3():
    dd=merged[['internet_pct','all']].dropna(); r=dd['internet_pct'].corr(dd['all'])
    b,a=np.polyfit(dd['internet_pct'],dd['all'],1); xx=np.linspace(dd['internet_pct'].min(),dd['internet_pct'].max(),50)
    fig,ax=plt.subplots(figsize=(5.0,3.6))
    ax.scatter(dd['internet_pct'],dd['all'],s=24,color='#6b7280',alpha=.85,edgecolor='white',lw=.5)
    ax.plot(xx,a+b*xx,color='#1b3b6f',lw=2)
    ax.set_xlabel('Adults using the internet (%)'); ax.set_ylabel('Adults with an account (%)')
    ax.set_title('Account ownership is associated with internet use')
    ax.text(0.03,0.97,f'y = {a:.1f} + {b:.2f}x\nr = {r:.2f}, p < 0.001, n = {len(dd)}\nassociation only',
            transform=ax.transAxes,fontsize=7,va='top')
    ax.set_xlim(0,85); ax.set_ylim(0,100)
    for s in ('top','right'): ax.spines[s].set_visible(False)
    fig.savefig('fig3_connectivity.png',dpi=400,bbox_inches='tight'); plt.close(fig)

if __name__ == '__main__':
    fig1(); fig2(); fig3()
    print("\nFigures written: fig1_growth.png, fig2_gaps.png, fig3_connectivity.png")
