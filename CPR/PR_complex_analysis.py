import numpy as np
import pandas as pd
from scipy import stats
import matplotlib.pyplot as plt
import seaborn as sns

ALPHA = 0.05
df = pd.read_csv('software_metrics.csv')
print('Дані: %d модулів, %d стовпців\n' % df.shape)

print('--- 1. ОПИСОВА СТАТИСТИКА ТА ВИКИДИ ---')
desc = df[['loc', 'bugs_before']].agg(['mean', 'median', 'std', 'min', 'max']).round(2)
print(desc)
print('Асиметрія: loc = %.2f, bugs_before = %.2f' % (stats.skew(df['loc']), stats.skew(df['bugs_before'])))

Q1, Q3 = df['loc'].quantile([0.25, 0.75])
IQR = Q3 - Q1
low, high = Q1 - 1.5 * IQR, Q3 + 1.5 * IQR
out = df[(df['loc'] > high) | (df['loc'] < low)]
print(f'Q1 = {Q1}, Q3 = {Q3}, IQR = {IQR}, межі викидів: [{low}; {high}]')
print('Викиди за LOC:', out['module_id'].tolist(), '(LOC =', out['loc'].tolist(), ')')
z = (df['loc'] - df['loc'].mean()) / df['loc'].std()
print('Модулі з |z| > 2:', df.loc[z.abs() > 2, 'module_id'].tolist(),
      ' (M05: z = %.2f)' % z[df.module_id == 'M05'].iloc[0])

print('\n--- 2. КОРЕЛЯЦІЙНИЙ АНАЛІЗ ---')
rows = []
for col in ['cyclomatic_complexity', 'test_coverage', 'loc']:
    r, p = stats.pearsonr(df[col], df['bugs_before'])
    rs, ps = stats.spearmanr(df[col], df['bugs_before'])
    rows.append((col, r, p, rs, ps))
    print(f'{col:22s} Pearson r = {r:7.4f} (p = {p:.2e});  Spearman rho = {rs:7.4f} (p = {ps:.2e})')

def partial_corr(x, y, z):
    rx = x - np.polyval(np.polyfit(z, x, 1), z)
    ry = y - np.polyval(np.polyfit(z, y, 1), z)
    return stats.pearsonr(rx, ry)
print('\nМіж самими метриками: r(loc, complexity) = %.4f, r(complexity, coverage) = %.4f'
      % (df['loc'].corr(df['cyclomatic_complexity']), df['cyclomatic_complexity'].corr(df['test_coverage'])))
for col in ['cyclomatic_complexity', 'test_coverage']:
    r, p = partial_corr(df[col].values, df['bugs_before'].values, df['loc'].values)
    print(f'Частковий r({col}, bugs_before | loc) = {r:7.4f}  (p = {p:.1e})')
df['bugs_per_kloc'] = df['bugs_before'] / df['loc'] * 1000
r, p = stats.pearsonr(df['cyclomatic_complexity'], df['bugs_per_kloc'])
print(f'Щільність дефектів (багів/KLOC) vs складність: r = {r:.3f}, p = {p:.3f}')

print('\n--- 3. ПЕРЕВІРКА ГІПОТЕЗИ (CODE REVIEW) ---')
yes, no = df[df.code_review == 'Yes'], df[df.code_review == 'No']
print(f'n(Yes) = {len(yes)}, n(No) = {len(no)}')
print('bugs_after: медіана Yes = %.1f, No = %.1f; середнє Yes = %.2f, No = %.2f'
      % (yes.bugs_after.median(), no.bugs_after.median(), yes.bugs_after.mean(), no.bugs_after.mean()))
for name, col in [('bugs_after', 'bugs_after')]:
    print('Шапіро–Вілка p: Yes = %.3f, No = %.3f' % (stats.shapiro(yes[col])[1], stats.shapiro(no[col])[1]))
u, p_u = stats.mannwhitneyu(yes.bugs_after, no.bugs_after, alternative='two-sided')
t, p_t = stats.ttest_ind(yes.bugs_after, no.bugs_after, equal_var=False)
rb = 1 - 2 * u / (len(yes) * len(no))
print(f'Манна–Вітні: U = {u}, p = {p_u:.4f}; розмір ефекту (rank-biserial) = {abs(rb):.2f}')
print(f'Уелча (t-критерій): t = {t:.3f}, p = {p_t:.4f}')
print('Висновок (α = 0,05):',
      'Code Review значуще знижує кількість багів (Манн–Вітні).' if p_u < ALPHA
      else 'Значущої різниці не виявлено.')
print('Але t-критерій Уелча: ', 'значуща' if p_t < ALPHA else 'різниця НЕ значуща', '- результат чутливий до вибору критерію.')

df['reduction'] = df['bugs_before'] - df['bugs_after']
df['reduction_pct'] = df['reduction'] / df['bugs_before'] * 100
yes, no = df[df.code_review == 'Yes'], df[df.code_review == 'No']
print('\nБаги ДО релізу: середнє Yes = %.2f, No = %.2f' % (yes.bugs_before.mean(), no.bugs_before.mean()))
print('Зменшення, %%: середнє Yes = %.1f %%, No = %.1f %%' % (yes.reduction_pct.mean(), no.reduction_pct.mean()))
u2, p2 = stats.mannwhitneyu(yes.reduction_pct, no.reduction_pct, alternative='two-sided')
print(f'Манна–Вітні для відносного зменшення: U = {u2}, p = {p2:.5f}')
for lab, g in (('Yes', yes), ('No', no)):
    w, pw = stats.wilcoxon(g.bugs_before, g.bugs_after)
    print(f'Парний Вілкоксон before vs after ({lab}): W = {w}, p = {pw:.5f}')

print('\n--- 4. РЕГРЕСІЙНА МОДЕЛЬ (exec_time_ms ~ LOC) ---')
res = stats.linregress(df['loc'], df['exec_time_ms'])
n = len(df)
pred = res.intercept + res.slope * df['loc']
resid = df['exec_time_ms'] - pred
rmse = np.sqrt(np.sum(resid ** 2) / (n - 2))
tcrit = stats.t.ppf(0.975, n - 2)
print(f'exec_time_ms = {res.intercept:.2f} + {res.slope:.5f} * LOC')
print(f'R² = {res.rvalue**2:.4f}, RMSE = {rmse:.2f} мс, p(нахил) = {res.pvalue:.2e}')
print(f'95% ДІ нахилу: [{res.slope - tcrit*res.stderr:.5f}; {res.slope + tcrit*res.stderr:.5f}]')
print(f'Прогноз для LOC = 1000: {res.intercept + res.slope*1000:.1f} мс; +100 LOC = +{res.slope*100:.2f} мс')
print('Шапіро–Вілка для залишків: p = %.3f' % stats.shapiro(resid)[1])
mask = df.module_id != 'M16'
r2 = stats.linregress(df.loc[mask, 'loc'], df.loc[mask, 'exec_time_ms'])
print(f'Без викиду M16: R² = {r2.rvalue**2:.4f}, нахил = {r2.slope:.5f}')

sns.set_theme(style='whitegrid')
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle('Емпіричний аналіз метрик програмного забезпечення', fontsize=16, fontweight='bold')
sns.boxplot(data=df, x='code_review', y='bugs_after', hue='code_review', palette='Set2', legend=False, ax=axes[0, 0])
sns.stripplot(data=df, x='code_review', y='bugs_after', color='k', size=5, ax=axes[0, 0])
axes[0, 0].set_title('1. Розподіл багів після релізу (з Code Review та без)')
axes[0, 0].set_xlabel('Використання Code Review'); axes[0, 0].set_ylabel('Кількість багів (bugs_after)')
sns.regplot(data=df, x='loc', y='exec_time_ms', color='#2b5c8f', scatter_kws={'s': 60, 'alpha': .8}, ax=axes[0, 1])
axes[0, 1].set_title('2. Залежність часу виконання від розміру коду (LOC)')
axes[0, 1].set_xlabel('Рядки коду (LOC)'); axes[0, 1].set_ylabel('Час виконання (мс)')
sns.scatterplot(data=df, x='cyclomatic_complexity', y='bugs_before', hue='team', size='test_coverage',
                sizes=(50, 250), palette='viridis', ax=axes[1, 0])
axes[1, 0].set_title('3. Вплив складності та покриття тестами на баги')
axes[1, 0].set_xlabel('Цикломатична складність'); axes[1, 0].set_ylabel('Кількість багів до релізу')
axes[1, 0].legend(title='Команда / Покриття (%)', bbox_to_anchor=(1.02, 1), loc='upper left')
cols = ['loc', 'cyclomatic_complexity', 'test_coverage', 'bugs_before', 'bugs_after', 'exec_time_ms']
sns.heatmap(df[cols].corr(), annot=True, fmt='.2f', cmap='coolwarm', vmin=-1, vmax=1, ax=axes[1, 1])
axes[1, 1].set_title('4. Матриця кореляцій метрик ПЗ')
plt.tight_layout(rect=[0, 0, 1, 0.96])
plt.savefig('empirical_analysis_plots.png', dpi=200)
plt.show()

fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
for lab, g, c in (('Code Review: Yes', yes, '#2a9d8f'), ('Code Review: No', no, '#e76f51')):
    ax[0].scatter(g.bugs_before, g.bugs_after, s=60, label=lab, color=c)
mx = df.bugs_before.max()
ax[0].plot([0, mx], [0, mx], 'k--', lw=1, label='без змін (y = x)')
ax[0].set_xlabel('bugs_before'); ax[0].set_ylabel('bugs_after'); ax[0].set_title('Баги до та після впровадження'); ax[0].legend()
ax[1].scatter(pred, resid, color='#2b5c8f'); ax[1].axhline(0, color='k', lw=1)
for _, rw in df[df.module_id.isin(['M16', 'M05'])].iterrows():
    ax[1].annotate(rw.module_id, (pred[rw.name], resid[rw.name]))
ax[1].set_xlabel('Прогнозований час, мс'); ax[1].set_ylabel('Залишок, мс'); ax[1].set_title('Залишки регресії')
plt.tight_layout(); plt.savefig('extra_plots.png', dpi=200); plt.show()
