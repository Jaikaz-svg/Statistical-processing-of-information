# Практическая работа №1. Статистическое исследование данных
# Данные: Всемирный банк, ожидаемая продолжительность жизни при рождении
# https://data.worldbank.org/indicator/SP.DYN.LE00.IN

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
from scipy import stats

year = '2024'

# ---------- 1. Загрузка и подготовка данных ----------
path = os.path.dirname(os.path.abspath(__file__)) + '/'
data = pd.read_csv(path + 'API_SP.DYN.LE00.IN_DS2_en_csv_v2_70864.csv', skiprows=4)
meta = pd.read_csv(path + 'Metadata_Country_API_SP.DYN.LE00.IN_DS2_en_csv_v2_70864.csv')

print('Строк в исходном файле:', len(data))
print(data[['Country Name', 'Country Code', '1990', year]].head())
print(data[['Country Name', 'Country Code', '1990', year]].tail())

# добавляем регион и группу дохода; у агрегатов (World, Euro area и т.п.) региона нет
df = data.merge(meta[['Country Code', 'Region', 'IncomeGroup']], on='Country Code')
df = df[df['Region'].notna()]
df = df.dropna(subset=[year])
df.to_csv('prepared_data.csv', index=False)

x = df[year].values
n = len(x)
print('Стран в выборке:', n)
print(df[['Country Name', 'Country Code', 'Region', 'IncomeGroup', year]].head())
print(df[['Country Name', 'Country Code', 'Region', 'IncomeGroup', year]].tail())
print('Пять стран с наибольшим значением:')
print(df.nlargest(5, year)[['Country Name', year]])
print('Пять стран с наименьшим значением:')
print(df.nsmallest(5, year)[['Country Name', year]])

# ---------- 2. Числовые характеристики ----------
mean = x.mean()
median = np.median(x)
var = x.var(ddof=1)          # исправленная дисперсия
std = x.std(ddof=1)
se = std / np.sqrt(n)        # стандартная ошибка среднего
q1 = np.percentile(x, 25)
q3 = np.percentile(x, 75)
iqr = q3 - q1
cv = std / mean * 100        # коэффициент вариации, %

# мода: максимум ядерной оценки плотности
kde = stats.gaussian_kde(x)
grid = np.linspace(x.min(), x.max(), 2000)
mode = grid[kde(grid).argmax()]

print('Среднее', mean)
print('Медиана', median)
print('Мода', mode)
print('Дисперсия', var)
print('Ст. отклонение', std)
print('Ст. ошибка среднего', se)
print('Минимум', x.min(), 'Максимум', x.max(), 'Размах', x.max() - x.min())
print('Q1', q1, 'Q3', q3, 'IQR', iqr)
print('Коэффициент вариации, %', cv)
print('Асимметрия', stats.skew(x))
print('Эксцесс', stats.kurtosis(x))
print('Усечённое среднее 10%', stats.trim_mean(x, 0.1))
print('MAD', stats.median_abs_deviation(x))
print('P10 и P90', np.percentile(x, 10), np.percentile(x, 90))
print('Стран ниже среднего:', (x < mean).sum())

# выбросы по правилу 1,5*IQR
low = q1 - 1.5 * iqr
high = q3 + 1.5 * iqr
print('Границы выбросов:', low, high)
print('Выбросы:')
print(df[(df[year] < low) | (df[year] > high)][['Country Name', year]])

# ---------- 3. Гистограмма и проверка нормальности (хи-квадрат) ----------
k = int(np.ceil(1 + 3.322 * np.log10(n)))      # число интервалов по формуле Стёрджеса
edges = np.linspace(x.min(), x.max(), k + 1)
edges[0] = edges[0] - 1e-9                     # чтобы минимум попал в первый интервал
h = (x.max() - x.min()) / k
print('Число интервалов k =', k, ', ширина h =', h)

freq, _ = np.histogram(x, bins=edges)
print('Частоты по интервалам:', freq, 'Накопленные:', freq.cumsum())

# теоретические вероятности для нормального закона N(среднее; std)
cdf = stats.norm.cdf(edges, mean, std)
p = np.diff(cdf)
p[0] = cdf[1]            # первый интервал от -бесконечности
p[-1] = 1 - cdf[-2]      # последний интервал до +бесконечности
expected = n * p
print('Ожидаемые частоты:', expected)

# в первом интервале ожидаемая частота меньше 5, поэтому объединяем два первых интервала
obs = np.concatenate([[freq[0] + freq[1]], freq[2:]])
exp = np.concatenate([[expected[0] + expected[1]], expected[2:]])

chi2 = ((obs - exp) ** 2 / exp).sum()
df_chi = len(obs) - 1 - 2          # k - 1 - число оценённых параметров (2)
crit = stats.chi2.ppf(0.95, df_chi)
p_value = stats.chi2.sf(chi2, df_chi)
print('Наблюдаемые:', obs)
print('Ожидаемые:', exp)
print('Хи-квадрат =', chi2, ', критическое =', crit, ', степеней свободы =', df_chi, ', p =', p_value)

# дополнительные проверки нормальности
print('Шапиро–Уилка:', stats.shapiro(x))
print('Д’Агостино:', stats.normaltest(x))

# ---------- 4. Доверительные интервалы ----------
for gamma in [0.95, 0.99]:
    a = 1 - gamma
    t_q = stats.t.ppf(1 - a / 2, n - 1)
    mean_ci = (mean - t_q * std / np.sqrt(n), mean + t_q * std / np.sqrt(n))
    var_ci = ((n - 1) * var / stats.chi2.ppf(1 - a / 2, n - 1),
              (n - 1) * var / stats.chi2.ppf(a / 2, n - 1))
    std_ci = (np.sqrt(var_ci[0]), np.sqrt(var_ci[1]))
    print('Уровень', gamma, '| квантиль t =', t_q)
    print('  среднее:', mean_ci)
    print('  дисперсия:', var_ci)
    print('  ст. отклонение:', std_ci)

# медиана: бутстреп (10000 выборок с возвращением)
rng = np.random.default_rng(42)
medians = []
for i in range(10000):
    sample = rng.choice(x, n)
    medians.append(np.median(sample))
print('Медиана, 95% интервал (бутстреп):', np.percentile(medians, [2.5, 97.5]))

# доля стран с продолжительностью жизни больше 80 лет
p80 = (x > 80).mean()
z = stats.norm.ppf(0.975)
err = np.sqrt(p80 * (1 - p80) / n)
print('Доля > 80 лет:', p80, ', стран:', (x > 80).sum(), ', интервал:', (p80 - z * err, p80 + z * err))

# ---------- 5. Сравнение групп ----------
print(df.groupby('Region')[year].agg(['count', 'mean', 'median', 'std', 'min', 'max']).round(2))
print(df.groupby('IncomeGroup')[year].agg(['count', 'mean', 'median', 'std', 'min', 'max']).round(2))

regions = df['Region'].unique()
groups = [df[df['Region'] == r][year] for r in regions]
print('ANOVA по регионам:', stats.f_oneway(*groups))
print('Краскел–Уоллис по регионам:', stats.kruskal(*groups))

incomes = ['Low income', 'Lower middle income', 'Upper middle income', 'High income']
groups_inc = [df[df['IncomeGroup'] == g][year] for g in incomes]
print('Краскел–Уоллис по группам дохода:', stats.kruskal(*groups_inc))

# доля межгрупповой дисперсии (eta^2)
ss_total = ((x - mean) ** 2).sum()
ss_reg = 0
for g in groups:
    ss_reg = ss_reg + len(g) * (g.mean() - mean) ** 2
ss_inc = 0
for g in groups_inc:
    ss_inc = ss_inc + len(g) * (g.mean() - mean) ** 2
print('eta^2 регионы:', ss_reg / ss_total, ' группы дохода:', ss_inc / ss_total)

# ---------- 6. Сравнение с 1990 годом ----------
pair = df.dropna(subset=['1990'])
a0 = pair['1990'].values
a1 = pair[year].values
diff = a1 - a0
m = len(pair)
print('Стран для сравнения:', m)
print('Среднее 1990 и 2024:', a0.mean(), a1.mean())
print('Медиана 1990 и 2024:', np.median(a0), np.median(a1))
print('Ст. отклонение 1990 и 2024:', a0.std(ddof=1), a1.std(ddof=1))
print('Коэффициент вариации 1990 и 2024:', a0.std(ddof=1) / a0.mean() * 100, a1.std(ddof=1) / a1.mean() * 100)
print('Асимметрия 1990 и 2024:', stats.skew(a0), stats.skew(a1))
print('Корреляция:', np.corrcoef(a0, a1)[0, 1])
print('Парный t-тест:', stats.ttest_rel(a1, a0))
print('Вилкоксон:', stats.wilcoxon(a1, a0))
t_q = stats.t.ppf(0.975, m - 1)
half = t_q * diff.std(ddof=1) / np.sqrt(m)
print('Средний прирост', diff.mean(), ', интервал:', (diff.mean() - half, diff.mean() + half))
print('Стран со снижением:', (diff < 0).sum())
pair = pair.assign(diff=diff)
print(pair.nsmallest(3, 'diff')[['Country Name', 'diff']])
print(pair.nlargest(3, 'diff')[['Country Name', 'diff']])

# ---------- 7. Графики ----------
# круговая диаграмма: группы дохода
counts = df['IncomeGroup'].value_counts()[['High income', 'Upper middle income', 'Lower middle income', 'Low income']]
plt.figure(figsize=(7, 5))
plt.pie(counts, autopct='%1.1f%%', startangle=90)
plt.legend(['Высокий доход', 'Доход выше среднего', 'Доход ниже среднего', 'Низкий доход'], title='Группа доходов', loc='center left', bbox_to_anchor=(1, 0.5))
plt.savefig('pie_income.png', dpi=200, bbox_inches='tight')
plt.show()

# столбчатая диаграмма: средняя продолжительность жизни по регионам
by_region = df.groupby('Region')[year].mean().sort_values(ascending=False)
plt.figure(figsize=(9, 5))
plt.bar(by_region.index, by_region.values, label='Средняя продолжительность жизни')
plt.axhline(mean, color='red', linestyle='--', label='Среднее по всем странам')
plt.xticks(rotation=30, ha='right')
plt.xlabel('Регион')
plt.ylabel('Лет')
plt.legend()
plt.savefig('bar_region.png', dpi=200, bbox_inches='tight')
plt.show()

# гистограмма частот
plt.figure(figsize=(8, 5))
plt.hist(x, bins=edges[:-1].tolist() + [x.max()], edgecolor='white', label='Число стран')
plt.xlabel('Ожидаемая продолжительность жизни при рождении, лет')
plt.ylabel('Число стран')
plt.legend()
plt.savefig('hist_freq.png', dpi=200, bbox_inches='tight')
plt.show()

# гистограмма плотности + нормальная кривая + ядерная оценка
xs = np.linspace(x.min() - 3, x.max() + 3, 500)
plt.figure(figsize=(8.5, 5))
plt.hist(x, bins=edges, density=True, alpha=0.6, edgecolor='white', label='Гистограмма (плотность)')
plt.plot(xs, stats.norm.pdf(xs, mean, std), color='red', label='Нормальная плотность')
plt.plot(xs, kde(xs), color='green', linestyle='--', label='Ядерная оценка плотности')
plt.xlabel('Ожидаемая продолжительность жизни, лет')
plt.ylabel('Плотность вероятности')
plt.legend()
plt.savefig('density.png', dpi=200, bbox_inches='tight')
plt.show()

# Q-Q график
plt.figure(figsize=(6, 5))
stats.probplot(x, dist='norm', plot=plt)
plt.title('Q–Q график')
plt.xlabel('Теоретические квантили')
plt.ylabel('Выборочные квантили, лет')
plt.savefig('qq.png', dpi=200, bbox_inches='tight')
plt.show()

# ящик с усами для всей выборки
plt.figure(figsize=(8.5, 3.6))
plt.boxplot(x, vert=False)
plt.xlabel('Ожидаемая продолжительность жизни, лет')
plt.savefig('box_all.png', dpi=200, bbox_inches='tight')
plt.show()

# ящик с усами и скрипичная диаграмма по группам дохода
plt.figure(figsize=(11, 5))
plt.subplot(1, 2, 1)
plt.boxplot(groups_inc, tick_labels=['Низкий', 'Ниже среднего', 'Выше среднего', 'Высокий'])
plt.title('Ящик с усами')
plt.xlabel('Группа доходов')
plt.ylabel('Лет')
plt.subplot(1, 2, 2)
plt.violinplot(groups_inc, showmedians=True)
plt.xticks([1, 2, 3, 4], ['Низкий', 'Ниже среднего', 'Выше среднего', 'Высокий'])
plt.title('Скрипичная диаграмма')
plt.xlabel('Группа доходов')
plt.savefig('box_violin.png', dpi=200, bbox_inches='tight')
plt.show()

# ящики по регионам
plt.figure(figsize=(9, 5.5))
plt.boxplot(groups, vert=False, tick_labels=regions)
plt.xlabel('Ожидаемая продолжительность жизни, лет')
plt.savefig('box_region.png', dpi=200, bbox_inches='tight')
plt.show()

# сравнение 1990 и 2024
plt.figure(figsize=(8.5, 5))
plt.hist([a0, a1], bins=np.arange(25, 90, 5), label=['1990 г.', '2024 г.'])
plt.xlabel('Ожидаемая продолжительность жизни, лет')
plt.ylabel('Число стран')
plt.legend()
plt.savefig('cmp.png', dpi=200, bbox_inches='tight')
plt.show()
