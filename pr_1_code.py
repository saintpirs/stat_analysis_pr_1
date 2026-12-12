from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy import stats

BASE_DIR = Path(__file__).resolve().parent
CANDIDATE_SOURCES = [
    BASE_DIR / "life_expectancy_2023.csv",
    BASE_DIR / "raw_life_expectancy_2023.csv",
]
CLEAN_FILE = BASE_DIR / "cleaned_life_expectancy_2023.csv"
YEAR = 2023
ALPHA = 0.05

EXCLUDED_ENTITIES = {
    "Hong Kong", "French Polynesia", "Gibraltar", "Macao", "Faroe Islands",
    "Bermuda", "Puerto Rico", "Isle of Man", "United States Virgin Islands",
    "Cayman Islands", "Saint Martin (French part)", "Northern Mariana Islands",
    "New Caledonia", "British Virgin Islands", "Guam", "Curaçao",
    "Sint Maarten (Dutch part)", "Aruba", "Turks and Caicos Islands",
    "American Samoa", "Greenland", "Kosovo", "State of Palestine",
}


def fmt_ru(value: float, decimals: int = 2) -> str:
    return f"{value:.{decimals}f}".replace(".", ",")


def resolve_source_file() -> Path:
    for path in CANDIDATE_SOURCES:
        if path.exists():
            return path
    names = ", ".join(p.name for p in CANDIDATE_SOURCES)
    raise FileNotFoundError(f"Не найден исходный CSV-файл ({names}).")


def load_and_prepare_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    source_file = resolve_source_file()
    raw = pd.read_csv(source_file)
    required = {"country", "indicator_code", "year", "life_expectancy_years"}
    missing_columns = required.difference(raw.columns)
    if missing_columns:
        raise ValueError(f"В исходном CSV отсутствуют столбцы: {sorted(missing_columns)}")
    if raw.empty:
        raise ValueError("Исходный CSV не содержит строк.")
    if raw["country"].duplicated().any():
        duplicates = raw.loc[raw["country"].duplicated(), "country"].tolist()
        raise ValueError(f"В данных обнаружены дубликаты стран: {duplicates}")
    if raw["year"].nunique() != 1 or int(raw["year"].iloc[0]) != YEAR:
        raise ValueError(f"Все наблюдения должны относиться только к {YEAR} году.")
    if raw["indicator_code"].nunique() != 1 or raw["indicator_code"].iloc[0] != "SP.DYN.LE00.IN":
        raise ValueError("Обнаружен неожиданный код индикатора.")
    if raw["life_expectancy_years"].isna().any():
        raise ValueError("В исходном файле есть пропущенные значения показателя.")

    excluded = raw.loc[raw["country"].isin(EXCLUDED_ENTITIES)].copy().reset_index(drop=True)
    clean = raw.loc[~raw["country"].isin(EXCLUDED_ENTITIES)].copy()
    clean = clean.sort_values(
        ["life_expectancy_years", "country"], ascending=[False, True]
    ).reset_index(drop=True)
    if len(clean) != 193:
        raise ValueError(f"Ожидалось 193 государства после очистки, получено {len(clean)}.")
    clean.to_csv(CLEAN_FILE, index=False, encoding="utf-8-sig", float_format="%.1f")
    return raw, clean, excluded


def calculate_statistics(raw: pd.DataFrame, clean: pd.DataFrame, excluded: pd.DataFrame) -> dict:
    x = clean["life_expectancy_years"].to_numpy(dtype=float)
    x_sorted = np.sort(x)
    n = len(x)

    mean = float(np.mean(x))
    a1 = float(np.mean(x ** 1))
    a2 = float(np.mean(x ** 2))
    a3 = float(np.mean(x ** 3))
    a4 = float(np.mean(x ** 4))

    m1 = float(np.mean((x - mean) ** 1))
    m2 = float(np.mean((x - mean) ** 2))
    m3 = float(np.mean((x - mean) ** 3))
    m4 = float(np.mean((x - mean) ** 4))

    variance = m2
    std = float(np.sqrt(variance))
    cv = std / mean * 100.0
    skewness = float(m3 / (std ** 3))
    excess_kurtosis = float(m4 / (std ** 4) - 3.0)

    mode_counts = pd.Series(x).value_counts()
    mode = float(mode_counts.index[0])
    mode_frequency = int(mode_counts.iloc[0])

    minimum = float(x_sorted[0])
    maximum = float(x_sorted[-1])
    sample_range = float(maximum - minimum)

    if n % 2 == 1:
        median = float(x_sorted[n // 2])
    else:
        median = float(0.5 * (x_sorted[n // 2 - 1] + x_sorted[n // 2]))

    i_q = (n // 4) + 1 if (n % 4 != 0) else (n // 4)
    q1 = float(x_sorted[i_q - 1])
    q3 = float(x_sorted[n - i_q])
    iqr = float(q3 - q1)

    mad_median = float(np.mean(np.abs(x - median)))
    t_q = float(0.5 * (q1 + q3))
    t_r = float(0.5 * (minimum + maximum))

    k_semi = float(1.72 * (n ** (1.0 / 3.0)))
    k_sturges = float(1.0 + 3.3 * np.log10(n))
    k_hist = int(round(k_semi))
    h_hist = float(sample_range / k_hist)
    hist_edges = np.linspace(minimum, maximum, k_hist + 1)
    hist_counts, _ = np.histogram(x, bins=hist_edges)
    hist_rel_freq = hist_counts / n
    hist_density = hist_counts / (n * h_hist)

    z_edges = np.array([-np.inf, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, np.inf])
    finite_edges = mean + std * z_edges[1:-1]
    all_edges = np.concatenate(([-np.inf], finite_edges, [np.inf]))
    observed, _ = np.histogram(x, bins=all_edges)
    probabilities = np.diff(stats.norm.cdf(z_edges))
    expected = n * probabilities
    if np.any(expected < 5):
        raise ValueError("Условия применения критерия хи-квадрат не выполнены: n*p_i < 5.")
    contributions = (observed - expected) ** 2 / expected
    chi_square = float(np.sum(contributions))
    degrees_freedom = len(observed) - 2 - 1
    chi_critical = float(stats.chi2.ppf(1.0 - ALPHA, degrees_freedom))
    p_value = float(stats.chi2.sf(chi_square, degrees_freedom))

    u_critical = float(stats.norm.ppf(1.0 - ALPHA / 2.0))
    se_mean = std / np.sqrt(n)
    mean_ci = (mean - u_critical * se_mean, mean + u_critical * se_mean)
    sigma_margin = 0.5 * u_critical * np.sqrt((excess_kurtosis + 2.0) / n)
    sigma_ci = (std * (1.0 - sigma_margin), std * (1.0 + sigma_margin))

    lower_fence = float(q1 - 1.5 * iqr)
    upper_fence = float(q3 + 1.5 * iqr)
    outlier_rows = clean.loc[
        (clean["life_expectancy_years"] < lower_fence)
        | (clean["life_expectancy_years"] > upper_fence)
    ]

    x_raw = raw["life_expectancy_years"].to_numpy(dtype=float)
    x_excl = excluded["life_expectancy_years"].to_numpy(dtype=float)
    top20 = clean.nlargest(20, "life_expectancy_years")["life_expectancy_years"].to_numpy(dtype=float)
    bottom20 = clean.nsmallest(20, "life_expectancy_years")["life_expectancy_years"].to_numpy(dtype=float)

    return {
        "n": n, "mean": mean, "a1": a1, "a2": a2, "a3": a3, "a4": a4,
        "m1": m1, "m2": m2, "m3": m3, "m4": m4,
        "variance": variance, "std": std, "cv": cv,
        "skewness": skewness, "excess_kurtosis": excess_kurtosis,
        "mode": mode, "mode_frequency": mode_frequency,
        "median": median, "i_q": i_q, "q1": q1, "q3": q3, "iqr": iqr,
        "mad_median": mad_median, "t_q": t_q, "t_r": t_r,
        "minimum": minimum, "maximum": maximum, "range": sample_range,
        "k_semi": k_semi, "k_sturges": k_sturges, "k_hist": k_hist, "h_hist": h_hist,
        "hist_edges": hist_edges, "hist_counts": hist_counts,
        "hist_rel_freq": hist_rel_freq, "hist_density": hist_density,
        "chi_edges": all_edges, "observed": observed, "probabilities": probabilities,
        "expected": expected, "contributions": contributions,
        "chi_square": chi_square, "chi_critical": chi_critical,
        "df": degrees_freedom, "p_value": p_value,
        "u_critical": u_critical, "mean_ci": mean_ci, "sigma_ci": sigma_ci,
        "lower_fence": lower_fence, "upper_fence": upper_fence,
        "outlier_count": len(outlier_rows),
        "raw_mean": float(np.mean(x_raw)), "raw_median": float(np.median(x_raw)),
        "excl_mean": float(np.mean(x_excl)), "excl_median": float(np.median(x_excl)),
        "top20_mean": float(np.mean(top20)), "top20_std": float(np.std(top20, ddof=0)),
        "bottom20_mean": float(np.mean(bottom20)), "bottom20_std": float(np.std(bottom20, ddof=0)),
    }


def create_figures(clean: pd.DataFrame, result: dict) -> None:
    plt.rcParams.update({
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "font.family": "DejaVu Sans",
        "font.size": 10,
    })

    x = clean["life_expectancy_years"].to_numpy(dtype=float)
    mean, std = result["mean"], result["std"]
    grid = np.linspace(x.min() - 2.5, x.max() + 2.5, 500)

    fig, ax = plt.subplots(figsize=(9.5, 5.4))
    ax.hist(
        x, bins=result["hist_edges"], density=True,
        alpha=0.45, color="#4C8CBF", edgecolor="#1F3B57", linewidth=0.9,
        label=f"Гистограмма приведенных частот (k = {result['k_hist']}, h = {fmt_ru(result['h_hist'], 2)})"
    )
    ax.plot(
        grid, stats.norm.pdf(grid, mean, std),
        color="#1E8449", linestyle="--", linewidth=2.1,
        label=f"Нормальная плотность N({fmt_ru(mean, 2)}; {fmt_ru(result['variance'], 2)})"
    )
    ax.axvline(mean, color="#2C3E50", linestyle=":", linewidth=1.5, label=f"Среднее x̄ = {fmt_ru(mean, 2)} года")
    ax.axvline(result["median"], color="#C0392B", linestyle="-.", linewidth=1.5, label=f"Медиана med = {fmt_ru(result['median'], 1)} года")
    ax.set_title("Распределение ожидаемой продолжительности жизни (193 государства, 2023 г.)")
    ax.set_xlabel("Ожидаемая продолжительность жизни, лет")
    ax.set_ylabel("Приведенная частота (плотность), nᵢ / (n·h)")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(loc="upper left", frameon=True, fontsize=8.8)
    fig.tight_layout()
    fig.savefig(BASE_DIR / "figure_1_histogram_density.png", dpi=240)
    plt.close(fig)

    top10 = clean.nlargest(10, "life_expectancy_years").sort_values(
        ["life_expectancy_years", "country"], ascending=[False, True]
    )
    bot10 = clean.nsmallest(10, "life_expectancy_years").sort_values(
        ["life_expectancy_years", "country"], ascending=[False, True]
    )
    plot_data = pd.concat([top10, bot10], ignore_index=True).iloc[::-1].reset_index(drop=True)
    colors = ["#D97B66"] * 10 + ["#3B7EA1"] * 10

    fig, ax = plt.subplots(figsize=(9.5, 7.6))
    y_pos = np.arange(len(plot_data))
    bars = ax.barh(y_pos, plot_data["life_expectancy_years"], color=colors, edgecolor="#1F2D3D", height=0.72)
    ax.axhline(9.5, color="#7F8C8D", linestyle="--", linewidth=1.0)
    ax.set_yticks(y_pos, plot_data["country"].tolist())
    ax.set_xlabel("Ожидаемая продолжительность жизни, лет")
    ax.set_title("Десять наибольших и десять наименьших значений показателя, 2023 г.", pad=28)
    ax.grid(axis="x", alpha=0.3)
    for bar, val in zip(bars, plot_data["life_expectancy_years"]):
        ax.text(val + 0.4, bar.get_y() + bar.get_height() / 2, fmt_ru(val, 1), va="center", fontsize=8.5)
    ax.set_xlim(0, max(plot_data["life_expectancy_years"]) + 6.5)
    legend_handles = [
        Patch(facecolor="#3B7EA1", edgecolor="#1F2D3D", label="10 государств с наибольшими значениями"),
        Patch(facecolor="#D97B66", edgecolor="#1F2D3D", label="10 государств с наименьшими значениями"),
    ]
    ax.legend(handles=legend_handles, loc="upper center", bbox_to_anchor=(0.5, 1.06), ncol=2, frameon=True, fontsize=8.8)
    fig.tight_layout()
    fig.savefig(BASE_DIR / "figure_2_top_bottom.png", dpi=240)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9.5, 4.6))
    vp = ax.violinplot(x, positions=[1], vert=False, widths=0.68, showmeans=False, showmedians=False, showextrema=False)
    for body in vp["bodies"]:
        body.set_facecolor("#AED6F1")
        body.set_edgecolor("#2E86C1")
        body.set_alpha(0.65)
        body.set_linewidth(1.2)

    ax.boxplot(
        x, positions=[1], vert=False, widths=0.22, patch_artist=True, showmeans=True,
        boxprops={"facecolor": "#2E86C1", "edgecolor": "#1B4F72", "linewidth": 1.2, "alpha": 0.9},
        whiskerprops={"color": "#1B4F72", "linewidth": 1.3},
        capprops={"color": "#1B4F72", "linewidth": 1.3},
        medianprops={"color": "#F39C12", "linewidth": 2.2},
        meanprops={"marker": "D", "markerfacecolor": "white", "markeredgecolor": "black", "markersize": 6.5},
    )
    ax.set_title("Диаграмма размаха и скрипичная диаграмма ожидаемой продолжительности жизни, 2023 г.")
    ax.set_xlabel("Ожидаемая продолжительность жизни, лет")
    ax.set_yticks([1], ["193 государства\n(члены ООН)"])
    ax.set_ylim(0.28, 1.52)
    ax.grid(axis="x", alpha=0.3)

    legend_elements = [
        Patch(facecolor="#AED6F1", edgecolor="#2E86C1", alpha=0.65, label="Скрипичная диаграмма (плотность распределения)"),
        Patch(facecolor="#2E86C1", edgecolor="#1B4F72", label=f"Межквартильный интервал [z₁/₄; z₃/₄] = [{fmt_ru(result['q1'], 1)}; {fmt_ru(result['q3'], 1)}]"),
        Line2D([0], [0], color="#F39C12", lw=2.2, label=f"Медиана med = {fmt_ru(result['median'], 1)} года"),
        Line2D([0], [0], marker="D", color="w", markerfacecolor="white", markeredgecolor="black", markersize=6.5,
               label=f"Выборочное среднее x̄ = {fmt_ru(mean, 2)} года"),
    ]
    ax.legend(handles=legend_elements, loc="lower left", frameon=True, fontsize=8.5, ncol=2)
    ax.text(
        0.01, -0.24,
        f"z₁/₄ = {fmt_ru(result['q1'], 1)}; med = {fmt_ru(result['median'], 1)}; z₃/₄ = {fmt_ru(result['q3'], 1)}; "
        f"q = {fmt_ru(result['iqr'], 1)}; границы Тьюки: [{fmt_ru(result['lower_fence'], 2)}; {fmt_ru(result['upper_fence'], 2)}]; "
        f"выбросов: {result['outlier_count']}",
        transform=ax.transAxes, fontsize=8.8
    )
    fig.tight_layout()
    fig.savefig(BASE_DIR / "figure_3_boxplot_violin.png", dpi=240, bbox_inches="tight")
    plt.close(fig)


def print_results(result: dict) -> None:
    keys = [
        "n", "mean", "variance", "std", "cv", "skewness", "excess_kurtosis",
        "mode", "mode_frequency", "median", "q1", "q3", "iqr",
        "mad_median", "t_q", "t_r", "minimum", "maximum", "range",
        "k_semi", "k_sturges", "k_hist", "h_hist",
    ]
    for k in keys:
        print(f"{k}: {result[k]}")

    print("\nГруппированный статистический ряд:")
    for i in range(result["k_hist"]):
        left = result["hist_edges"][i]
        right = result["hist_edges"][i + 1]
        bracket = "]" if i == result["k_hist"] - 1 else ")"
        print(
            f"{i + 1}. [{left:.2f}; {right:.2f}{bracket}: "
            f"n_i={result['hist_counts'][i]}, "
            f"n_i/n={result['hist_rel_freq'][i]:.4f}, "
            f"n_i/(n*h)={result['hist_density'][i]:.5f}"
        )

    print("\nКритерий согласия хи-квадрат Пирсона:")
    for i in range(len(result["observed"])):
        print(
            f"{i + 1}. ({result['chi_edges'][i]:.2f}; {result['chi_edges'][i + 1]:.2f}]: "
            f"n_i={result['observed'][i]}, p_hat={result['probabilities'][i]:.4f}, "
            f"n*p_hat={result['expected'][i]:.2f}, contrib={result['contributions'][i]:.4f}"
        )
    print(
        f"chi2={result['chi_square']:.4f}, chi2_crit={result['chi_critical']:.4f}, "
        f"df={result['df']}, p_value={result['p_value']:.6f}"
    )

    print("\nДоверительные интервалы (95%):")
    print(f"a: {result['mean_ci']}")
    print(f"sigma: {result['sigma_ci']}")

    print("\nСравнительный анализ:")
    print(f"raw_mean={result['raw_mean']:.2f}, raw_median={result['raw_median']:.2f}")
    print(f"excl_mean={result['excl_mean']:.2f}, excl_median={result['excl_median']:.2f}")
    print(f"top20_mean={result['top20_mean']:.2f}, top20_std={result['top20_std']:.2f}")
    print(f"bottom20_mean={result['bottom20_mean']:.2f}, bottom20_std={result['bottom20_std']:.2f}")
    print(f"diff={result['top20_mean'] - result['bottom20_mean']:.2f}")


def main() -> None:
    raw, clean, excluded = load_and_prepare_data()
    result = calculate_statistics(raw, clean, excluded)
    create_figures(clean, result)
    print_results(result)


if __name__ == "__main__":
    main()
