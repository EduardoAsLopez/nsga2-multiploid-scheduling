# run_experiments.py
# ============================================================
# 30 ejecuciones por escenario + CSV + gráficas
# ============================================================

import os
import csv
import statistics as stats
import matplotlib.pyplot as plt

from nsga2_multiploid import parse_scenario_txt, nsga2_multiploid



SCENARIOS = {
    1: "Escenario1.txt",
    2: "Escenario2.txt",
    3: "Escenario3.txt",
}

OUT_DIR = "results"


def ensure_dir(p: str) -> None:
    """Crea carpeta si no existe."""
    os.makedirs(p, exist_ok=True)


def save_pareto_csv(path: str, pareto) -> None:
    """Guarda el frente Pareto final (makespan, energia)."""
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["makespan", "energy"])
        for ind in pareto:
            w.writerow([ind.fit[0], ind.fit[1]])


def save_history_csv(path: str, history: dict) -> None:
    """Guarda historia por generación (best, pc, pm, success)."""
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["gen", "best_mk", "best_en", "pc", "pm", "success"])
        for i in range(len(history["best_mk"])):
            w.writerow([i, history["best_mk"][i], history["best_en"][i],
                        history["pc"][i], history["pm"][i], history["success"][i]])


def plot_pareto(path: str, pareto) -> None:
    """Gráfica Pareto: makespan vs energía."""
    xs = [ind.fit[0] for ind in pareto]
    ys = [ind.fit[1] for ind in pareto]
    plt.figure()
    plt.scatter(xs, ys)
    plt.xlabel("Makespan")
    plt.ylabel("Energía")
    plt.title("Frente Pareto final")
    plt.tight_layout()
    plt.savefig(path)
    plt.close()


def plot_history(path: str, histories: list, key: str, ylabel: str) -> None:
    """
    Grafica media ± desviación sobre 30 runs para una métrica por generación.
    histories: lista de dicts (uno por run)
    """
    G = len(histories[0][key])
    series = [[h[key][g] for h in histories] for g in range(G)]
    mean = [stats.mean(v) for v in series]
    std = [stats.pstdev(v) for v in series]

    plt.figure()
    plt.plot(mean)
    # banda ± std (sin seaborn)
    lo = [m - s for m, s in zip(mean, std)]
    hi = [m + s for m, s in zip(mean, std)]
    plt.fill_between(range(G), lo, hi, alpha=0.2)
    plt.xlabel("Generación")
    plt.ylabel(ylabel)
    plt.title(f"Evolución {ylabel} (media ± std, 30 runs)")
    plt.tight_layout()
    plt.savefig(path)
    plt.close()


def main():
    ensure_dir(OUT_DIR)

    for sid, sfile in SCENARIOS.items():
        T, E, jobs = parse_scenario_txt(sfile)

        scenario_dir = os.path.join(OUT_DIR, f"scenario_{sid}")
        ensure_dir(scenario_dir)

        paretos = []
        histories = []

        # 30 ejecuciones (semillas 1..30)
        for seed in range(1, 31):
            pareto, hist = nsga2_multiploid(
                T, E, jobs,
                N=80, G=200,
                k_ploidy=4,
                pc_set=(0.6, 0.8, 0.9),
                pm_set=(0.01, 0.1, 0.2),
                energy_mode="E*T",
                seed=seed
            )
            paretos.append(pareto)
            histories.append(hist)

            save_pareto_csv(os.path.join(scenario_dir, f"pareto_seed{seed}.csv"), pareto)
            save_history_csv(os.path.join(scenario_dir, f"history_seed{seed}.csv"), hist)

        # Para gráficas del artículo: usa el pareto de una semilla (ej. seed=1)
        plot_pareto(os.path.join(scenario_dir, "pareto_seed1.png"), paretos[0])

        # Gráficas media±std de evolución
        plot_history(os.path.join(scenario_dir, "best_makespan_mean_std.png"),
                     histories, "best_mk", "Best Makespan")
        plot_history(os.path.join(scenario_dir, "best_energy_mean_std.png"),
                     histories, "best_en", "Best Energía")
        plot_history(os.path.join(scenario_dir, "pc_mean_std.png"),
                     histories, "pc", "pc (cruza)")
        plot_history(os.path.join(scenario_dir, "pm_mean_std.png"),
                     histories, "pm", "pm (mutación)")

        # Resumen numérico rápido (para tabla del artículo)
        last_mk = [h["best_mk"][-1] for h in histories]
        last_en = [h["best_en"][-1] for h in histories]
        with open(os.path.join(scenario_dir, "summary.txt"), "w", encoding="utf-8") as f:
            f.write(f"Scenario {sid}\n")
            f.write(f"Makespan final (mean±std): {stats.mean(last_mk):.4f} ± {stats.pstdev(last_mk):.4f}\n")
            f.write(f"Energía final (mean±std): {stats.mean(last_en):.4f} ± {stats.pstdev(last_en):.4f}\n")

    print("Listo. Revisa la carpeta results/.")


if __name__ == "__main__":
    main()
