import random
import time
import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import lagrange

# ---------------------------
# Implementações de Quicksort
# ---------------------------

def quicksort(arr):
    if len(arr) <= 1:
        return arr
    pivot = arr[len(arr)//2]
    lt = [x for x in arr if x < pivot]
    eq = [x for x in arr if x == pivot]
    gt = [x for x in arr if x > pivot]
    return quicksort(lt) + eq + quicksort(gt)

def quicksort_probabilistico(arr):
    if len(arr) <= 1:
        return arr
    pivot = random.choice(arr)
    lt = [x for x in arr if x < pivot]
    eq = [x for x in arr if x == pivot]
    gt = [x for x in arr if x > pivot]
    return quicksort_probabilistico(lt) + eq + quicksort_probabilistico(gt)

# ---------------------------
# Funções de avaliação
# ---------------------------

def measure(func, arr):
    start = time.perf_counter()
    func(arr.copy())
    end = time.perf_counter()
    return end - start

def evaluate_algorithm(func, ns, trials=3):
    measured = []
    for n in ns:
        arr = [random.random() for _ in range(n)]
        t = np.mean([measure(func, arr) for _ in range(trials)])
        measured.append(t)
    return measured

def lagrange_poly(ns, times):
    return lagrange(ns, times)

def complexity_fits(ns, times, f):
    ns = np.array(ns)   # garante array numpy
    y = np.array(times)
    x = f(ns)
    if np.std(x) == 0 or np.std(y) == 0:
        return 0
    return np.corrcoef(x, y)[0,1]

# ---------------------------
# Programa principal
# ---------------------------

def main():
    ns = [1000, 2000, 5000, 10000, 20000]
    funcs = [
        ("Quicksort comum", quicksort),
        ("Quicksort probabilístico", quicksort_probabilistico),
    ]

    results = {}
    report_lines = []  # para texto da análise

    for name, func in funcs:
        times = evaluate_algorithm(func, ns, trials=5)
        poly = lagrange_poly(ns, times)
        corr_nlogn = complexity_fits(ns, times, lambda x: x * np.log2(x))
        corr_n2     = complexity_fits(ns, times, lambda x: x**2)
        corr_n      = complexity_fits(ns, times, lambda x: x)
        results[name] = {
            "ns": ns,
            "times": times,
            "poly": poly,
            "corr": {
                "O(n)": corr_n,
                "O(n log n)": corr_nlogn,
                "O(n^2)": corr_n2
            }
        }

        best_fit = max(results[name]["corr"], key=results[name]["corr"].get)

        # monta texto para exibir na figura
        analysis_text = f"{name}:\n"
        for c, val in results[name]["corr"].items():
            analysis_text += f"  {c}: {val:.4f}\n"
        analysis_text += f"➡ Big-O ~ {best_fit}\n"
        report_lines.append(analysis_text)

    # ---------------------------
    # Figura com gráfico + análise
    # ---------------------------
    fig, ax = plt.subplots(figsize=(10, 6))

    # Gráfico de tempos
    for name, data in results.items():
        ax.plot(data["ns"], data["times"], marker='o', label=name)

    ax.set_xlabel("Tamanho n")
    ax.set_ylabel("Tempo (s)")
    ax.set_title("Comparação de Quicksort (comum vs probabilístico)")
    ax.grid(True)
    ax.legend()

    # Caixa de texto com análise
    report_text = "\n".join(report_lines)
    plt.gcf().text(0.02, 0.02, report_text, fontsize=10,
                   family="monospace", bbox=dict(facecolor="lightyellow", alpha=0.7))

    plt.show()

# ---------------------------
if __name__ == "__main__":
    main()
