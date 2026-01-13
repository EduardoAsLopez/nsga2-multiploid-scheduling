# nsga2_multiploid.py
# ============================================================
# NSGA-II multiploide (OS + k ploidías MS) con auto-adaptación
# ============================================================

from __future__ import annotations
import random
import re
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional

Fitness = Tuple[float, float]  # (makespan, energia)

# ---------------------------
# Parser de escenarios .txt
# ---------------------------
def parse_scenario_txt(path: str) -> Tuple[List[List[float]], List[List[float]], Dict[int, List[int]]]:
    """
    Lee un archivo de escenario con secciones:
    #Tiempos
    <matriz>
    #ConsumoEnergetico
    <matriz>
    #Trabajos
    J1={O...}
    ...
    Retorna:
      T: matriz tiempos [op][m]
      E: matriz energía [op][m]
      jobs: dict job_id -> lista de operaciones (1-indexadas)
    """
    with open(path, "r", encoding="utf-8") as f:
        raw = [ln.strip() for ln in f.readlines() if ln.strip()]

    # localizar headers
    idx_t = next(i for i, s in enumerate(raw) if s.lower().startswith("#tiempos"))
    idx_e = next(i for i, s in enumerate(raw) if s.lower().startswith("#consumo"))
    idx_j = next(i for i, s in enumerate(raw) if s.lower().startswith("#trabajos"))

    def read_matrix(start: int, end: int) -> List[List[float]]:
        mat = []
        for s in raw[start:end]:
            if s.startswith("#"):
                continue
            row = [float(x) for x in re.split(r"\s+", s)]
            mat.append(row)
        return mat

    T = read_matrix(idx_t + 1, idx_e)
    E = read_matrix(idx_e + 1, idx_j)

    jobs: Dict[int, List[int]] = {}
    for s in raw[idx_j + 1:]:
        # Ej: J12={O2,O4,O6}
        m = re.match(r"J(\d+)\s*=\s*\{(.+)\}", s.replace(" ", ""))
        if not m:
            continue
        jid = int(m.group(1))
        ops = [int(tok[1:]) for tok in m.group(2).split(",")]  # quita 'O'
        ops.sort()  # orden interno ascendente (si no hay precedencias explícitas)
        jobs[jid] = ops

    if len(T) != len(E):
        raise ValueError("T y E deben tener el mismo número de filas (operaciones).")
    if any(len(r) != len(T[0]) for r in T) or any(len(r) != len(E[0]) for r in E):
        raise ValueError("Filas con distinto número de máquinas.")
    return T, E, jobs


# ---------------------------
# Representación multiploide
# ---------------------------
@dataclass
class Individual:
    """
    Individuo multiploide:
      - OS: secuencia de jobs (longitud = total operaciones)
      - MS_list: lista de ploidías; cada ploidía es una lista de máquinas (misma longitud que OS)
    'expressed_ms_idx' indica cuál ploidía fue la expresada/seleccionada al evaluar.
    """
    OS: List[int]
    MS_list: List[List[int]]
    fit: Optional[Fitness] = None
    rank: int = 0
    crowd: float = 0.0
    expressed_ms_idx: int = 0  # índice de la ploidía "activa" tras evaluar


def make_random_individual(jobs: Dict[int, List[int]], num_machines: int, k_ploidy: int) -> Individual:
    """
    Crea un individuo aleatorio:
      - OS: contiene cada job repetido tantas veces como operaciones tenga
      - MS_list: k_ploidy listas de máquinas (1..num_machines)
    """
    OS = []
    for j, ops in jobs.items():
        OS += [j] * len(ops)
    random.shuffle(OS)

    MS_list = []
    for _ in range(k_ploidy):
        MS = [random.randint(1, num_machines) for _ in range(len(OS))]
        MS_list.append(MS)

    return Individual(OS=OS, MS_list=MS_list)


# ---------------------------
# Decodificación y evaluación
# ---------------------------
def decode_schedule(OS: List[int], MS: List[int], T: List[List[float]], jobs: Dict[int, List[int]]) -> float:
    """
    Decodifica un schedule (list scheduling):
      start = max(ready_job, ready_machine)
      finish = start + T[op][m]
    Retorna makespan.
    """
    num_machines = len(T[0])
    readyM = [0.0] * num_machines
    readyJ = {j: 0.0 for j in jobs}
    nextIdx = {j: 0 for j in jobs}

    for k, j in enumerate(OS):
        op = jobs[j][nextIdx[j]]     # 1..num_ops
        m = MS[k] - 1                # 0..num_machines-1
        p = T[op - 1][m]

        start = max(readyJ[j], readyM[m])
        finish = start + p

        readyJ[j] = finish
        readyM[m] = finish
        nextIdx[j] += 1

    return max(readyJ.values())


def eval_energy(OS: List[int], MS: List[int], T: List[List[float]], E: List[List[float]], jobs: Dict[int, List[int]],
                energy_mode: str = "E*T") -> float:
    """
    Calcula energía total.
    energy_mode:
      - "E"   : suma directa E[op,m]
      - "E*T" : E[op,m] * T[op,m] (recomendado)
    """
    total = 0.0
    nextIdx = {j: 0 for j in jobs}

    for k, j in enumerate(OS):
        op = jobs[j][nextIdx[j]]
        m = MS[k] - 1
        if energy_mode == "E":
            total += E[op - 1][m]
        else:
            total += E[op - 1][m] * T[op - 1][m]
        nextIdx[j] += 1

    return total


def express_and_eval(ind: Individual, T: List[List[float]], E: List[List[float]], jobs: Dict[int, List[int]],
                     energy_mode: str = "E*T") -> Fitness:
    """
    Regla de expresión multiploide:
      - Evalúa todas las ploidías MS_list[i] con la misma OS
      - Selecciona la mejor (lexicográfico): menor makespan, luego menor energía
    Guarda expressed_ms_idx y fit.
    """
    best_idx = 0
    best_fit: Optional[Fitness] = None

    for i, MS in enumerate(ind.MS_list):
        mk = decode_schedule(ind.OS, MS, T, jobs)
        en = eval_energy(ind.OS, MS, T, E, jobs, energy_mode)
        f = (mk, en)
        if best_fit is None or f < best_fit:
            best_fit = f
            best_idx = i

    ind.expressed_ms_idx = best_idx
    ind.fit = best_fit
    return best_fit  # type: ignore


# ---------------------------
# NSGA-II: dominancia y frentes
# ---------------------------
def dominates(a: Fitness, b: Fitness) -> bool:
    """a domina b si no es peor en ambos objetivos y es mejor en al menos uno."""
    return (a[0] <= b[0] and a[1] <= b[1]) and (a[0] < b[0] or a[1] < b[1])


def fast_nondominated_sort(pop: List[Individual]) -> List[List[Individual]]:
    """Non-dominated sorting clásico de NSGA-II."""
    fronts: List[List[Individual]] = []
    S = {id(p): [] for p in pop}
    n = {id(p): 0 for p in pop}

    F0: List[Individual] = []
    for p in pop:
        for q in pop:
            if p is q:
                continue
            if dominates(p.fit, q.fit):          # type: ignore
                S[id(p)].append(q)
            elif dominates(q.fit, p.fit):        # type: ignore
                n[id(p)] += 1
        if n[id(p)] == 0:
            p.rank = 0
            F0.append(p)

    fronts.append(F0)
    i = 0
    while fronts[i]:
        Q: List[Individual] = []
        for p in fronts[i]:
            for q in S[id(p)]:
                n[id(q)] -= 1
                if n[id(q)] == 0:
                    q.rank = i + 1
                    Q.append(q)
        i += 1
        fronts.append(Q)

    fronts.pop()
    return fronts


def crowding_distance(front: List[Individual]) -> None:
    """Crowding distance por frente (2 objetivos)."""
    if not front:
        return
    for p in front:
        p.crowd = 0.0

    for obj in [0, 1]:
        front.sort(key=lambda x: x.fit[obj])  # type: ignore
        front[0].crowd = float("inf")
        front[-1].crowd = float("inf")
        fmin = front[0].fit[obj]  # type: ignore
        fmax = front[-1].fit[obj]  # type: ignore
        if fmax == fmin:
            continue
        for i in range(1, len(front) - 1):
            prevv = front[i - 1].fit[obj]  # type: ignore
            nextv = front[i + 1].fit[obj]  # type: ignore
            front[i].crowd += (nextv - prevv) / (fmax - fmin)


def tournament(pop: List[Individual]) -> Individual:
    """Torneo binario: menor rank gana; empate -> mayor crowding gana."""
    a, b = random.sample(pop, 2)
    if a.rank != b.rank:
        return a if a.rank < b.rank else b
    return a if a.crowd > b.crowd else b


# ---------------------------
# Operadores genéticos OS/MS
# ---------------------------
def crossover_OS_job_based(OS1: List[int], OS2: List[int], job_ids: List[int]) -> List[int]:
    """
    Cruza OS (job-based OX):
      - selecciona subset de jobs a conservar desde OS1
      - copia ocurrencias en mismas posiciones
      - rellena huecos con el orden relativo de OS2
    """
    keep = set(random.sample(job_ids, k=random.randint(1, len(job_ids) - 1)))
    child = [None] * len(OS1)  # type: ignore

    for i, g in enumerate(OS1):
        if g in keep:
            child[i] = g

    it = (g for g in OS2 if g not in keep)
    for i in range(len(child)):
        if child[i] is None:
            child[i] = next(it)
    return child  # type: ignore


def crossover_MS_one_point(MS1: List[int], MS2: List[int]) -> List[int]:
    """Cruza MS de 1 punto."""
    c = random.randint(1, len(MS1) - 1)
    return MS1[:c] + MS2[c:]


def mutate_OS_swap(OS: List[int], pm: float) -> None:
    """Mutación OS: swap de dos posiciones con prob pm."""
    if random.random() < pm:
        a, b = random.sample(range(len(OS)), 2)
        OS[a], OS[b] = OS[b], OS[a]


def mutate_MS_random(MS: List[int], num_machines: int, pm: float) -> None:
    """Mutación MS: por gen, cambia máquina con prob pm."""
    for i in range(len(MS)):
        if random.random() < pm:
            MS[i] = random.randint(1, num_machines)


# ---------------------------
# Auto-adaptación de parámetros (pc/pm discretos)
# ---------------------------
def adapt_parameters(success_rate: float, pc: float, pm: float,
                     pc_set=(0.6, 0.8, 0.9), pm_set=(0.01, 0.1, 0.2)) -> Tuple[float, float]:
    """
    Ajuste discreto basado en éxito:
      - si éxito bajo -> explorar (sube pm, baja pc)
      - si éxito alto -> explotar (baja pm, sube pc)

    success_rate: proporción de hijos que "sobreviven" al elitismo (0..1)
    """
    pc_list = list(pc_set)
    pm_list = list(pm_set)
    i_pc = pc_list.index(pc)
    i_pm = pm_list.index(pm)

    # umbrales simples (puedes afinarlos)
    if success_rate < 0.20:
        # explorar
        i_pm = min(i_pm + 1, len(pm_list) - 1)
        i_pc = max(i_pc - 1, 0)
    elif success_rate > 0.40:
        # explotar
        i_pm = max(i_pm - 1, 0)
        i_pc = min(i_pc + 1, len(pc_list) - 1)

    return pc_list[i_pc], pm_list[i_pm]


# ---------------------------
# NSGA-II multiploide principal
# ---------------------------
def nsga2_multiploid(T: List[List[float]], E: List[List[float]], jobs: Dict[int, List[int]],
                     N: int = 80, G: int = 200, k_ploidy: int = 4,
                     pc_set=(0.6, 0.8, 0.9), pm_set=(0.01, 0.1, 0.2),
                     energy_mode: str = "E*T", seed: int = 1) -> Tuple[List[Individual], Dict[str, List[float]]]:
    """
    Ejecuta NSGA-II multiploide + auto-adaptación.
    Retorna:
      - Pareto final (frente 0)
      - history: métricas por generación (best makespan, best energía, pc, pm, success_rate)
    """
    random.seed(seed)

    num_machines = len(T[0])
    job_ids = list(jobs.keys())

    # Inicializa pc y pm con un valor medio del conjunto
    pc = pc_set[1]
    pm = pm_set[1]

    pop = [make_random_individual(jobs, num_machines, k_ploidy) for _ in range(N)]
    for ind in pop:
        express_and_eval(ind, T, E, jobs, energy_mode)

    history = {"best_mk": [], "best_en": [], "pc": [], "pm": [], "success": []}

    for _gen in range(G):
        # Ranking + crowding
        fronts = fast_nondominated_sort(pop)
        for F in fronts:
            crowding_distance(F)

        # Genera hijos
        offspring: List[Individual] = []
        while len(offspring) < N:
            p1 = tournament(pop)
            p2 = tournament(pop)

            # Cruza
            if random.random() < pc:
                child_OS = crossover_OS_job_based(p1.OS, p2.OS, job_ids)
            else:
                child_OS = p1.OS[:]  # clona

            # Multiploidía: crear MS_list del hijo mezclando ploidías de padres
            child_MS_list: List[List[int]] = []

            # elegimos ploidías al azar de ambos padres y cruzamos dentro de cada una
            for _ in range(k_ploidy):
                srcA = random.choice(p1.MS_list)
                srcB = random.choice(p2.MS_list)
                if random.random() < pc:
                    ms_child = crossover_MS_one_point(srcA, srcB)
                else:
                    ms_child = srcA[:]
                child_MS_list.append(ms_child)

            # Mutación
            mutate_OS_swap(child_OS, pm)
            for ms in child_MS_list:
                mutate_MS_random(ms, num_machines, pm)

            child = Individual(OS=child_OS, MS_list=child_MS_list)
            express_and_eval(child, T, E, jobs, energy_mode)
            offspring.append(child)

        # Elitismo: R = P ∪ Q
        R = pop + offspring
        fronts_R = fast_nondominated_sort(R)
        for F in fronts_R:
            crowding_distance(F)

        # Construir nueva población
        new_pop: List[Individual] = []
        for F in fronts_R:
            if len(new_pop) + len(F) <= N:
                new_pop.extend(F)
            else:
                F.sort(key=lambda x: x.crowd, reverse=True)
                new_pop.extend(F[:N - len(new_pop)])
                break

        # Éxito = cuántos hijos sobrevivieron al elitismo
        survivors = sum(1 for ind in new_pop if ind in offspring)
        success_rate = survivors / N

        # Auto-adaptación pc/pm (conjuntos discretos requeridos)
        pc, pm = adapt_parameters(success_rate, pc, pm, pc_set=pc_set, pm_set=pm_set)

        pop = new_pop

        # Historial (para gráficas del artículo)
        pop_sorted = sorted(pop, key=lambda x: x.fit)  # type: ignore
        best = pop_sorted[0].fit  # type: ignore
        history["best_mk"].append(best[0])
        history["best_en"].append(best[1])
        history["pc"].append(pc)
        history["pm"].append(pm)
        history["success"].append(success_rate)

    # Pareto final
    F0 = fast_nondominated_sort(pop)[0]
    F0.sort(key=lambda x: x.fit[0])  # type: ignore
    return F0, history