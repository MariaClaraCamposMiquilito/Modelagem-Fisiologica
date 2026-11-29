import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
# O tqdm = biblioteca Python que exibe barras de progresso rápidas e dinâmicas para loops e iteráveis
from scipy.integrate import solve_ivp
from SALib.sample import sobol as sobol_sample
from SALib.analyze import sobol as sobol_analyze
import os
import pandas as pd

path = "/home/mariamiquelito/Modelagem-Fisiologica/Codigos/Analise_Sensibilidade/Resultados_29_11_26/"

os.makedirs(path, exist_ok = True)

LIMIAR_VAR = 1e-6

def modelo(t, y, p):  

    V, Ap, ApM, I, ThN, ThE, TkN, TkE, B, Ps, Pl, Bm, IgM, IgG, C, NK = y

    Ap0  = p['Ap0']
    ThN0 = p['ThN0']
    TkN0 = p['TkN0']
    B0   = p['B0']
    NK0  = p['NK0']

    dVdt   = p['pi_v']*V - p['kv1']*V*IgG - p['kv1']*V*IgM - p['kv2']*V*TkE - p['kv3']*V*ApM
    dApdt  = p['alpha_ap']*(C + 1.0)*(Ap0 - Ap) - p['beta_ap']*Ap*((p['cap1']*V)/(p['cap2'] + V))
    dApMdt = p['beta_ap']*Ap*((p['cap1']*V)/(p['cap2'] + V)) - p['beta_apm']*ApM*V - p['gamma_apm']*ApM
    dIdt   = p['beta_apm']*ApM*V + p['beta_tke']*TkE*V - p['gamma_apm']*I - p['gamma_iNK']*NK*I
    dThNdt = p['alpha_th']*(ThN0 - ThN) - p['beta_th']*ApM*ThN
    dThEdt = p['beta_th']*ApM*ThN + p['pi_th']*ApM*ThE - p['delta_th']*ThE
    dTkNdt = p['alpha_tk']*(C + 1)*(TkN0 - TkN) - p['beta_tk']*(C + 1)*ApM*TkN
    dTkEdt = p['beta_tk']*(C + 1)*ApM*TkN + p['pi_tk']*ApM*TkE - p['beta_tke']*TkE*V - p['delta_tk']*TkE
    dBdt   = p['alpha_b']*(B0 - B) + p['pi_b1']*V*B + p['pi_b2']*ThE*B - p['beta_ps']*ApM*B - p['beta_pl']*ThE*B - p['beta_bm']*ThE*B
    dPsdt  = p['beta_ps']*ApM*B - p['delta_ps']*Ps
    dPldt  = p['beta_pl']*ThE*B + p['delta_bm']*Bm - p['delta_pl']*Pl 
    dBmdt  = p['beta_bm']*ThE*B + p['pi_bm1']*Bm*(1.0 - (Bm/p['pi_bm2'])) - p['delta_bm']*Bm
    dIgMdt = p['pi_ps']*Ps - p['delta_am']*IgM
    dIgGdt = p['pi_pl']*Pl - p['delta_ag']*IgG
    dCdt   = p['pi_capm']*ApM + p['pi_ci']*I + p['pi_ctke']*TkE - p['gamma_c']*C + p['pi_cNK']*NK
    dNKdt  = p['qn'] * (p['Nmax'] - NK) * I + p['dn'] * (NK0 - NK)

    return [
        dVdt, dApdt, dApMdt, dIdt,
        dThNdt, dThEdt, dTkNdt, dTkEdt,
        dBdt, dPsdt, dPldt, dBmdt,
        dIgMdt, dIgGdt, dCdt, dNKdt
    ]


# ============================================================
# PARÂMETROS
# ============================================================

pars = {}

pars['pi_v']      = 1.47
pars['kv1']       = 9.82e-3
pars['kv2']       = 6.10e-5
pars['kv3']       = 6.45e-2
pars['alpha_ap']  = 1.0
pars['beta_ap']   = 1.79e-1
pars['cap1']      = 8.0
pars['cap2']      = 8.08e6
pars['gamma_apm'] = 4.0e-2
pars['beta_apm']  = 1.33e-2
pars['beta_tke']  = 3.5e-6
pars['alpha_th']  = 2.17e-4
pars['beta_th']   = 1.8e-5
pars['pi_th']     = 1.0e-8
pars['delta_th']  = 3.0e-1
pars['alpha_tk']  = 1.0
pars['beta_tk']   = 1.43e-5
pars['pi_tk']     = 1.0e-8
pars['delta_tk']  = 3.0e-2
pars['alpha_b']   = 3.578236584
pars['pi_b1']     = 8.98e-5
pars['pi_b2']     = 1.27e-8
pars['beta_ps']   = 6.0e-6
pars['beta_pl']   = 5.0e-6
pars['beta_bm']   = 1.0e-6
pars['delta_ps']  = 2.5
pars['delta_pl']  = 3.5e-1
pars['delta_bm']  = 9.75e-4
pars['pi_bm1']    = 1.0e-5
pars['pi_bm2']    = 2.5e3
pars['pi_ps']     = 8.7e-2
pars['pi_pl']     = 1.0e-3
pars['delta_am']  = 7.0e-2
pars['delta_ag']  = 7.0e-2
pars['pi_capm']   = 3.28e2
pars['pi_ci']     = 6.44e-3
pars['pi_ctke']   = 1.78e-2
pars['gamma_c']   = 7.04e2

# parâmetros NK
pars['qn']         = 0.52
pars['dn']         = 0.07
pars['gamma_iNK']  = 0.000574
pars['pi_cNK']     = 0.01
pars['Nmax']       = 3.0e6


# ============================================================
# CONDIÇÕES INICIAIS
# ============================================================

V0   = 61.0
Ap0  = 1.0e6
ApM0 = 0.0
I0   = 0.0
ThN0 = 1.0e6
ThE0 = 0.0
TkN0 = 5.0e5
TkE0 = 0.0
B0   = 2.5e5
Ps0  = 0.0
Pl0  = 0.0
Bm0  = 0.0
IgM0 = 0.0
IgG0 = 0.0
C0   = 0.0
NK0  = 1.3e5


y0 =  [V0, Ap0, ApM0, I0, ThN0, ThE0, TkN0, TkE0, B0, Ps0, Pl0, 
       Bm0, IgM0, IgG0, C0, NK0]

pars['V0']   = V0
pars['Ap0']  = Ap0
pars['ThN0'] = ThN0
pars['TkN0'] = TkN0
pars['B0']   = B0
pars['NK0']  = NK0


params_keys = list(pars.keys())

# ============================================================
# PROBLEMA SOBOL
# ============================================================
params_ajs = ['beta_ap', 'cap1', 'cap2', 'gamma_apm', 'beta_apm',
    'beta_tke', 'gamma_iNK', 'qn', 'Nmax', 'dn', 'NK0', 'pi_capm',
    'pi_ci', 'pi_ctke', 'gamma_c', 'pi_cNK']

l_bound = 0.6
h_bound = 1.4

problem = {
    "num_vars": len(params_ajs),
    "names": params_ajs,
    "bounds": [
        [0.1, 0.9], # beta_ap
        [1, 100], # cap1
        [1e6, 5e7], # cap2
        [pars['gamma_apm'] * l_bound, pars['gamma_apm'] * h_bound], # gamma_apm
        [0.001, 0.01], # beta_apm
        [pars['beta_tke'] * l_bound, pars['beta_tke'] * h_bound], # beta_tke
        [pars['gamma_iNK'] * l_bound, pars['gamma_iNK'] * h_bound], # gamma_iNK
        [pars['qn'] * l_bound, pars['qn'] * h_bound], # qn
        [pars['Nmax'] * l_bound, pars['Nmax'] * h_bound], # Nmax
        [0.05, 0.1], # dn
        [pars['NK0'] * l_bound, pars['NK0'] * h_bound], # NK0
        [pars['pi_capm'] * l_bound, pars['pi_capm'] * h_bound], # pi_capm
        [pars['pi_ci'] * l_bound, pars['pi_ci'] * h_bound], # pi_ci
        [pars['pi_ctke'] * l_bound, pars['pi_ctke'] * h_bound], # pi_ctke
        [pars['gamma_c'] * l_bound, pars['gamma_c'] * h_bound], # gamma_c
        [0.001, 0.09], # pi_cNK
    ]
}
n_params = problem["num_vars"]

# ============================================================
# AMOSTRAGEM
# ============================================================

N_samples = 2**15

# Gerando as amostras
param_values = sobol_sample.sample(
    problem,
    N_samples,
    calc_second_order=False
)

n_runs = len(param_values)


# param_values = conjuntos de parâmetros
print("N_SAMPLES:", N_samples)
print("Número total de simulações:", n_runs)


# ============================================================
# MALHA TEMPORAL
# ============================================================

t0 = 0.0
tf = 72.15
n_time = 50

t_eval = np.linspace(t0, tf, n_time)

# ============================================================
# EXECUTA TODAS AS SIMULAÇÕES
# ============================================================

# Número total de simulações

# Matrizes para armazenar resultados
    ## Cada linha = uma simulação
    ## Cada coluna = um instante temporal

Y_V = np.zeros((n_runs, n_time))
Y_C = np.zeros((n_runs, n_time))
Y_NK = np.zeros((n_runs, n_time))
Y_ApM = np.zeros((n_runs, n_time))
Y_I = np.zeros((n_runs, n_time))

# Loop principal das simulações
## Faz uma simulação para cada conjunto de parâmetros gerado pelo Sobol e armazena as saídas

for i, X in tqdm(enumerate(param_values), total = len(param_values), desc = "Simulações"):
    # Converte vetor de parâmetros em dicionário
    p = pars.copy()
    p.update(dict(zip(params_ajs, X)))    # sobrescreve só os 16 do Sobol

    y0_i = list(y0)
    y0_i[15] = p['NK0']

    sol = solve_ivp(
        modelo,
        [t0, tf],
        y0_i,
        t_eval=t_eval,
        args=(p,),
        method="Radau",
        rtol=1e-6,
        atol=1e-9
    )
    if (not sol.success) or sol.y.shape[1] != n_time:
        raise RuntimeError(
            f"Simulação {i} falhou: {sol.message}\n"
            f"Último tempo: {sol.t[-1]}\n"
            f"Parâmetros: {dict(zip(params_ajs, X))}"
        )

    if not np.all(np.isfinite(sol.y)):
        raise RuntimeError(f"Simulação {i} apresentou NaN ou infinito.")

    Y_V[i, :]   = sol.y[0]
    Y_C[i, :]   = sol.y[14]
    Y_NK[i, :]  = sol.y[15]
    Y_ApM[i, :] = sol.y[2]
    Y_I[i, :]   = sol.y[3]

# ============================================================
# VARIÂNCIA TEMPORAL E CRITÉRIO DE CORTE
# ============================================================
var_V = np.var(Y_V, axis = 0, ddof = 1)
var_I = np.var(Y_I, axis = 0, ddof = 1)

limiar_V = np.full(n_time, LIMIAR_VAR)
limiar_I = np.full(n_time, LIMIAR_VAR)

validos_V = var_V > LIMIAR_VAR
validos_I = var_I > LIMIAR_VAR

validos_V = np.zeros(n_time, dtype = bool)

for t_idx in range(1, n_time):
    if(var_V[t_idx] > LIMIAR_VAR):
        validos_V[t_idx] = True
    else:
        break;

validos_I = np.zeros(n_time, dtype = bool)
for t_idx in range(1, n_time):
    if(var_I[t_idx] > LIMIAR_VAR):
        validos_I[t_idx] = True
    else:
        break;

indices_validos_V = np.where(validos_V)[0]
indices_validos_I = np.where(validos_I)[0]

print(f"Passos válidos Viremia (limiar = {LIMIAR_VAR:.0e}): {len(indices_validos_V)} de {n_time - 1}")
print(f"Passos válidos Infectadas (limiar = {LIMIAR_VAR:.0e}): {len(indices_validos_I)} de {n_time - 1}")

# ============================================================
# SALVAR SAÍDAS PARA DIAGNÓSTICO
# ============================================================
print("\nDIAGNÓSTICO DAS SAÍDAS")

np.savez_compressed(
    os.path.join(path, "diagnostico_2e15_sem_log.npz"),
    Y_V=Y_V,
    Y_I=Y_I,
    t_eval=t_eval
)

print("Matrizes V e I salvas")

# ============================================================
# MATRIZES SOBOL
# ============================================================
param_names = problem["names"]

# Matrizes dos índices de Sobol
# Essas matrizes aqui vao armazenar os índices de sensibilidade e não os resultados da simulação
# ============================================================
# MATRIZES SOBOL
# ============================================================
param_names = problem["names"]

S1_V = np.full((n_time, n_params), np.nan)
ST_V = np.full((n_time, n_params), np.nan)

S1_C = np.full((n_time, n_params), np.nan)
ST_C = np.full((n_time, n_params), np.nan)

S1_NK = np.full((n_time, n_params), np.nan)
ST_NK = np.full((n_time, n_params), np.nan)

S1_ApM = np.full((n_time, n_params), np.nan)
ST_ApM = np.full((n_time, n_params), np.nan)

S1_I = np.full((n_time, n_params), np.nan)
ST_I = np.full((n_time, n_params), np.nan)

S1_conf_V = np.full((n_time, n_params), np.nan)
ST_conf_V = np.full((n_time, n_params), np.nan)

S1_conf_C = np.full((n_time, n_params), np.nan)
ST_conf_C = np.full((n_time, n_params), np.nan)

S1_conf_NK = np.full((n_time, n_params), np.nan)
ST_conf_NK = np.full((n_time, n_params), np.nan)

S1_conf_ApM = np.full((n_time, n_params), np.nan)
ST_conf_ApM = np.full((n_time, n_params), np.nan)

S1_conf_I = np.full((n_time, n_params), np.nan)
ST_conf_I = np.full((n_time, n_params), np.nan)

# ============================================================
# ANÁLISE DE SOBOL AO LONGO DO TEMPO
# ============================================================
print("\nCalculando Sobol temporal...")

for t_idx in tqdm(indices_validos_V, desc="Calc. Sobol Viremia"):

    Si_V = sobol_analyze.analyze(
        problem, 
        Y_V[:, t_idx],
        calc_second_order=False, 
        print_to_console=False
    )
    S1_V[t_idx, :] = Si_V["S1"]
    ST_V[t_idx, :] = Si_V["ST"]
    S1_conf_V[t_idx, :] = Si_V["S1_conf"]
    ST_conf_V[t_idx, :] = Si_V["ST_conf"]

for t_idx in tqdm(indices_validos_I, desc="Calc. Sobol Infectadas"):
    Si_I = sobol_analyze.analyze(
        problem, 
        Y_I[:, t_idx],
        calc_second_order=False, print_to_console=False
    )
    S1_I[t_idx, :] = Si_I["S1"]
    ST_I[t_idx, :] = Si_I["ST"]
    S1_conf_I[t_idx, :] = Si_I["S1_conf"]
    ST_conf_I[t_idx, :] = Si_I["ST_conf"]


for t_idx in tqdm(range(1, n_time), desc="Calc. Sobol C, NK, ApM"):

    Si_C = sobol_analyze.analyze(
        problem,
        Y_C[:, t_idx],
        calc_second_order=False,
        print_to_console=False
    )

    S1_C[t_idx, :] = Si_C["S1"]
    ST_C[t_idx, :] = Si_C["ST"]
    S1_conf_C[t_idx, :] = Si_C["S1_conf"]
    ST_conf_C[t_idx, :] = Si_C["ST_conf"]

    Si_NK = sobol_analyze.analyze(
        problem,
        Y_NK[:, t_idx],
        calc_second_order=False,
        print_to_console=False
    )

    S1_NK[t_idx, :] = Si_NK["S1"]
    ST_NK[t_idx, :] = Si_NK["ST"]
    S1_conf_NK[t_idx, :] = Si_NK["S1_conf"]
    ST_conf_NK[t_idx, :] = Si_NK["ST_conf"]


    Si_ApM= sobol_analyze.analyze(
        problem,
        Y_ApM[:, t_idx],
        calc_second_order=False,
        print_to_console=False
    )

    S1_ApM[t_idx, :] = Si_ApM["S1"]
    ST_ApM[t_idx, :] = Si_ApM["ST"]
    S1_conf_ApM[t_idx, :] = Si_ApM["S1_conf"]
    ST_conf_ApM[t_idx, :] = Si_ApM["ST_conf"]


# ============================================================
# FUNÇÃO PARA PLOTAR ÍNDICES DE SOBOL + Intervalo de Confiança
# ============================================================

def plot_sobol_top_with_ci(time,
                           indices,
                           conf,
                           title,
                           ylabel,
                           param_names,
                           top_idx):
    """
    Plota somente os parâmetros mais sensíveis,
    com intervalo de confiança.
    """

    plt.figure(figsize=(12, 6))

    for i in top_idx:
        # Média dos índices de Sobol
        mean = indices[:, i]
        # Limites inferior e superior do IC
        lower = mean - conf[:, i]
        upper = mean + conf[:, i]

        # Curva
        plt.plot(time, mean, linewidth=2, label=param_names[i])
        # Região sombreada
        plt.fill_between(time, lower, upper, alpha=0.2)

    plt.xlabel("Tempo (dias)")
    plt.ylabel(ylabel)
    plt.title(title)
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()

    plt.savefig(os.path.join(path, f"{title}_2e15.png"))

    plt.close()
# ============================================================
# PLOTS
# ============================================================

n_top = 10

# Viremia
score_V = np.array([np.nanmax(ST_V[:, k]) if np.any(np.isfinite(ST_V[:, k])) else -np.inf for k in range(n_params)])
top_V = np.argsort(score_V)[::-1][:n_top]
top_V = top_V[np.isfinite(score_V[top_V])]

plot_sobol_top_with_ci(
    t_eval,
    ST_V,
    ST_conf_V,
    "ST_Viremia_2e15_sem_log",
    "ST",
    param_names,
    top_V
)

plot_sobol_top_with_ci(
    t_eval,
    S1_V,
    S1_conf_V,
    "S1_Viremia_2e15_sem_log",
    "S1",
    param_names,
    top_V
)

# Citocinas
score_C = np.nanmax(ST_C, axis=0)
top_C = np.argsort(score_C)[-n_top:][::-1]

plot_sobol_top_with_ci(
    t_eval, ST_C, ST_conf_C,
    "ST_Citocinas_2e15_sem_log",
    "ST", param_names, top_C
)

plot_sobol_top_with_ci(
    t_eval, S1_C, S1_conf_C,
    "S1_Citocinas_2e15_sem_log",
    "S1", param_names, top_C
)

# NK
score_NK = np.nanmax(ST_NK, axis=0)
top_NK = np.argsort(score_NK)[-n_top:][::-1]

plot_sobol_top_with_ci(
    t_eval, ST_NK, ST_conf_NK,
    "ST_Natural_Killers_2e15_sem_log",
    "ST", param_names, top_NK
)

plot_sobol_top_with_ci(
    t_eval, S1_NK, S1_conf_NK,
    "S1_Natural_Killers_2e15_sem_log",
    "S1", param_names, top_NK
)

# Células ApM
score_ApM = np.nanmax(ST_ApM, axis=0)
top_ApM = np.argsort(score_ApM)[-n_top:][::-1]

plot_sobol_top_with_ci(
    t_eval, ST_ApM, ST_conf_ApM,
    "ST_ApM_2e15_sem_log",
    "ST", param_names, top_ApM
)

plot_sobol_top_with_ci(
    t_eval, S1_ApM, S1_conf_ApM,
    "S1_ApM_2e15_sem_log",
    "S1", param_names, top_ApM
)

# Células Infectadas
score_I = np.array([np.nanmax(ST_I[:, k]) if np.any(np.isfinite(ST_I[:, k])) else -np.inf for k in range(n_params)])
top_I = np.argsort(score_I)[::-1][:n_top]
top_I = top_I[np.isfinite(score_I[top_I])]

plot_sobol_top_with_ci(
    t_eval, ST_I, ST_conf_I,
    "ST_Infectadas_2e15_sem_log",
    "ST", param_names, top_I
)

plot_sobol_top_with_ci(
    t_eval, S1_I, S1_conf_I,
    "S1_Infectadas_2e15_sem_log",
    "S1", param_names, top_I
)

# Rankings impressos
print("\nRanking Viremia - ST:")
for idx in top_V:
    print(param_names[idx], "ST =", score_V[idx])

print("\nRanking Citocinas - ST:")
for idx in top_C:
    print(param_names[idx], "ST =", score_C[idx])

print("\nRanking NK - ST:")
for idx in top_NK:
    print(param_names[idx], "ST =", score_NK[idx])

print("\nRanking ApM - ST :")
for idx in top_ApM:
    print(param_names[idx], "ST =", score_ApM[idx])

print("\nRanking I - ST:")
for idx in top_I:
    print(param_names[idx], "ST =", score_I[idx])

# ============================================================
# PLOTANDO VARIÂNCIA 
# ============================================================

plt.figure(figsize=(10, 5))
plt.plot(t_eval, var_V, label="Viremia")
plt.plot(t_eval, var_I, label="Células infectadas")
plt.xlabel("Tempo (dias)")
plt.ylabel("Variância")
plt.title("Variância ao longo do tempo (sem log)")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(path, "Variancia_temporal_2e15.png"), dpi=200)
plt.close()

pd.DataFrame({
    "tempo_dias": t_eval,
    "variancia_viremia": var_V,
    "variancia_infectadas": var_I,
    "limiar_viremia": limiar_V,
    "limiar_infectadas": limiar_I,
    "valido_viremia": validos_V,
    "valido_infectadas": validos_I,
}).to_csv(os.path.join(path, "variancia_temporal_2e15.csv"), index=False)


# ============================================================
# RESULTADOS NUMÉRICOS E RANKING
# ============================================================
todos_passos = np.arange(1, n_time)

indices_por_saida = {
    "Viremia": (S1_V, ST_V, S1_conf_V, ST_conf_V, indices_validos_V),
    "Citocinas": (S1_C, ST_C, S1_conf_C, ST_conf_C, todos_passos),
    "NK": (S1_NK, ST_NK, S1_conf_NK, ST_conf_NK, todos_passos),
    "ApM": (S1_ApM, ST_ApM, S1_conf_ApM, ST_conf_ApM, todos_passos),
    "Infectadas": (S1_I, ST_I, S1_conf_I, ST_conf_I, indices_validos_I),
}

resultados = []
rankings = []
for saida, (s1, st, s1_ci, st_ci, idx_val) in indices_por_saida.items():
    for j in idx_val:
        for k, parametro in enumerate(param_names):
            resultados.append({
                "variavel": saida,
                "tempo_dias": t_eval[j],
                "parametro": parametro,
                "S1": s1[j, k],
                "S1_conf": s1_ci[j, k],
                "ST": st[j, k],
                "ST_conf": st_ci[j, k],
            })

    for tipo, matriz, ci in [("S1", s1, s1_ci), ("ST", st, st_ci)]:
        for k, parametro in enumerate(param_names):
            curva = matriz[idx_val, k] if len(idx_val) > 0 else np.array([])
            validos = np.isfinite(curva)
            if np.any(validos):
                pos_rel = int(np.nanargmax(curva))
                jmax = int(idx_val[pos_rel])
                maximo = float(matriz[jmax, k])
                media = float(np.nanmean(curva))
                conf_max = float(ci[jmax, k])
                tempo_max = float(t_eval[jmax])
            else:
                maximo = media = conf_max = tempo_max = np.nan

            rankings.append({
                "variavel": saida,
                "indice": tipo,
                "parametro": parametro,
                "maximo_temporal": maximo,
                "tempo_do_maximo_dias": tempo_max,
                "conf_no_maximo": conf_max,
                "media_temporal": media,
            })

pd.DataFrame(resultados).to_csv(
    os.path.join(path, "sobol_indices_temporais_2e15.csv"),
    index=False, float_format="%.17g"
)
df_rank = pd.DataFrame(rankings)
df_rank = df_rank.sort_values(
    ["variavel", "indice", "maximo_temporal"],
    ascending=[True, True, False], na_position="last"
)
df_rank["posicao"] = df_rank.groupby(["variavel", "indice"]).cumcount() + 1
df_rank.to_csv(
    os.path.join(path, "sobol_rankings_2e15.csv"),
    index=False, float_format="%.17g"
)