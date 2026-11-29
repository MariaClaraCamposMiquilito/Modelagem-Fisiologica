import numpy as np

dados = np.load("/mnt/c/Users/mique/Documents/Modelagem-Fisiologica/Codigos/Analise_Sensibilidade/Resultados_corte_var/diagnostico_2e15_sem_log.npz")

Y_V = dados["Y_V"]
Y_I = dados["Y_I"]
t_eval = dados["t_eval"]

var_V = np.var(Y_V, axis=0)
var_I = np.var(Y_I, axis=0)

for i, t in enumerate(t_eval):
    print(f"{t} | {var_V[i]:.6e} | {var_I[i]:.6e}")


"""
def primeira_var_baixa(variancias, limiar):

    pico = np.argmax(variancias)

    for j in range(pico + 1, len(variancias)):
        if variancias[j] <= limiar:
            return j

    return len(variancias)

# Testar diferentes limiares relativos
for fator in [1e-6, 1e-5, 1e-4, 1e-3, 1e-2]:

    print(f"\nLIMIAR RELATIVO: {fator:.0e}")

    for nome, variancias in [
        ("Viremia", var_V),
        ("Infectadas", var_I)
    ]:

        limiar = fator * np.max(variancias)

        corte = primeira_var_baixa(variancias, limiar)

        print(f"\n{nome}")
        print(f"Variância máxima: {np.max(variancias):.6e}")
        print(f"Limiar: {limiar:.6e}")
        print(f"Instantes mantidos: {corte - 1}")
        print("Dias mantidos:", np.round(t_eval[1:corte], 2))
        print("Dias descartados:", np.round(t_eval[corte:], 2))"""