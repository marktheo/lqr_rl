"""T2 - RL com estados continuos em tempo discreto.

Reproduz todos os numeros e figuras da apresentacao.
Planta: x_{k+1} = A x_k + B u_k, A = 1.1, B = 1
Recompensa: r(s, a) = -Q s^2 - R a^2, Q = R = 1, gamma = 0.9
Politica: pi(s) = -K s, K = 0.5
"""
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

A, B, Q, R, g, K = 1.1, 1.0, 1.0, 1.0, 0.9, 0.5
FIG = Path(__file__).resolve().parent.parent / "apresentacao" / "figuras"
FIG.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.size": 12, "axes.grid": True, "grid.alpha": 0.3})

# ---------------- Slide 1: politica e trajetoria ----------------
polo = A - B * K
x = polo ** np.arange(6) * 1.0
print("Slide 1")
print(f"  polo A-BK = {polo:.4f}")
print(f"  x_k (x0=1) = {np.round(x, 4)}")
print(f"  u_k        = {np.round(-K * x, 4)}")

# ---------------- Slide 2: valor por serie geometrica ----------------
rho = g * polo ** 2                       # razao da serie
P = (Q + R * K ** 2) / (1 - rho)


def v(s):
    return -P * s ** 2


# conferencia por soma truncada da serie (simulacao)
def retorno_simulado(s, N=400):
    xs, G = s, 0.0
    for j in range(N):
        u = -K * xs
        G += g ** j * (-Q * xs ** 2 - R * u ** 2)
        xs = A * xs + B * u
    return G


dle = g * polo ** 2 * P - P + Q + R * K ** 2
print("\nSlide 2")
print(f"  razao gamma(A-BK)^2 = {rho:.4f}  (< 1 -> serie converge)")
print(f"  P = {P:.6f}")
print(f"  v(1) = {v(1):.6f}, v(2) = {v(2):.6f}")
print(f"  retorno simulado s=2: {retorno_simulado(2):.6f}")
print(f"  residuo da DLE: {dle:.2e}")

# ---------------- Slide 3: funcao Q e matriz H ----------------
H = np.array([[Q + g * A ** 2 * P, g * A * B * P],
              [g * A * B * P, R + g * B ** 2 * P]])


def q(s, a):
    return -Q * s ** 2 - R * a ** 2 - g * P * (A * s + B * a) ** 2


def q_H(s, a):
    L = np.array([s, a])
    return -L @ H @ L


print("\nSlide 3")
print(f"  H = \n{np.round(H, 6)}")
print(f"  autovalores de H = {np.round(np.linalg.eigvalsh(H), 6)} (H > 0)")
print(f"  q(1, 0)    = {q(1, 0):.6f}  (forma H: {q_H(1, 0):.6f})")
print(f"  q(1, -0.5) = {q(1, -0.5):.6f}  = v(1) = {v(1):.6f}")
print(f"  q(2, 0)    = {q(2, 0):.6f}")

# ---------------- Slide 4: maximizacao e grade ----------------
K1 = H[1, 0] / H[1, 1]                    # a* = -K1 s
print("\nSlide 4")
print(f"  K1 = H21/H22 = {K1:.6f}  (= 0.9*P*1.1/(1+0.9P) = {g*P*A/(1+g*P):.6f})")
print(f"  d2q/da2 = -2 H22 = {-2*H[1,1]:.6f} < 0")
for s in (1, 2):
    a_star = -K1 * s
    print(f"  s={s}: a* = {a_star:.6f}, q(s,a*) = {q(s, a_star):.6f}, "
          f"v(s) = {v(s):.6f}, ganho = {q(s, a_star) - v(s):.6f}")

# otimo (MDARE) apenas como referencia
c = [g * B ** 2, R * (1 - g * A ** 2) - g * B ** 2 * Q, -Q * R]
Pstar = max(np.roots(c).real)
Kstar = g * A * B * Pstar / (R + g * B ** 2 * Pstar)
print(f"  referencia otima: P* = {Pstar:.6f}, K* = {Kstar:.6f}")

# acoes restritas a uma grade
print("  Grade de acoes (s = 1):")
grade_rows = []
for delta in (1.0, 0.5, 0.25, 0.1):
    grid = np.round(np.arange(-3, 3 + 1e-9, delta), 10)
    a_g = grid[np.argmax(q(1, grid))]
    perda = q(1, -K1) - q(1, a_g)
    cota = H[1, 1] * delta ** 2 / 4
    grade_rows.append((delta, a_g, q(1, a_g), perda, cota))
    print(f"    delta={delta:4}: a_grade={a_g:+.2f}, q={q(1,a_g):.6f}, "
          f"perda={perda:.6f}, cota H22*delta^2/4={cota:.6f}")
# perda exata = H22 (a - a*)^2
print(f"  verificacao perda = H22 (a-a*)^2 com a=-0.5: "
      f"{H[1,1]*(-0.5+K1)**2:.6f}")

# ---------------- Slide 5: aproximacao x tabela ----------------
# (a) parametrico: v(s) = -theta s^2 ajustado com 3 amostras em [0.2, 1]
s_tr = np.array([0.2, 0.6, 1.0])
y_tr = np.array([retorno_simulado(s) for s in s_tr])
theta = np.linalg.lstsq(-(s_tr ** 2)[:, None], y_tr, rcond=None)[0][0]
s_te = np.linspace(-3, 3, 601)
err_par = np.max(np.abs(-theta * s_te ** 2 - v(s_te)))
print("\nSlide 5")
print(f"  ajuste parametrico com 3 amostras: theta = {theta:.6f} (P = {P:.6f})")
print(f"  erro max em [-3,3] (fora da faixa de treino): {err_par:.2e}")

# (b) tabela: estados quantizados em N celulas de [-3,3], valor no centro
print("  Tabela (estado quantizado em [-3,3], valor do centro da celula):")
tab_rows = []
for N in (7, 13, 61):
    edges = np.linspace(-3, 3, N + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])
    idx = np.clip(np.digitize(s_te, edges) - 1, 0, N - 1)
    err_tab = np.max(np.abs(v(centers[idx]) - v(s_te)))
    s_out = 4.0
    tab_rows.append((N, err_tab))
    print(f"    N={N:3d} celulas: erro max = {err_tab:.4f}; "
          f"s=4 (fora da tabela) -> sem valor definido")
n_tab_Q = 61 * 61
print(f"  Q tabular 61x61 = {n_tab_Q} entradas vs 3 parametros de H")

# ---------------- Figuras ----------------
s = np.linspace(-3, 3, 601)
a = np.linspace(-3, 1.5, 451)

# fig1: trajetoria
fig, ax = plt.subplots(figsize=(5.5, 3.2))
k = np.arange(8)
ax.plot(k, polo ** k, "o-", label=r"$x_k$")
ax.plot(k, -K * polo ** k, "s--", label=r"$u_k=-0.5\,x_k$")
ax.plot(k, A ** k, ":", color="gray", label=r"malha aberta $1.1^k$")
ax.set_xlabel("k"); ax.set_ylim(-0.7, 2.2); ax.legend(fontsize=10)
fig.tight_layout(); fig.savefig(FIG / "trajetoria.pdf"); plt.close(fig)

# fig2: funcao valor
fig, ax = plt.subplots(figsize=(5.5, 3.2))
ax.plot(s, v(s), lw=2, label=r"$v^\pi(s)=-1.849\,s^2$")
for sp in (1, 2):
    ax.plot(sp, v(sp), "ko")
    ax.annotate(f"$v^\\pi({sp})={v(sp):.3f}$", (sp, v(sp)),
                textcoords="offset points", xytext=(-110, -5), fontsize=10)
ax.set_xlabel("s"); ax.legend(fontsize=10)
fig.tight_layout(); fig.savefig(FIG / "funcao_valor.pdf"); plt.close(fig)

# fig3: superficie Q (curvas de nivel)
S, Aa = np.meshgrid(np.linspace(-2.5, 2.5, 301), np.linspace(-2.5, 2.5, 301))
fig, ax = plt.subplots(figsize=(5.0, 3.6))
cs = ax.contourf(S, Aa, q(S, Aa), levels=25, cmap="viridis")
fig.colorbar(cs, ax=ax, label=r"$q^\pi(s,a)$")
sl = np.linspace(-2.5, 2.5, 10)
ax.plot(sl, -K * sl, "w--", lw=1.5, label=r"$a=\pi(s)=-0.5s$")
ax.plot(sl, -K1 * sl, "r-", lw=1.5, label=r"$a^*=-0.687s$")
ax.set_xlabel("s"); ax.set_ylabel("a"); ax.legend(fontsize=9, loc="upper right")
ax.set_ylim(-2.5, 2.5)
fig.tight_layout(); fig.savefig(FIG / "superficie_q.pdf"); plt.close(fig)

# fig4: cortes de Q para s = 1, 2 + grade
fig, ax = plt.subplots(figsize=(5.8, 3.4))
for sp, cor in ((1, "C0"), (2, "C1")):
    ax.plot(a, q(sp, a), color=cor, lw=2, label=f"$q^\\pi({sp},a)$")
    ax.plot(-K1 * sp, q(sp, -K1 * sp), "*", color=cor, ms=13)
    ax.plot(-K * sp, v(sp), "o", color=cor, mfc="white", ms=7)
grid = np.arange(-3, 1.5 + 1e-9, 0.5)
ax.plot(grid, q(1, grid), "x", color="k", ms=7, label=r"grade $\Delta=0.5$ (s=1)")
ax.plot([], [], "k*", label=r"máximo $a^*=-0.687s$")
ax.plot([], [], "ko", mfc="white", label=r"$a=\pi(s)$: $q=v^\pi(s)$")
ax.set_xlabel("a"); ax.set_ylim(-40, 0); ax.legend(fontsize=8.5, loc="lower center", ncol=2)
fig.tight_layout(); fig.savefig(FIG / "cortes_q.pdf"); plt.close(fig)

# fig5: parametrico x tabela
fig, ax = plt.subplots(figsize=(5.5, 3.2))
ax.plot(s, v(s), "k", lw=2, label="exato")
N = 7
edges = np.linspace(-3, 3, N + 1)
centers = 0.5 * (edges[:-1] + edges[1:])
idx = np.clip(np.digitize(s, edges) - 1, 0, N - 1)
ax.plot(s, v(centers[idx]), "C3", lw=1.5, label=f"tabela ({N} células)")
ax.plot(s, -theta * s ** 2, "C0--", lw=1.5, label=r"paramétrico $-\theta s^2$")
ax.plot(s_tr, y_tr, "C0o", label="3 amostras de treino")
ax.set_xlabel("s"); ax.legend(fontsize=9)
fig.tight_layout(); fig.savefig(FIG / "aproximacao.pdf"); plt.close(fig)

print(f"\nFiguras salvas em {FIG}")
