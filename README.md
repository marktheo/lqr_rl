# T2 — RL com estados contínuos em tempo discreto

Resolução organizada do trabalho T2 do documento *TrabalhosLQR_RL.pdf*.

- Apresentação: [apresentacao/main.pdf](apresentacao/main.pdf) (fonte LaTeX em [apresentacao/main.tex](apresentacao/main.tex))
- Código: [python/t2_rl_continuo.py](python/t2_rl_continuo.py), que reproduz todos os números e gera as figuras em `apresentacao/figuras/`

---

## 1. Requisitos levantados pelo professor

### 1.1 Orientações gerais (valem para todos os trabalhos)

| Requisito | Como foi atendido |
|---|---|
| Exatamente **cinco slides de conteúdo**, incluindo o exemplo numérico e as conclusões | Slides 1–5 (fora deles: capa, "Obrigado" e fontes) |
| Reproduzir os cálculos | Script Python recalcula cada número; todos conferem com o PDF |
| Explicar hipóteses e limitações | Slide 2 (desconto × estabilidade), slide 4 (melhoria ≠ ótimo), slide 5 (conclusões) |
| Justificar cada passagem, sem só copiar fórmulas | Deduções passo a passo nas seções 3 a 7 abaixo |
| Interpretar os resultados em termos de controle | Polo de malha fechada, esforço de controle, estabilidade e ganho |
| Entregar o código utilizado | `python/t2_rl_continuo.py` (e `matlab/LQR_LR_tema_2.m`) |
| Indicar as fontes consultadas | Slide "Fontes consultadas" e seção 10 |
| Exemplos SISO, um estado, uma entrada, regulação da origem | Planta comum $x_{k+1}=1.1x_k+u_k$ |
| Dividir a apresentação entre os dois alunos | Sugestão na seção 9 |

### 1.2 Requisitos específicos do T2

**Objetivo e pesquisa:**
- Políticas e funções valor em $\mathbb{R}$ → slides 1 e 2
- Representação paramétrica → slides 2, 3 e 5
- Diferença entre ação contínua e discreta → slides 1 e 4 (grade de ações)
- Aproximação de funções e generalização → slide 5
- **A ação inicial de $q^\pi$ é livre; em $v^\pi$ a política é seguida desde o início** → slides 2 e 3

**Tarefas do exemplo resolvido:**
- Comparar graficamente a função valor e os cortes da função Q para $s=1,2$ → figuras `funcao_valor.pdf` e `cortes_q.pdf`
- Investigar o que muda ao restringir as ações a uma grade → slide 4 (tabela e seção 6.3)

**Roteiro dos cinco slides:**
1. Tempo discreto e espaços contínuos; política
2. Retorno e valor por série geométrica
3. Função Q como superfície quadrática
4. Maximização em relação à ação e gráficos
5. Aproximação de funções e comparação com tabelas

---

## 2. Dados do problema

| Símbolo | Valor | Significado |
|---|---|---|
| $A$ | 1.1 | dinâmica da planta (instável em malha aberta, $\lvert A\rvert>1$) |
| $B$ | 1 | ganho da entrada |
| $Q$, $R$ | 1, 1 | pesos de estado e de ação na recompensa |
| $\gamma$ | 0.9 | desconto por amostra |
| $K$ | 0.5 | ganho da política avaliada, $\pi(s)=-Ks$ |

Notação: $s=x_k$, $a=u_k$, $s'=x_{k+1}$, recompensa $r(s,a)=-Qs^2-Ra^2$.

---

## 3. Slide 1: tempo discreto, espaços contínuos e política

**Ideia central:** o tempo $k$ é discreto (inteiro), mas o estado e a ação são **números reais**. Discretizar o tempo não é o mesmo que quantizar o estado. Esta é a diferença para o T1 (RL tabular), em que $S$ e $\mathcal{A}$ são conjuntos finitos.

**Malha fechada sob a política:**
$$x_{k+1} = Ax_k + B(-Kx_k) = (A-BK)x_k = 0.6\,x_k$$

- Polo de malha fechada $0.6$: estável, pois $|0.6|<1$.
- Para $x_0=1$: $x = 1,\ 0.6,\ 0.36,\ 0.216,\ 0.1296,\dots$ e $u = -0.5,\ -0.3,\ -0.18,\ -0.108,\dots$
- Em malha aberta ($u=0$), $x_k = 1.1^k$ diverge.

**Interpretação:** um único número ($K$) define a ação para **infinitos** estados. Esta já é uma representação paramétrica da política, em contraste com uma tabela estado → ação.

Figura: `trajetoria.pdf`.

---

## 4. Slide 2: retorno e valor por série geométrica

**Passo 1, trajetória sob $\pi$:** a partir de $x_k=s$, temos $x_{k+j}=0.6^j s$ e $u_{k+j}=-0.5\,x_{k+j}$.

**Passo 2, recompensa em cada instante:**
$$r_{k+j} = -x_{k+j}^2 - u_{k+j}^2 = -(1+0.5^2)\,0.6^{2j}s^2 = -1.25\cdot 0.36^j s^2$$

**Passo 3, somar com desconto:**
$$v^\pi(s) = \sum_{j=0}^{\infty}\gamma^j r_{k+j} = -1.25\,s^2\sum_{j=0}^{\infty}(0.9\cdot 0.36)^j = -1.25\,s^2\sum_{j=0}^{\infty}0.324^j$$

**Passo 4, série geométrica:** converge porque a razão é $0.324<1$:
$$v^\pi(s) = -Ps^2,\qquad P = \frac{Q+RK^2}{1-\gamma(A-BK)^2} = \frac{1.25}{0.676} = 1.849112$$

**Valores:** $v^\pi(1)=-1.849112$ e $v^\pi(2)=-4P=-7.396450$. O custo futuro a partir de $s=2$ é $7.396$. Conferido por simulação: somando 400 passos da trajetória, obtém-se $-7.396450$.

**Forma recursiva (Bellman) e DLE:** substituindo $v^\pi=-Ps^2$ em $v^\pi(s)=r(s,\pi(s))+\gamma v^\pi(s')$ e cancelando $s^2$:
$$\gamma(A-BK)^2P - P + Q + RK^2 = 0$$
Esta é a equação de Lyapunov discreta (DLE) escalar. Ela é **linear em $P$**, pois $K$ é conhecido. O resíduo numérico é 0.

**Hipótese/limitação importante:** custo descontado finito exige $\gamma(A-BK)^2<1$, o que **não** é o mesmo que estabilidade física ($|A-BK|<1$). Contraexemplo: $K=0$ e $\gamma=0.5$ dão $0.5\cdot1.21=0.605<1$ (custo finito), mas $x_k=1.1^k$ cresce.

Figura: `funcao_valor.pdf`.

---

## 5. Slide 3: função Q como superfície quadrática

**Diferença conceitual exigida pelo professor:**
- Em $v^\pi(s)$, a política é seguida **desde o primeiro instante**.
- Em $q^\pi(s,a)$, a **primeira ação $a$ é livre** (qualquer real), e $\pi$ só é aplicada a partir de $k+1$.

**Dedução:** após a ação livre, o próximo estado é $s'=1.1s+a$, e daí em diante vale $v^\pi$:
$$q^\pi(s,a) = r(s,a) + \gamma v^\pi(s') = -s^2 - a^2 - 0.9P(1.1s+a)^2$$

**Forma matricial:** expandindo $(1.1s+a)^2 = 1.21s^2 + 2.2sa + a^2$ e agrupando os termos em $s^2$, $sa$ e $a^2$:
$$q^\pi(s,a) = -\begin{bmatrix}s\\a\end{bmatrix}^T H\begin{bmatrix}s\\a\end{bmatrix},\quad H=\begin{bmatrix}Q+\gamma A^2P & \gamma ABP\\ \gamma ABP & R+\gamma B^2P\end{bmatrix}=\begin{bmatrix}3.013683 & 1.830621\\ 1.830621 & 2.664201\end{bmatrix}$$

**Verificações:**
- $q^\pi(1,0) = -3.013683 = -H_{11}$
- $q^\pi(1,-0.5) = -1.849112 = v^\pi(1)$. Escolher $a=\pi(s)$ faz as duas trajetórias coincidirem desde o início, logo $v^\pi(s)=q^\pi(s,\pi(s))$.
- $q^\pi(2,0) = -12.054734$
- Autovalores de $H$: $1$ e $4.677885$, ambos positivos ⇒ $H\succ0$ ⇒ $q^\pi$ é um **parabolóide côncavo** em $(s,a)$.

**Representação paramétrica:** $v^\pi$ tem 1 parâmetro ($P$); $q^\pi$ tem 3 parâmetros independentes ($H_{11}$, $H_{12}$, $H_{22}$). Esse é o preço de poder avaliar ações diferentes da política.

Figura: `superficie_q.pdf` (curvas de nível de $q^\pi$ com a reta da política atual e a reta da ação maximizante).

---

## 6. Slide 4: maximização em relação à ação

### 6.1 Ação maximizante

Derivando em $a$ e igualando a zero:
$$\frac{\partial q^\pi}{\partial a} = -2a - 2(0.9P)(1.1s+a) = 0 \;\Rightarrow\; a^* = -\frac{0.9P\cdot1.1}{1+0.9P}\,s = -\frac{H_{21}}{H_{22}}\,s = -0.687118\,s$$

- Segunda derivada: $\partial^2q^\pi/\partial a^2 = -2H_{22} = -5.328 < 0$ ⇒ **máximo único**.
- Como $a^*$ é linear em $s$, a nova política continua do tipo $-K^1s$, com $K^1=0.687118$.

### 6.2 Melhoria ≠ ótimo

| $s$ | $a^*$ | $q^\pi(s,a^*)$ | $v^\pi(s)$ | ganho |
|---|---|---|---|---|
| 1 | −0.687118 | −1.755830 | −1.849112 | 0.093282 |
| 2 | −1.374237 | −7.023320 | −7.396450 | 0.373129 |

Trocar só a **primeira ação** já melhora o retorno; isto é um passo de **melhoria de política**. Não é ainda a política ótima: pela MDARE, $P^*=1.738141$ e $K^*=0.671038 \neq 0.687118$. Repetir avaliação + melhoria (iteração de política, seção 1.5 do PDF) converge para $K^*$ em cerca de 3 iterações.

### 6.3 Ações restritas a uma grade (tarefa pedida)

Como $q^\pi$ é quadrática em $a$, a perda ao usar uma ação $a$ no lugar de $a^*$ é exatamente:
$$q^\pi(s,a^*) - q^\pi(s,a) = H_{22}(a-a^*)^2 \le H_{22}\frac{\Delta^2}{4}$$
O limite vale porque, numa grade de passo $\Delta$, a ação mais próxima está a no máximo $\Delta/2$ de $a^*$. Para $s=1$:

| Passo $\Delta$ | Melhor ação da grade | Perda | Limite $H_{22}\Delta^2/4$ |
|---|---|---|---|
| 1.0 | −1.00 | 0.260812 | 0.666050 |
| 0.5 | −0.50 | 0.093282 | 0.166513 |
| 0.25 | −0.75 | 0.010535 | 0.041628 |
| 0.1 | −0.70 | 0.000442 | 0.006661 |

**Achado:** com $\Delta=0.5$, a melhor ação da grade é $a=-0.5=\pi(1)$, ou seja, a perda é exatamente o ganho que a melhoria traria (0.093282) e a **melhoria de política trava**: a política gulosa na grade é a própria política atual. A perda cai com $\Delta^2$, mas uma grade grossa pode impedir o aprendizado de progredir.

Figura: `cortes_q.pdf` (cortes $s=1$ e $s=2$, máximo ★, ponto da política ○ e pontos da grade ×).

---

## 7. Slide 5: aproximação de funções × tabelas e conclusões

### 7.1 Aproximação paramétrica (generaliza)

Ajuste por mínimos quadrados de $\hat v(s)=-\theta s^2$ usando apenas 3 retornos simulados em $s\in\{0.2,\,0.6,\,1.0\}$:
- $\theta = 1.849112 = P$
- Erro máximo em $[-3,3]$ ≈ $5\times10^{-15}$, inclusive em estados **fora** da faixa de treino.

### 7.2 Tabela (quantização do estado)

Estado quantizado em $N$ células em $[-3,3]$, usando o valor do centro da célula:

| Células | Erro máx. de $v^\pi$ | Tamanho de $q^\pi$ tabular (estado × ação) |
|---|---|---|
| 7 | 4.42 | 49 entradas |
| 13 | 2.46 | 169 entradas |
| 61 | 0.54 | 3721 entradas |

- O erro cai devagar e o número de entradas cresce com o quadrado da resolução (estado × ação).
- Para $s=4$ (fora da tabela) não há valor definido: **não há generalização**.

Figura: `aproximacao.pdf`.

### 7.3 Conclusões

1. Em tempo discreto com estado e ação contínuos, não dá para tabelar; usa-se uma **representação paramétrica**.
2. No problema linear-quadrático a forma quadrática é **exata**: $P$ (1 parâmetro) descreve $v^\pi$ e $H$ (3 parâmetros) descreve $q^\pi$.
3. A maximização de $q^\pi$ em $a$ tem solução fechada $a^*=-(H_{21}/H_{22})s$, sem precisar de $A$ e $B$ se $H$ for conhecido. É a base dos métodos sem modelo (T7, T8).
4. Ações em grade introduzem perda $H_{22}(a-a^*)^2$ e podem travar a melhoria.

### 7.4 Hipóteses e limitações

- Modelo linear, conhecido e **determinístico**; sem ruído nem perturbação ($d=0$).
- Sem restrições de entrada ou estado (o LQR não trata restrições rígidas).
- O erro nulo da aproximação acontece porque a base $s^2$ **contém** a solução. Com uma planta não linear haveria erro de aproximação e seria preciso escolher bases ou redes.
- Com $\gamma<1$, custo finito não garante estabilidade: é preciso verificar $|A-BK|<1$ à parte.
- O passo de melhoria dá $K^1$, não $K^*$; é preciso iterar.

---

## 8. Código e figuras

**Executar:** `python3 python/t2_rl_continuo.py`

O script imprime todos os números das seções 3 a 7 e salva em `apresentacao/figuras/`:

| Arquivo | Slide | Conteúdo |
|---|---|---|
| `trajetoria.pdf` | 1 | $x_k$, $u_k$ em malha fechada e malha aberta |
| `funcao_valor.pdf` | 2 | $v^\pi(s)=-1.849s^2$ com $v^\pi(1)$ e $v^\pi(2)$ |
| `superficie_q.pdf` | 3 | curvas de nível de $q^\pi(s,a)$ |
| `cortes_q.pdf` | 4 | cortes $s=1,2$, máximo e grade $\Delta=0.5$ |
| `aproximacao.pdf` | 5 | exato × tabela (7 células) × paramétrico |

**Compilar a apresentação:** em `apresentacao/`, rodar `pdflatex main.tex` duas vezes (tema Beamer *metropolis*).

O script MATLAB original (`matlab/LQR_LR_tema_2.m`) gera $v^\pi$ e os cortes $q^\pi(1,a)$ e $q^\pi(2,a)$, que equivalem às figuras dos slides 2 e 4.

### 8.1 Slide extra: Simulação no MATLAB

Este slide, feito com o script da Helena, vem depois do slide 5 e usa as figuras de `matlab/` diretamente (`\graphicspath` inclui `../matlab/`). Valores avaliados em malhas com passo 0,01:

| Figura | O que representa | Valores marcados | Valor analítico |
|---|---|---|---|
| `funcao_valor.jpeg` | $v^\pi(s)=-Ps^2$, $s\in[-3,3]$: parábola côncava com máximo (zero) na origem | $v^\pi(1)=-1.84911$, $v^\pi(2)=-7.39645$ | iguais (slide 2) |
| `funcao_q1.jpeg` | corte $q^\pi(1,a)$, $a\in[-3,1]$: primeira ação livre | máximo em $a=-0.69$, $q=-1.75585$ | $a^*=-0.687118$, $q=-1.755830$ |
| `funcao_q2.jpeg` | corte $q^\pi(2,a)$ | máximo em $a=-1.37$, $q=-7.02337$ | $a^*=-1.374237$, $q=-7.023320$ |

A pequena diferença no máximo vem da malha de 0,01 em $a$. O máximo de $q^\pi$ fica acima de $v^\pi(s)$, que é obtido com a ação da política ($a=-0.5s$). A ação maximizante dobra quando $s$ dobra ($a^*=-0.687s$, linear no estado), então a política melhorada continua sendo um ganho linear.

> Atenção: as orientações gerais pedem **exatamente cinco slides de conteúdo**. Este slide passa a ser um sexto, a menos que seja tratado como material complementar.

---

## 9. Sugestão de divisão entre a dupla

- **Aluno 1:** slides 1 e 2 (formulação, política, série geométrica e DLE) e metade do slide 5 (conclusões).
- **Aluno 2:** slides 3 e 4 (função Q, matriz H, maximização e grade) e metade do slide 5 (aproximação × tabela).

---

## 10. Fontes consultadas

- Resende, T. S.; Angelo, M. M.; Peixoto, A. J. *Linear Trajectory Tracking with Integral Action based on Reinforcement Learning*. SBAI, 2025, Seção 3.
- Sutton, R. S.; Barto, A. G. *Reinforcement Learning: An Introduction*. 2ª ed., MIT Press, 2018 (caps. 3, 4 e 9: MDPs, programação dinâmica e aproximação de funções).
- Bradtke, S. J.; Ydstie, B. E.; Barto, A. G. Adaptive linear quadratic control using policy iteration. ACC, 1994.
- Lewis, F. L.; Vrabie, D.; Syrmos, V. L. *Optimal Control*. 3ª ed., Wiley, 2012.
- Bertsekas, D. P. *Dynamic Programming and Optimal Control*. Athena Scientific.
- Material da disciplina: *Aprendizado por Reforço e Controle Ótimo LQR — Dez trabalhos de pesquisa para duplas*.

---

## 11. Pendências

- [x] Preencher o nome da dupla na capa (`\author{...}` em `apresentacao/main.tex`)
- [ ] Revisar o conteúdo e o tempo de fala de cada slide
- [ ] (Opcional) Atualizar o script MATLAB para gerar também a superfície Q, a grade e a comparação com a tabela
