# Solvency Pricing and Catastrophic Reinsurance in Mutual Medical Risk Pools

**From the Square-Root Pooling Law to Compound-Poisson Stop-Loss Design**

---

## Abstract

Mutual health pools—such as university health funds (*obras sociales universitarias*), employer self-funded plans, and regional medical cooperatives—collect equal or rule-based monthly contributions from $N$ members to cover uncertain aggregate medical expenditures. When individual monthly healthcare spending has mean $X$ and standard deviation $Y$, setting the monthly contribution equal to the pure expected cost $X$ leaves the pool with roughly a $50\%$ probability of deficit in any given month and near-certain insolvency over time. This article develops a complete actuarial pricing framework for mutual medical pools in two stages. First, we derive the baseline single-month solvency contribution $B = X + z_{1-\alpha}\,Y/\sqrt{N}$ under the Central Limit Theorem and extend it to account for heavy medical right-skewness (via Cornish–Fisher Normal-Power expansions and Cantelli's distribution-free bound), multi-month surplus accumulation in an initial contingency reserve $R_0$ (via the Cramér–Lundberg diffusion approximation), systemic correlation $\rho > 0$ from epidemics or medical price shocks, and administrative expenses. Second, we introduce a sparse catastrophic treatment layer consisting of $n < N/1000$ annual cases requiring ultra-high-cost therapies $Z > 10{,}000\,X$ (such as oncology biologics, gene therapies, transplants, or prolonged intensive care). We show that although $n/N < 10^{-3}$ appears tiny, the product $(n/N)(Z/X)$ is of order unity—making the pure expected cost of catastrophic care comparable to routine care itself while breaking the Central Limit Theorem for pools with $N \lesssim 12{,}000$. Transferring this layer to an insurer via specific stop-loss reinsurance converts unmanageable Poisson jump ruin into a deterministic capitated premium $P_{\text{ins}}$ and restores Gaussian pooling for retained routine services. Finally, we analyze real-world contract frictions—attachment deductibles, coinsurance traps, coverage caps, and pay-and-reimburse cash-flow lags—through four worked numerical examples.

---

## 1. The Baseline Risk-Pooling Problem

Consider a population of $N$ covered individuals over a one-month accounting period. Let $C_1, C_2, \dots, C_N \ge 0$ denote each member's monthly medical expenditure, modeled initially as independent and identically distributed random variables with finite mean and standard deviation:

$$\mathbb{E}[C_i] = X, \qquad \text{SD}(C_i) = Y, \qquad i = 1, \dots, N.$$

Aggregate monthly expenditure is $T = \sum_{i=1}^N C_i$, and the realized monthly expenditure per member is $\bar{C} = T / N$. Under mutual independence across individuals, variances add linearly:

$$\mathbb{E}[T] = N X, \qquad \text{Var}(T) = N Y^2 \implies \sigma_T = \sqrt{N}\,Y.$$

Dividing by $N$ yields the first two moments of the realized per-capita cost:

$$\mathbb{E}[\bar{C}] = X, \qquad \sigma_{\bar{C}} = \frac{Y}{\sqrt{N}}.$$

### 1.1 Why Zero-Risk Pricing Is Impossible Without Benefit Caps

If individual medical costs have an unbounded (or extraordinarily high) upper support and the pool starts the month with zero prior reserve, **no finite monthly bill $B$ guarantees a $0\%$ shortfall probability**. Following collective risk theory (Lundberg, 1903; Cramér, 1930; Bowers et al., 1997), the administrator specifies a tolerated single-month shortfall probability $\alpha \in (0, 1)$—equivalently, a target confidence level $1 - \alpha$ (such as $95\%$, $99\%$, or $99.9\%$)—and requires:

$$\Pr(N B < T) = \Pr(\bar{C} > B) \le \alpha.$$

### 1.2 The Square-Root Pooling Formula (Central Limit Theorem)

When $N$ is sufficiently large relative to the skewness of $C_i$, the Central Limit Theorem (CLT) implies that $\bar{C}$ is approximately Normal, $\bar{C} \sim \mathcal{N}(X, Y^2/N)$. The minimum monthly bill per member achieving single-month confidence $1 - \alpha$ is therefore:

$$B = X + z_{1-\alpha}\,\frac{Y}{\sqrt{N}}$$

where $z_{1-\alpha} = \Phi^{-1}(1 - \alpha)$ is the one-sided standard normal quantile:

| Confidence Level ($1 - \alpha$) | Shortfall Tolerance ($\alpha$) | Expected Deficit Frequency | Standard Normal Quantile ($z_{1-\alpha}$) |
| :--- | :---: | :---: | :---: |
| **95.0%** | $5.0\%$ | $\approx 1$ month every $1.7$ years | $1.645$ |
| **99.0%** | $1.0\%$ | $\approx 1$ month every $8.3$ years | $2.326$ |
| **99.9%** | $0.1\%$ | $\approx 1$ month every $83.3$ years | $3.090$ |

In actuarial pricing, $X$ is the **pure risk premium** and $\Delta B = z_{1-\alpha}\,Y/\sqrt{N}$ is the **safety loading** (standard-deviation premium principle; Bowers et al., 1997). Expressed as a relative surcharge over the mean cost, the safety loading depends exclusively on the individual **coefficient of variation** $\text{CV} = Y/X$ and $\sqrt{N}$:

$$\theta = \frac{B - X}{X} = \frac{z_{1-\alpha}\,\text{CV}}{\sqrt{N}}.$$

Empirical studies of medical expenditure—most notably the RAND Health Insurance Experiment (Manning et al., 1987) and national expenditure concentration surveys (Berk & Monheit, 2001, showing that the top $1\%$ of patients account for roughly $27\%$ of total spending and the top $5\%$ for over $55\%$)—consistently find extreme individual dispersion, typically $\text{CV} = Y/X \in [3, 10]$. Consequently, small populations pay a severe small-pool volatility penalty, whereas large pools enjoy dramatic $\sqrt{N}$ risk compression.

---

## 2. Four Structural Corrections to Naive Normal Pooling

Pricing a real health pool solely via $B = X + z_{1-\alpha}\,Y/\sqrt{N}$ exposes the administrator to four classic insolvency mechanisms.

### 2.1 Heavy Right-Skewness and Distribution-Free Bounds

Because medical claims are non-negative and heavily concentrated in a thin upper tail, individual third central moments are large: $\gamma_1 = \mathbb{E}[(C_i - X)^3]/Y^3 \in [5, 40]$. While the skewness of the sample mean decays as $\gamma_{\bar{C}} = \gamma_1 / \sqrt{N}$, convergence to normality is slow when $\gamma_1 \gg 1$, causing $z_{1-\alpha}$ to underestimate upper-tail deficits.

1. **Cornish–Fisher (Normal-Power) Skewness Correction:** Retaining the leading $O(1/\sqrt{N})$ cumulant term of the Cornish–Fisher expansion (Cornish & Fisher, 1938; Bowers et al., 1997) replaces $z_{1-\alpha}$ with:
   $$z_{\text{CF}} \approx z_{1-\alpha} + \frac{\gamma_1}{6\sqrt{N}}\left(z_{1-\alpha}^2 - 1\right), \qquad B_{\text{CF}} = X + z_{\text{CF}}\,\frac{Y}{\sqrt{N}}.$$
2. **Cantelli's Distribution-Free Upper Bound:** When higher moments are unknown or untrusted, Cantelli's one-sided Chebyshev inequality (Cantelli, 1910) guarantees $\Pr(\bar{C} - X \ge k\,Y/\sqrt{N}) \le \frac{1}{1 + k^2}$ for **every** probability distribution with mean $X$ and standard deviation $Y$. Setting $\frac{1}{1+k^2} = \alpha$ gives the distribution-free safety multiplier:
   $$k_{\text{Cantelli}} = \sqrt{\frac{1 - \alpha}{\alpha}}, \qquad B_{\text{Cantelli}} = X + \sqrt{\frac{1 - \alpha}{\alpha}}\,\frac{Y}{\sqrt{N}}.$$
   At $\alpha = 1\%$, $k_{\text{Cantelli}} = \sqrt{99} \approx 9.950$ (compared with $z_{0.99} = 2.326$), illustrating the steep capital price of distribution-free guarantees when tail risk is uncapped.

### 2.2 Multi-Month Horizon and Contingency Reserves ($R_0$)

A bill calibrated for $99\%$ single-month safety with **zero carried reserve** still suffers a $1 - 0.99^{12} \approx 11.4\%$ probability of experiencing at least one deficit month over a 12-month fiscal year.

In practice, well-governed pools retain surpluses from below-average months inside an **initial contingency reserve fund $R_0 > 0$**. Let $S(t)$ denote the pool's reserve after $t$ months:

$$S(t) = R_0 + N B t - \sum_{m=1}^t T_m.$$

Each month adds expected drift $\mu_S = N(B - X) > 0$ with variance $\sigma_S^2 = N Y^2$. Under the Cramér–Lundberg diffusion (Brownian motion with drift) approximation (Cramér, 1930; Dickson, 2016), the probability $\psi(R_0)$ of **ultimate ruin**—that $S(t)$ *ever* falls below zero over an infinite horizon—is:

$$\psi(R_0) \approx \exp\!\left(-\frac{2\mu_S}{\sigma_S^2}\,R_0\right) = \exp\!\left(-\frac{2(B - X)R_0}{Y^2}\right).$$

Notice that $N$ cancels out when $R_0$ is expressed in absolute currency units. Requiring $\psi(R_0) \le \alpha$ yields the reserve-backed monthly bill:

$$B_{\text{res}} \approx X + \frac{\ln(1/\alpha)}{2 R_0}\,Y^2.$$

If the reserve is sized to $m$ months of expected aggregate routine spending, $R_0 = m N X$, the relative safety margin becomes:

$$\frac{B_{\text{res}} - X}{X} \approx \frac{\ln(1/\alpha)}{2 m N}\,\text{CV}^2.$$

Holding an explicit reserve fund improves the pool-size scaling of the ongoing monthly surcharge from **$O(\text{CV}/\sqrt{N})$ to $O(\text{CV}^2/N)$**—a dramatic reduction, *provided single claims cannot jump across $R_0$ in one step*.

### 2.3 Systemic Correlation ($\rho > 0$) Across Members

The $\sqrt{N}$ pooling law assumes members fall ill independently. Seasonal respiratory waves, epidemics, across-the-board provider fee negotiations, and imported pharmaceutical or exchange-rate shocks affect all members simultaneously. If monthly individual costs share an equicorrelation $\rho = \text{Corr}(C_i, C_j) > 0$ for $i \neq j$, aggregate variance becomes:

$$\text{Var}(T) = N Y^2 + N(N - 1)\rho Y^2 \implies \sigma_{\bar{C}} = Y\sqrt{\frac{1 - \rho}{N} + \rho}.$$

Consequently, the single-month bill becomes:

$$B_{\text{corr}} = X + z_{1-\alpha}\,Y\sqrt{\frac{1 - \rho}{N} + \rho}.$$

As $N \to \infty$, per-capita volatility **does not vanish**; it hits an irreducible systemic floor $\lim_{N\to\infty} \sigma_{\bar{C}} = \sqrt{\rho}\,Y$. Even $\rho = 0.01$ prevents per-person standard deviation from ever dropping below $0.10\,Y$, regardless of how large the population grows.

### 2.4 Administrative and Operating Costs

If pool administration entails a fixed monthly operating cost $A$ per member plus a proportional collection/management expense fraction $e \in [0, 1)$ of gross revenue, gross billing must satisfy $(1 - e)B_{\text{total}} - A = B$, giving:

$$B_{\text{total}} = \frac{B + A}{1 - e}.$$

---

## 3. Rare Catastrophic Treatments ($n < N/1000$, $Z > 10{,}000\,X$) and Stop-Loss Reinsurance

Suppose now that in addition to routine medical services, a small random number $n$ of members per year—with expected count $\bar{n} = \mathbb{E}[n] < N/1000$ (annual per-capita incidence $p_{\text{yr}} = \bar{n}/N < 10^{-3}$)—require ultra-high-cost treatments costing $Z$ per case, with $\mathbb{E}[Z] > 10{,}000\,X$, and that the administrator covers these cases through a **contract with an insurance company** (specific stop-loss or catastrophic disease reinsurance; Arrow, 1963, 1974; Borch, 1962; Klugman et al., 2019).

### 3.1 The Scale Paradox: Why Rare Catastrophic Cases Dominate Both Mean and Tail

It is tempting to assume that an event affecting fewer than $1$ in $1{,}000$ members per year has a minor budgetary impact. Dividing total annual expected catastrophic spending $\bar{n}\,\mathbb{E}[Z]$ across $12$ months and $N$ members proves the opposite:

$$\mu_{\text{cat}} = \frac{\bar{n}\,\mathbb{E}[Z]}{12\,N} = \frac{5}{6}\left(\frac{\bar{n}}{N/1000}\right)\left(\frac{\mathbb{E}[Z]}{10{,}000\,X}\right) X.$$

Because $10^{-3} \times 10^4 = 10$, **the low frequency and extreme severity multiply to order unity**:
- Near the boundary $\bar{n} \approx N/1000$ and $\mathbb{E}[Z] \approx 10{,}000\,X$, the pure expected monthly cost of catastrophic cases is $\frac{5}{6}X \approx 83.3\%$ of routine medical expenditure.
- Even at $\bar{n} = 0.5\,(N/1000)$ and $\mathbb{E}[Z] = 12{,}000\,X$, $\mu_{\text{cat}} = 0.50\,X$ (half as large as the entire routine healthcare budget).

Without reinsurance, monthly catastrophic arrivals follow a compound Poisson process $T_{\text{cat, mo}} = \sum_{j=1}^{K_{\text{mo}}} Z_j$ with arrival rate $\lambda_{\text{mo}} = \bar{n}/12 < N / 12{,}000$:
1. **CLT Breakdown:** For any pool with $N \le 12{,}000$, $\lambda_{\text{mo}} < 1$. Most months experience $K_{\text{mo}} = 0$ catastrophic claims, punctuated by discrete jumps of size $Z > 10{,}000\,X$. For $N < 10{,}000$, **a single catastrophic claim exceeds $100\%$ of the entire population's monthly routine budget $N X$**.
2. **Variance Explosion:** The per-person monthly variance contributed by uninsured catastrophic cases is $\text{Var}(C_{i,\text{cat}}) \approx \frac{\bar{n}}{12 N}\,\mathbb{E}[Z^2]$. At $\bar{n}/N = 5 \times 10^{-4}$ and $Z = 12{,}000\,X$, the catastrophic per-capita standard deviation alone is $\sqrt{4.17 \times 10^{-5}} \times 12{,}000\,X \approx \mathbf{77.5\,X}$—nearly twenty times larger than typical routine dispersion ($Y \approx 4\,X$).
3. **Diffusion Reserve Breakdown:** The Cramér–Lundberg diffusion reserve formula (Section 2.2) fails whenever a single jump $Z$ exceeds $R_0$; a $1$-month routine reserve ($R_0 = N X$) at $N = 5{,}000$ is wiped out $2.4\times$ over by a single $12{,}000\,X$ claim.

### 3.2 Pricing with a Full Catastrophic Insurance Contract

A commercial reinsurer aggregates catastrophic risk across hundreds of independent pools ($M \gg N$) and charges a deterministic monthly capitated premium per member:

$$P_{\text{ins}} = (1 + \eta)\,\frac{\bar{n}\,\mathbb{E}[Z]}{12\,N}$$

where $\eta > 0$ is the insurer's loading factor covering risk capital, underwriting expenses, and profit margin (typically $\eta \in [0.15, 0.40]$).

Arrow's (1974) deductible optimality theorem proves that transferring the extreme upper tail maximizes variance reduction per dollar of insurer loading $\eta$. Once catastrophic claims are ceded to the insurer, the pool's monthly bill per person $B$ (with zero prior reserve) takes one of two exact forms depending on how $(X, Y)$ were defined:

#### Formulation A: $(X, Y)$ represent routine medical costs (excluding catastrophic cases)
The insurer absorbs $100\%$ of the catastrophic variance, adding a deterministic premium $P_{\text{ins}}$ to the routine pooling formula:

$$B = X + (1 + \eta)\,\frac{\bar{n}\,\mathbb{E}[Z]}{12\,N} + z_{1-\alpha}\,\frac{Y}{\sqrt{N}}.$$

#### Formulation B: $(X, Y)$ were measured from all-in historical claims (already including $Z$)
If $(X, Y)$ were computed from historical accounting totals that included catastrophic treatments, the pure expected catastrophic cost $\mu_{\text{cat}}$ is already embedded inside $X$. Buying reinsurance therefore adds only the insurer's net commercial margin $\eta\,\mu_{\text{cat}}$ to the mean while stripping the catastrophic jump variance out of $Y$:

$$B = X + \eta\,\frac{\bar{n}\,\mathbb{E}[Z]}{12\,N} + z_{1-\alpha}\,\frac{Y_{\text{reg}}}{\sqrt{N}}, \qquad Y_{\text{reg}} \approx \sqrt{Y^2 - \frac{\bar{n}\,\mathbb{E}[Z^2]}{12\,N}}.$$

Moreover, once catastrophic jumps are removed, the multi-month reserve formula of Section 2.2 becomes structurally sound again:

$$B_{\text{res, ins}} \approx X_{\text{reg}} + P_{\text{ins}} + \frac{\ln(1/\alpha)}{2 R_0}\,Y_{\text{reg}}^2.$$

### 3.3 Contract Imperfections: Deductibles, Coinsurance, Caps, and Liquidity Lags

Real reinsurance treaties rarely provide frictionless, unlimited first-dollar indemnification (Klugman et al., 2019). Administrators must audit three contractual clauses:

1. **Attachment Deductible ($D$), Coinsurance ($c$), and Policy Limit ($L$):**
   Suppose on each catastrophic case of cost $Z$ (with $Z > D$), the insurer reimburses $I(Z) = \min\!\bigl(L,\; (1 - c)(Z - D)\bigr)$, leaving the pool with a retained per-case residual:
   $$R_Z = Z - I(Z) = D + c(Z - D) + \max\!\bigl(0,\; (1 - c)(Z - D) - L\bigr).$$
   The insurer's premium decreases to $P_{\text{ins}} = (1 + \eta)\frac{\bar{n}\,\mathbb{E}[I(Z)]}{12 N}$, while the pool retains expected cost $\frac{\bar{n}\,\mathbb{E}[R_Z]}{12 N}$.
   - *Modest attachment deductible ($D \sim 50\,X$, $c = 0$, $L = \infty$):* Because $R_Z = D$ is small compared to aggregate routine volatility $\sqrt{N}\,Y$, it blends smoothly into effective routine dispersion:
     $$Y_{\text{eff}} = \sqrt{Y^2 + \frac{\bar{n}\,\mathbb{E}[R_Z^2]}{12\,N}}.$$
   - *The coinsurance / cap trap ($c > 0$ or binding $L$):* Even a seemingly small **$c = 10\%$ coinsurance** on $Z = 12{,}000\,X$ leaves the pool with a discrete jump of $R_Z = 1{,}200\,X$ per case! For small or medium $N$ (where $\lambda_{\text{mo}} = \bar{n}/12 < 1$), Gaussian variance addition understates the jump risk; a zero-reserve pool must explicitly budget for up to $k_{1-\alpha}$ monthly Poisson arrivals—where $\Pr(\text{Poisson}(\bar{n}/12) \le k_{1-\alpha}) \ge 1 - \alpha$—adding $k_{1-\alpha}\,\mathbb{E}[R_Z]/N$ to the monthly bill (or holding $k_{1-\alpha}\,\mathbb{E}[R_Z]$ in liquid reserves).

2. **Reimbursement Timing Lag and Cash-Flow Insolvency ($\tau_{\text{lag}} > 0$):**
   Many stop-loss contracts operate on a **pay-and-reimburse** basis: the pool must pay the hospital or specialty pharmacy $Z > 10{,}000\,X$ upon invoicing and wait $\tau_{\text{lag}} \in [1, 3]$ months for insurer audit and reimbursement. Even when $B$ makes the pool **actuarially solvent on an accrual basis**, a single $12{,}000\,X$ outlay drains $2.4$ months of total routine revenue in a $5{,}000$-member pool, triggering immediate **liquidity default** if cash reserves are smaller than $Z$. Administrators must either:
   - Negotiate **direct insurer-to-provider settlement** ($\tau_{\text{lag}} = 0$) or simultaneous cash-call advances above threshold $D$, or
   - Maintain a dedicated working-capital reserve or revolving credit facility of size $L_{\text{cash}} \ge k_{1-\alpha}(\lambda_{\text{lag}})\,Z$, where $\lambda_{\text{lag}} = \bar{n}\,\tau_{\text{lag}}/12$ is the expected number of catastrophic arrivals during the reimbursement window.

3. **Experience-Rated Renewal Inflation:**
   Specialty biologics and gene therapies often inflate faster than routine medical care, and commercial reinsurers routinely re-price $\eta$ or $\bar{n}$ upward at annual renewal following an adverse cluster of claims. Multi-year budgeting requires indexing $P_{\text{ins}}$ separately from routine medical inflation.

---

## 4. Worked Numerical Examples

Throughout Examples 1–4, costs are expressed in standardized monetary units where baseline routine per-capita monthly cost is $X = 100$.

### Example 1: Routine Pool-Size Scaling and Skewness ($N = 100$ vs. $2{,}500$ vs. $100{,}000$)

Assume no catastrophic tier (or catastrophic care handled separately), routine mean $X = 100$, routine standard deviation $Y = 500$ ($\text{CV} = 5$), individual skewness $\gamma_1 = 15$, and target monthly confidence $1 - \alpha = 99\%$ ($z_{0.99} = 2.326$, Cantelli $k_{0.99} = 9.950$). We compare four pricing rules, including the diffusion reserve rule with $1$ month of routine budget held in reserve ($R_0 = N X$):

| Population ($N$) | CLT Normal Bill ($B$) | Skewness-Adjusted ($B_{\text{CF}}$) | Distribution-Free ($B_{\text{Cantelli}}$) | With 1-Month Reserve ($R_0 = N X$) |
| :--- | :---: | :---: | :---: | :---: |
| **$N = 100$** | $216.32$ (+116.3%) | $271.47$ (+171.5%) | $597.49$ (+497.5%) | $157.56$ (+57.6%) |
| **$N = 2{,}500$** | $123.26$ (+23.3%) | $125.47$ (+25.5%) | $199.50$ (+99.5%) | $102.30$ (+2.3%) |
| **$N = 100{,}000$** | $103.68$ (+3.7%) | $103.73$ (+3.7%) | $115.73$ (+15.7%) | $100.06$ (+0.06%) |

**Key takeaway:** At $N = 100$, skewness adds another $+55\%$ on top of an already punitive $+116\%$ CLT surcharge, making micro-pools unviable without external risk-sharing. At $N = 2{,}500$, holding a $1$-month contingency reserve ($R_0 = 250{,}000$) cuts the required monthly margin tenfold—from $+23.3\%$ ($123.26$) down to $+2.3\%$ ($102.30$).

---

### Example 2: Mid-Size University Pool ($N = 5{,}000$) With vs. Without Catastrophic Reinsurance

Consider a $5{,}000$-member mutual health pool with routine monthly mean $X = 100$ and routine SD $Y = 400$ ($\text{CV} = 4$). In addition, the population experiences $\bar{n} = 2.5$ catastrophic cases per year ($0.5$ cases per $1{,}000$ members/year, satisfying $n < N/1000 = 5$), each requiring treatment costing $Z = 12{,}000\,X = 1{,}200{,}000$. Target monthly confidence is $99\%$ ($\alpha = 1\%$). An insurer offers full catastrophic stop-loss coverage at loading $\eta = 25\%$.

1. **Pure catastrophic monthly cost per member:**
   $$\mu_{\text{cat}} = \frac{2.5 \times 1{,}200{,}000}{12 \times 5{,}000} = 50.00 \quad (50\% \text{ of routine } X).$$
2. **Uninsured benchmark (zero prior reserve):**
   Monthly catastrophic arrivals follow $K_{\text{mo}} \sim \text{Poisson}(\lambda_{\text{mo}} = 2.5/12 = 0.2083)$. The Poisson tail probabilities are $\Pr(K_{\text{mo}} = 0) = 81.19\%$, $\Pr(K_{\text{mo}} = 1) = 16.92\%$, and $\Pr(K_{\text{mo}} \ge 2) = 1.89\% > 1\%$. To be $99\%$ sure of covering single-month claims without reserves or reinsurance, the pool must survive **$K_{\text{mo}} = 2$ catastrophic cases in a single month** ($2{,}400{,}000$ total, or $480.00$ per member) plus routine claims ($113.16$ per member):
   $$B_{\text{uninsured}} \approx 113.16 + 480.00 = \mathbf{593.16}.$$
3. **With full catastrophic insurance ($\eta = 25\%$, zero prior reserve):**
   - Monthly insurance premium per member: $P_{\text{ins}} = 1.25 \times 50.00 = 62.50$.
   - Routine mean + $99\%$ CLT safety margin: $100 + 2.326 \times \frac{400}{\sqrt{5000}} = 100 + 13.16 = 113.16$.
   - **Total monthly bill:**
     $$B_{\text{insured}} = 113.16 + 62.50 = \mathbf{175.66}.$$
4. **With full catastrophic insurance PLUS a 1-month routine reserve ($R_0 = 500{,}000$):**
   - Because $Z$ is ceded to the insurer, no jump can breach $R_0$. Applying Section 2.2 ($\ln(100) \approx 4.605$):
     $$B_{\text{res, ins}} \approx 100 + 62.50 + \frac{4.605 \times 400^2}{2 \times 500{,}000} = 162.50 + 0.74 = \mathbf{163.24}.$$

**Key takeaway:** Paying the insurer's $12.50$/member commercial loading eliminates $417.50$/member in defensive capital surcharges, reducing the required $99\%$-safe bill by **$70.4\%$** (from $593.16$ to $175.66$, and further to $163.24$ when backed by a $1$-month routine reserve).

---

### Example 3: Contract Friction Stress Test (Deductible vs. Coinsurance vs. Liquidity Lag)

Using the $N = 5{,}000$ pool of Example 2, compare three realistic variations of the insurance contract ($\eta = 25\%$, zero prior reserve unless noted):

- **Variant A — Modest Attachment Deductible ($D = 50\,X = 5{,}000$, $c = 0\%$):**
  The pool pays the first $5{,}000$ of each $1{,}200{,}000$ catastrophic case ($0.42\%$ of $Z$), and the insurer pays $1{,}195{,}000$.
  - $P_{\text{ins}} = 1.25 \times \frac{2.5 \times 1{,}195{,}000}{60{,}000} = 62.24$; retained catastrophic mean $= 0.21$.
  - Effective routine SD: $Y_{\text{eff}} = \sqrt{400^2 + \frac{2.5 \times 5000^2}{60{,}000}} = \sqrt{160{,}000 + 1{,}042} = 401.30$ (adding only $+0.04$ to the $99\%$ safety margin).
  - Resulting $99\%$-safe bill: $B \approx 100.21 + 62.24 + 13.20 = \mathbf{175.65}$—slightly *cheaper* than first-dollar coverage ($175.66$) because avoiding the insurer's $25\%$ loading on the first $5{,}000$ saves more ($0.05$) than the tiny added volatility ($0.04$).
- **Variant B — The $10\%$ Coinsurance Trap ($D = 0$, $c = 10\%$):**
  The insurer pays $90\%$ ($1{,}080{,}000$, so $P_{\text{ins}} = 56.25$), leaving the pool with $R_Z = 120{,}000$ ($1{,}200\,X$) per catastrophic case. Because $\Pr(K_{\text{mo}} \ge 2) = 1.89\% > 1\%$, two cases in one month inflict a $240{,}000$ jump ($48.00$/member), pushing the zero-reserve $99\%$-safe bill up to $113.16 + 56.25 + 48.00 = \mathbf{217.41}$—adding $7.7\times$ more required capital buffer than the $6.25$ saved on the premium!
- **Variant C — Pay-and-Reimburse Liquidity Trap ($\tau_{\text{lag}} = 2$ months, $R_0 = 500{,}000$):**
  Suppose the pool holds $R_0 = 500{,}000$ ($1$ month of routine budget) and bills $B = 163.24$, which is actuarially solvent ($< 1\%$ long-run accrual ruin). However, the contract reimburses $Z = 1{,}200{,}000$ after a $\tau_{\text{lag}} = 2$-month audit delay. The **very first catastrophic arrival** requires an immediate $1{,}200{,}000$ cash disbursement against a $500{,}000$ cash balance—causing an immediate **$-700{,}000$ cash default** (occurring with probability $1 - e^{-2.5} = 91.8\%$ within the very first year!). Under a $2$-month reimbursement lag ($\lambda_{\text{lag}} = 2.5 \times 2/12 = 0.4167$), $99\%$ cash liquidity safety ($\Pr(\text{Poisson}(0.4167) \le 2) = 99.12\%$) requires a dedicated credit line or cash buffer of **$2 \times 1{,}200{,}000 = 2{,}400{,}000$** ($4.8$ months of routine spending) or switching to direct insurer-to-provider settlement.

---

### Example 4: Large Pool ($N = 100{,}000$) Under Systemic Correlation ($\rho = 0.015$)

Consider a large regional health fund of $N = 100{,}000$ members with routine $X = 100$, $Y = 400$, insured catastrophic layer $P_{\text{ins}} = 62.50$, and zero prior reserve at $99\%$ monthly confidence:
- **Under strict independence ($\rho = 0$):** $\sigma_{\bar{C}} = \frac{400}{\sqrt{100{,}000}} = 1.26$, so the routine safety margin is just $2.326 \times 1.26 = \mathbf{2.94}$ ($B = 165.44$).
- **Under mild systemic correlation ($\rho = 0.015$, e.g., winter epidemic or pharmaceutical price shock):**
  $$\sigma_{\bar{C}} = 400\sqrt{\frac{0.985}{100{,}000} + 0.015} = 400\sqrt{0.01500985} \approx \mathbf{49.01}.$$
  The required safety margin jumps $16.7\times$, from $2.94$ to $2.326 \times 49.01 = \mathbf{114.00}$ ($B = 276.50$). Large membership diversifies idiosyncratic illness ($1/\sqrt{N}$) but provides **zero diversification** against correlated macro-medical shocks ($\sqrt{\rho}\,Y$).

---

## 5. Executive Design Principles for Health Pool Administrators

1. **Separate the risk architecture into three distinct layers:**
   - **Idiosyncratic routine care** $\to$ self-insure via the $\sqrt{N}$ pooling law, backed by a $1\text{–}2$ month contingency reserve $R_0$ so ongoing margins scale as $1/N$ rather than $1/\sqrt{N}$.
   - **Sparse catastrophic treatments ($Z \gg N X$)** $\to$ transfer via **specific stop-loss reinsurance** with a modest fixed attachment deductible $D$, **avoiding percentage coinsurance ($c > 0$) and low policy caps ($L$)**.
   - **Systemic/correlated inflation ($\rho > 0$)** $\to$ address via automatic contribution indexation (e.g., wage-linked contributions or quarterly medical-CPI adjustments) plus aggregate stop-loss protection.
2. **Eliminate reimbursement-lag cash defaults:** Mandate **direct settlement** (insurer pays high-cost drug suppliers or hospitals directly above attachment point $D$) or secure a committed credit line sized to the $99\%$ Poisson arrival count over the reimbursement window.

---

## Bibliography

1. **Arrow, K. J. (1963).** Uncertainty and the welfare economics of medical care. *The American Economic Review*, 53(5), 941–973. [https://www.jstor.org/stable/1812044](https://www.jstor.org/stable/1812044) (Reprinted in *Bulletin of the World Health Organization*, 2004, 82(2), 141–149; PMCID: PMC2585909).
2. **Arrow, K. J. (1974).** Optimal insurance and generalized deductibles. *Scandinavian Actuarial Journal*, 1974(1), 1–42. [https://doi.org/10.1080/03461238.1974.10408659](https://doi.org/10.1080/03461238.1974.10408659)
3. **Berk, M. L., & Monheit, A. C. (2001).** The concentration of health care expenditures, revisited. *Health Affairs*, 20(2), 9–18. [https://doi.org/10.1377/hlthaff.20.2.9](https://doi.org/10.1377/hlthaff.20.2.9)
4. **Borch, K. (1962).** Equilibrium in a reinsurance market. *Econometrica*, 30(3), 424–444.
5. **Bowers, N. L., Gerber, H. U., Hickman, J. C., Jones, D. A., & Nesbitt, C. J. (1997).** *Actuarial Mathematics* (2nd ed.). Schaumburg, IL: Society of Actuaries. ISBN 978-0-938959-46-5.
6. **Cantelli, F. P. (1910).** Intorno ad un teorema fondamentale della teoria del rischio. *Bollettino dell'Associazione degli Attuari Italiani*, 1–23.
7. **Cornish, E. A., & Fisher, R. A. (1938).** Moments and cumulants in the specification of distributions. *Revue de l'Institut International de Statistique / Review of the International Statistical Institute*, 5(4), 307–320. [https://doi.org/10.2307/1400905](https://doi.org/10.2307/1400905)
8. **Cramér, H. (1930).** *On the Mathematical Theory of Risk*. Skandia Jubilee Volume. Stockholm: Centraltryckeriet.
9. **Dickson, D. C. M. (2016).** *Insurance Risk and Ruin* (2nd ed.). Cambridge: Cambridge University Press. ISBN 978-1-107-15460-5. [https://doi.org/10.1017/9781316650776](https://doi.org/10.1017/9781316650776)
10. **Klugman, S. A., Panjer, H. H., & Willmot, G. E. (2019).** *Loss Models: From Data to Decisions* (5th ed.). Hoboken, NJ: John Wiley & Sons. ISBN 978-1-119-52375-8.
11. **Lundberg, F. (1903).** *I. Approximerad Framställning af Sannolikhetsfunktionen. II. Återförsäkring af Kollektivrisker* (Doctoral dissertation, Uppsala University). Uppsala: Almqvist & Wiksell.
12. **Manning, W. G., Newhouse, J. P., Duan, N., Keeler, E. B., Leibowitz, A., & Marquis, M. S. (1987).** Health insurance and the demand for medical care: Evidence from a randomized experiment. *The American Economic Review*, 77(3), 251–277.
