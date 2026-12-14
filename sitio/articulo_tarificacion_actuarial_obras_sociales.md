# Tarificación de Solvencia y Reaseguro Catastrófico en Fondos Solidarios de Salud

**De la Ley de Mancomunación de la Raíz Cuadrada al Diseño de Contratos Stop-Loss bajo Procesos de Poisson Compuestos**

---

## Resumen

Los fondos mutuales y solidarios de salud —tales como las *obras sociales universitarias*, las mutuales regionales y los planes de salud autofinanciados— recaudan aportes mensuales de $N$ afiliados para cubrir gastos médicos agregados intrínsecamente aleatorios. Cuando el gasto médico mensual individual presenta una media $X$ y una desviación estándar $Y$, fijar la cuota mensual exactamente igual al costo esperado puro $X$ expone a la entidad a una probabilidad cercana al $50\%$ de déficit en cualquier mes dado y a una insolvencia casi segura en el mediano plazo. Este artículo desarrolla un marco actuarial integral en dos etapas. Primero, derivamos la cuota mensual de solvencia para un mes aislado $B = X + z_{1-\alpha}\,Y/\sqrt{N}$ mediante el Teorema Central del Límite y la extendemos para incorporar la fuerte asimetría positiva del gasto sanitario (mediante la expansión de Cornish–Fisher y la cota libre de distribución de Cantelli), la acumulación intertemporal de superávits en una reserva inicial de contingencia $R_0$ (mediante la aproximación de difusión de Cramér–Lundberg), la correlación sistémica $\rho > 0$ generada por epidemias o saltos inflacionarios/cambiarios, y los gastos administrativos. Segundo, incorporamos un estrato de prestaciones catastróficas de baja frecuencia ($n < N/1000$ casos anuales) y altísimo costo ($Z > 10{,}000\,X$ por tratamiento, como medicamentos biológicos oncológicos, terapias génicas, trasplantes o cuidados intensivos prolongados). Demostramos que, aunque la incidencia $n/N < 10^{-3}$ parezca ínfima, el producto $(n/N)(Z/X)$ es de orden unidad —haciendo que el valor esperado puro de estos pocos casos sea comparable al gasto prestacional corriente $X$, al tiempo que destruye la validez del Teorema Central del Límite en poblaciones con $N \lesssim 12{,}000$. La transferencia de este estrato a una compañía aseguradora mediante un contrato de reaseguro *stop-loss* específico convierte saltos discretos de ruina de Poisson en una prima capitada determinista $P_{\text{seg}}$ y restituye el comportamiento gaussiano del riesgo retenido. Finalmente, evaluamos las fricciones contractuales reales —franquicias de adjunción, trampas de coseguro porcentual, topes de cobertura y descalces financieros por pago y reintegro diferido— a través de cuatro ejemplos numéricos detallados.

---

## 1. El Problema Fundamental de Mancomunación del Riesgo

Consideremos una población de $N$ afiliados durante un período contable de un mes. Sean $C_1, C_2, \dots, C_N \ge 0$ los costos médicos mensuales individuales, modelados inicialmente como variables aleatorias independientes e idénticamente distribuidas con media y desviación estándar finitas:

$$\mathbb{E}[C_i] = X, \qquad \text{DE}(C_i) = Y, \qquad i = 1, \dots, N.$$

El gasto mensual total es $T = \sum_{i=1}^N C_i$ y el gasto mensual realizado por afiliado es $\bar{C} = T / N$. Bajo independencia mutua entre individuos, las varianzas se suman linealmente:

$$\mathbb{E}[T] = N X, \qquad \text{Var}(T) = N Y^2 \implies \sigma_T = \sqrt{N}\,Y.$$

Dividiendo por $N$, obtenemos la media y la desviación estándar del costo mensual per cápita:

$$\mathbb{E}[\bar{C}] = X, \qquad \sigma_{\bar{C}} = \frac{Y}{\sqrt{N}}.$$

### 1.1 Imposibilidad de Garantía Absoluta (100%) sin Topes Prestacionales

Mientras las prestaciones médicas carezcan de un tope máximo estricto y el administrador inicie el mes sin reservas previas, **ninguna cuota mensual finita $B$ garantiza una probabilidad exactamente nula ($0\%$) de quedarse sin fondos**. Siguiendo la teoría colectiva del riesgo (Lundberg, 1903; Cramér, 1930; Bowers et al., 1997), la administración debe definir una probabilidad máxima tolerable de déficit mensual $\alpha \in (0, 1)$ —o equivalentemente un nivel de confianza $1 - \alpha$ (por ejemplo, $95\%$, $99\%$ o $99.9\%$)— exigiendo:

$$\Pr(N B < T) = \Pr(\bar{C} > B) \le \alpha.$$

### 1.2 La Ley de la Raíz Cuadrada (Teorema Central del Límite)

Para $N$ suficientemente grande respecto de la asimetría individual, el Teorema Central del Límite (TCL) implica que $\bar{C}$ se distribuye aproximadamente como una Normal $\mathcal{N}(X, Y^2/N)$. La cuota mensual mínima por afiliado para alcanzar una confianza mensual $1 - \alpha$ es:

$$B = X + z_{1-\alpha}\,\frac{Y}{\sqrt{N}}$$

donde $z_{1-\alpha} = \Phi^{-1}(1 - \alpha)$ es el cuantil unilateral de la distribución normal estándar:

| Nivel de Confianza ($1 - \alpha$) | Tolerancia de Déficit ($\alpha$) | Frecuencia Esperada de Déficit | Cuantil Normal ($z_{1-\alpha}$) |
| :--- | :---: | :---: | :---: |
| **95.0%** | $5.0\%$ | $\approx 1$ mes cada $1.7$ años | $1.645$ |
| **99.0%** | $1.0\%$ | $\approx 1$ mes cada $8.3$ años | $2.326$ |
| **99.9%** | $0.1\%$ | $\approx 1$ mes cada $83.3$ años | $3.090$ |

En terminología actuarial, $X$ es la **prima pura de riesgo** y $\Delta B = z_{1-\alpha}\,Y/\sqrt{N}$ es el **recargo de seguridad** (principio de prima por desviación estándar; Bowers et al., 1997). Expresado como porcentaje sobre el gasto medio, el recargo depende únicamente del **coeficiente de variación** individual $\text{CV} = Y/X$ y de $\sqrt{N}$:

$$\theta = \frac{B - X}{X} = \frac{z_{1-\alpha}\,\text{CV}}{\sqrt{N}}.$$

Los estudios empíricos sobre gasto en salud —como el Experimento de Seguros de Salud de RAND (Manning et al., 1987) y los relevamientos de concentración del gasto médico (Berk & Monheit, 2001, donde el $1\%$ de los pacientes concentra cerca del $27\%$ del gasto total y el $5\%$ supera el $55\%$)— documentan dispersiones individuales sumamente elevadas, típicamente $\text{CV} = Y/X \in [3, 10]$. Ello impone una severa penalidad de escala a los padrones pequeños y una compresión del riesgo proporcional a $1/\sqrt{N}$ en padrones numerosos.

---

## 2. Cuatro Correcciones Estructurales para Obras Sociales y Mutuales Reales

Tarificar un fondo de salud empleando exclusivamente $B = X + z_{1-\alpha}\,Y/\sqrt{N}$ deja a la institución expuesta a cuatro mecanismos clásicos de insolvencia.

### 2.1 Fuerte Asimetría Positiva y Cota Libre de Distribución

Dado que el gasto médico es no negativo y presenta colas pesadas, el coeficiente de asimetría individual suele ser muy elevado: $\gamma_1 = \mathbb{E}[(C_i - X)^3]/Y^3 \in [5, 40]$. Si bien la asimetría del promedio muestral decae como $\gamma_{\bar{C}} = \gamma_1 / \sqrt{N}$, la convergencia hacia la campana gaussiana es lenta cuando $\gamma_1 \gg 1$, por lo que $z_{1-\alpha}$ subestima los déficits extremos.

1. **Corrección por Asimetría de Cornish–Fisher (Normal-Power):** Reteniendo el primer término acumulante de orden $O(1/\sqrt{N})$ (Cornish & Fisher, 1938; Bowers et al., 1997), el cuantil ajustado es:
   $$z_{\text{CF}} \approx z_{1-\alpha} + \frac{\gamma_1}{6\sqrt{N}}\left(z_{1-\alpha}^2 - 1\right), \qquad B_{\text{CF}} = X + z_{\text{CF}}\,\frac{Y}{\sqrt{N}}.$$
2. **Cota Superior Libre de Distribución de Cantelli:** Si se desconocen los momentos superiores, la desigualdad unilateral de Chebyshev–Cantelli (Cantelli, 1910) garantiza $\Pr(\bar{C} - X \ge k\,Y/\sqrt{N}) \le \frac{1}{1 + k^2}$ para **cualquier** distribución con media $X$ y desviación estándar $Y$. Igualando $\frac{1}{1+k^2} = \alpha$, resulta:
   $$k_{\text{Cantelli}} = \sqrt{\frac{1 - \alpha}{\alpha}}, \qquad B_{\text{Cantelli}} = X + \sqrt{\frac{1 - \alpha}{\alpha}}\,\frac{Y}{\sqrt{N}}.$$
   Para $\alpha = 1\%$, $k_{\text{Cantelli}} = \sqrt{99} \approx 9.950$ (frente a $z_{0.99} = 2.326$), reflejando el enorme costo financiero de cubrir colas no acotadas sin reaseguro.

### 2.2 Horizonte Multimensual y Fondo de Reserva de Contingencia ($R_0$)

Una cuota calibrada al $99\%$ de solvencia en un mes aislado pero **sin reservas acumuladas** enfrenta una probabilidad anual de $1 - 0.99^{12} \approx 11.4\%$ de sufrir al menos un mes deficitario.

En cambio, si la administración constituye una **reserva inicial de contingencia $R_0 > 0$** y conserva los excedentes de los meses favorables, el patrimonio al cabo de $t$ meses evoluciona según $S(t) = R_0 + N B t - \sum_{m=1}^t T_m$, con deriva esperada $\mu_S = N(B - X) > 0$ y varianza mensual $\sigma_S^2 = N Y^2$. Bajo la aproximación de difusión de Cramér–Lundberg (Cramér, 1930; Dickson, 2016), la probabilidad $\psi(R_0)$ de **ruina última** en horizonte infinito es:

$$\psi(R_0) \approx \exp\!\left(-\frac{2\mu_S}{\sigma_S^2}\,R_0\right) = \exp\!\left(-\frac{2(B - X)R_0}{Y^2}\right).$$

Exigiendo $\psi(R_0) \le \alpha$, la cuota mensual respaldada por reservas resulta:

$$B_{\text{res}} \approx X + \frac{\ln(1/\alpha)}{2 R_0}\,Y^2.$$

Si la reserva equivale a $m$ meses de gasto corriente esperado ($R_0 = m N X$), el recargo relativo cae de **$O(\text{CV}/\sqrt{N})$ a $O(\text{CV}^2/N)$**:

$$\frac{B_{\text{res}} - X}{X} \approx \frac{\ln(1/\alpha)}{2 m N}\,\text{CV}^2,$$

reduciendo drásticamente la sobrecarga mensual, *siempre que ningún siniestro individual pueda perforar $R_0$ de un solo salto*.

### 2.3 Correlación Sistémica ($\rho > 0$) entre Afiliados

La reducción $1/\sqrt{N}$ presupone independencia entre enfermos. Brotes epidémicos estacionales, actualizaciones arancelarias generalizadas y saltos inflacionarios o cambiarios en insumos importados afectan simultáneamente a toda la cartera. Con correlación paritaria $\rho = \text{Corr}(C_i, C_j) > 0$, la desviación estándar per cápita es:

$$\sigma_{\bar{C}} = Y\sqrt{\frac{1 - \rho}{N} + \rho} \implies B_{\text{corr}} = X + z_{1-\alpha}\,Y\sqrt{\frac{1 - \rho}{N} + \rho}.$$

Cuando $N \to \infty$, la volatilidad per cápita **no tiende a cero**, sino que encuentra un piso irreductible $\sqrt{\rho}\,Y$. Apenas $\rho = 0.01$ impide que $\sigma_{\bar{C}}$ baje de $0.10\,Y$, sin importar cuán masivo sea el padrón.

### 2.4 Gastos Administrativos y Operativos

Si la gestión demanda un costo fijo mensual $A$ por afiliado más una alícuota operativa $e \in [0, 1)$ sobre la recaudación bruta, la cuota final debe ser $B_{\text{total}} = \dfrac{B + A}{1 - e}$.

---

## 3. Tratamientos Catastróficos ($n < N/1000$, $Z > 10{,}000\,X$) y Reaseguro Stop-Loss

Consideremos ahora la existencia de unos pocos casos anuales $n$, con media esperada $\bar{n} = \mathbb{E}[n] < N/1000$ (incidencia anual por afiliado $p_{\text{anual}} = \bar{n}/N < 10^{-3}$), que requieren tratamientos de altísima complejidad cuyo costo unitario cumple $\mathbb{E}[Z] > 10{,}000\,X$, cubiertos mediante un **contrato con una compañía de seguros** (reaseguro *stop-loss* específico o cobertura de enfermedades catastróficas; Arrow, 1963, 1974; Borch, 1962; Klugman et al., 2019).

### 3.1 La Paradoja de Escala de las Prestaciones Raras y Ultra-Costosas

Podría creerse erróneamente que menos de $1$ caso cada $1{,}000$ afiliados al año tiene un peso presupuestario marginal. Al repartir el costo anual esperado $\bar{n}\,\mathbb{E}[Z]$ entre $12$ meses y $N$ afiliados se observa exactamente lo contrario:

$$\mu_{\text{cat}} = \frac{\bar{n}\,\mathbb{E}[Z]}{12\,N} = \frac{5}{6}\left(\frac{\bar{n}}{N/1000}\right)\left(\frac{\mathbb{E}[Z]}{10{,}000\,X}\right) X.$$

Como $10^{-3} \times 10^4 = 10$, **la baja frecuencia y la altísima severidad se multiplican dando un término del mismo orden que $X$**:
- Cerca del umbral $\bar{n} \approx N/1000$ y $\mathbb{E}[Z] \approx 10{,}000\,X$, el costo puro esperado de estos pocos tratamientos asciende a $\frac{5}{6}X \approx 83.3\%$ del gasto médico corriente.
- Incluso con $\bar{n} = 0.5\,(N/1000)$ y $\mathbb{E}[Z] = 12{,}000\,X$, $\mu_{\text{cat}} = 0.50\,X$ (la mitad de todo el presupuesto prestacional ordinario).

Sin cobertura aseguradora, los arribos mensuales siguen un proceso de Poisson compuesto con tasa $\lambda_{\text{mes}} = \bar{n}/12 < N/12{,}000$:
1. **Ruptura del TCL:** En cualquier padrón con $N \le 12{,}000$, $\lambda_{\text{mes}} < 1$. La mayoría de los meses registran cero casos, interrumpidos por saltos discretos $Z > 10{,}000\,X$. Si $N < 10{,}000$, **un único paciente catastrófico supera el $100\%$ del presupuesto mensual corriente $N X$ de toda la institución**.
2. **Explosión de Varianza y Colapso de Reservas:** Para $\bar{n}/N = 5 \times 10^{-4}$ y $Z = 12{,}000\,X$, la desviación estándar mensual individual aportada por el estrato catastrófico es $\approx 77.5\,X$, destruyendo también la validez de la fórmula de difusión de reservas (Sección 2.2), ya que un solo siniestro aniquila varias veces una reserva equivalente a un mes de gasto corriente.

### 3.2 Nueva Fórmula de Cuota Mensual con Contrato de Seguro Catastrófico

Una aseguradora o reaseguradora diversifica estos saltos agrupando numerosas carteras independientes ($M \gg N$) y cobra una prima mensual capitada determinista por afiliado:

$$P_{\text{seg}} = (1 + \eta)\,\frac{\bar{n}\,\mathbb{E}[Z]}{12\,N}$$

donde $\eta > 0$ es el recargo comercial del asegurador por costo de capital, gastos de suscripción y margen técnico (habitualmente $\eta \in [0.15, 0.40]$). El teorema de optimalidad de deducibles de Arrow (1974) demuestra que ceder la cola extrema maximiza la reducción de varianza por cada peso de recargo $\eta$. Según cómo se hayan medido $(X, Y)$, se obtienen dos expresiones exactas:

#### Formulación A: $(X, Y)$ miden prestaciones corrientes (excluyendo los casos $Z$)
El seguro absorbe el $100\%$ de la varianza catastrófica y suma una prima fija $P_{\text{seg}}$ a la fórmula corriente:

$$B = X + (1 + \eta)\,\frac{\bar{n}\,\mathbb{E}[Z]}{12\,N} + z_{1-\alpha}\,\frac{Y}{\sqrt{N}}.$$

#### Formulación B: $(X, Y)$ provienen de series históricas totales (que ya incluían $Z$)
Como el costo esperado puro $\mu_{\text{cat}}$ ya estaba contenido dentro de $X$, contratar el seguro solo añade a la media el sobrecosto neto del asegurador $\eta\,\mu_{\text{cat}}$, mientras **elimina de $Y$ la gigantesca varianza de salto**:

$$B = X + \eta\,\frac{\bar{n}\,\mathbb{E}[Z]}{12\,N} + z_{1-\alpha}\,\frac{Y_{\text{reg}}}{\sqrt{N}}, \qquad Y_{\text{reg}} \approx \sqrt{Y^2 - \frac{\bar{n}\,\mathbb{E}[Z^2]}{12\,N}}.$$

Además, una vez transferidos los saltos $Z$, la fórmula multimensual con reserva $R_0 > 0$ vuelve a ser plenamente válida y segura:

$$B_{\text{res, seg}} \approx X_{\text{reg}} + P_{\text{seg}} + \frac{\ln(1/\alpha)}{2 R_0}\,Y_{\text{reg}}^2.$$

### 3.3 Fricciones Contractuales: Franquicias, Coseguros, Topes y Descalce de Liquidez

En la práctica contractual deben auditarse tres cláusulas críticas (Klugman et al., 2019):

1. **Franquicia de Adjunción ($D$), Coseguro ($c$) y Tope por Caso ($L$):**
   Si ante cada tratamiento de costo $Z > D$ la aseguradora cubre $I(Z) = \min\!\bigl(L,\; (1 - c)(Z - D)\bigr)$, el fondo retiene un remanente por caso $R_Z = Z - I(Z)$.
   - *Franquicia fija moderada ($D \sim 50\,X$, $c = 0$, sin tope):* Resulta inocua e incluso conveniente, pues ahorra el recargo $\eta$ sobre el tramo inicial elevando marginalmente $Y_{\text{ef}} = \sqrt{Y^2 + \frac{\bar{n}\,\mathbb{E}[R_Z^2]}{12 N}}$.
   - *Trampa del coseguro porcentual ($c > 0$) o tope bajo ($L < Z$):* Retener apenas un **$c = 10\%$** sobre $Z = 12{,}000\,X$ reintroduce saltos discretos de $R_Z = 1{,}200\,X$ por paciente. Cuando $\lambda_{\text{mes}} < 1$, debe presupuestarse el cuantil discreto $k_{1-\alpha}$ de $\text{Poisson}(\bar{n}/12)$ sumando $k_{1-\alpha}\,\mathbb{E}[R_Z]/N$, lo que cuesta mucho más en margen de solvencia que el descuento obtenido en la prima.

2. **Descalce Financiero por Pago y Reintegro Diferido ($\tau_{\text{lag}} > 0$):**
   Si la póliza opera **por reintegro** (la obra social abona al prestador o droguería $Z > 10{,}000\,X$ al contado y la aseguradora reintegra a los $60\text{–}90$ días tras auditoría médica), el primer caso drena meses enteros de recaudación y provoca **cesación de pagos por iliquidez** aunque la cuota $B$ sea actuarialmente solvente en base devengada. Es indispensable pactar **pago directo de la aseguradora al prestador** ($\tau_{\text{lag}} = 0$) o disponer de una línea de crédito contingente $L_{\text{caja}} \ge k_{1-\alpha}(\lambda_{\text{lag}})\,Z$, con $\lambda_{\text{lag}} = \bar{n}\,\tau_{\text{lag}}/12$.

---

## 4. Ejemplos Numéricos Desarrollados

Adoptamos unidades monetarias estandarizadas con gasto mensual corriente medio $X = 100$.

### Ejemplo 1: Escala Poblacional y Asimetría en Gasto Corriente ($N = 100$, $2{,}500$ y $100{,}000$)

Sin estrato catastrófico, con $X = 100$, $Y = 500$ ($\text{CV} = 5$), asimetría $\gamma_1 = 15$ y confianza mensual del $99\%$ ($z_{0.99} = 2.326$, $k_{\text{Cantelli}} = 9.950$):

| Población ($N$) | Cuota TCL Normal ($B$) | Ajustada por Asimetría ($B_{\text{CF}}$) | Libre de Distribución ($B_{\text{Cantelli}}$) | Con Reserva de 1 Mes ($R_0 = N X$) |
| :--- | :---: | :---: | :---: | :---: |
| **$N = 100$** | $216.32$ (+116.3%) | $271.47$ (+171.5%) | $597.49$ (+497.5%) | $157.56$ (+57.6%) |
| **$N = 2{,}500$** | $123.26$ (+23.3%) | $125.47$ (+25.5%) | $199.50$ (+99.5%) | $102.30$ (+2.3%) |
| **$N = 100{,}000$** | $103.68$ (+3.7%) | $103.73$ (+3.7%) | $115.73$ (+15.7%) | $100.06$ (+0.06%) |

---

### Ejemplo 2: Obra Social Universitaria Mediana ($N = 5{,}000$) Con vs. Sin Reaseguro Catastrófico

Sea $N = 5{,}000$, gasto corriente $X = 100$, $Y = 400$ ($\text{CV} = 4$), casos catastróficos esperados $\bar{n} = 2.5/\text{año}$ ($0.5$ cada $1{,}000$ afiliados/año, cumpliendo $n < N/1000 = 5$) con costo $Z = 12{,}000\,X = 1{,}200{,}000$, confianza mensual del $99\%$ y contrato *stop-loss* con recargo $\eta = 25\%$:

- **Costo catastrófico puro mensual por afiliado:** $\mu_{\text{cat}} = \dfrac{2.5 \times 1{,}200{,}000}{12 \times 5{,}000} = 50.00$ ($50\%$ de $X$).
- **Sin seguro (reserva inicial nula):** Los arribos mensuales siguen $\text{Poisson}(0.2083)$, con probabilidad $1.89\% > 1\%$ de sufrir **2 o más casos en un mismo mes** ($2{,}400{,}000$, o $480.00$ por afiliado). Garantizar $99\%$ de solvencia mensual sin seguro exigiría **$B \approx 113.16 + 480.00 = \mathbf{593.16}$** (y cobrar $176$ sin seguro conduce a una probabilidad de ruina cercana al $48\%$ en 3 años).
- **Con seguro catastrófico ($\eta = 25\%$):** Prima $P_{\text{seg}} = 1.25 \times 50.00 = 62.50$; gasto corriente al $99\%$ $= 113.16$ $\implies$ **$B = \mathbf{175.66}$** (y si además cuenta con $1$ mes de reserva corriente $R_0 = 500{,}000$, el recargo corriente baja de $13.16$ a $0.74$, dando **$B = \mathbf{163.24}$**).

---

### Ejemplo 3: Prueba de Estrés Contractual (Franquicia vs. Coseguro vs. Reintegro a 60 Días)

Sobre el mismo padrón de $N = 5{,}000$:
- **Variante A — Franquicia fija moderada ($D = 50\,X = 5{,}000$, $c = 0\%$):** $P_{\text{seg}} = 62.24$, media retenida $= 0.21$, $Y_{\text{ef}} = 401.30$ $\implies$ **$B = \mathbf{175.65}$** (levemente inferior a cobertura desde el primer peso al evitar el recargo del $25\%$ sobre los primeros $5{,}000$).
- **Variante B — Trampa del $10\%$ de coseguro ($c = 10\%$):** Ahorra apenas $6.25$ en prima ($P_{\text{seg}} = 56.25$) pero deja saltos de $120{,}000$ por caso, exigiendo $+48.00$/mes de colchón sin reservas (**$B = \mathbf{217.41}$**).
- **Variante C — Trampa de iliquidez por pago y reintegro ($\tau_{\text{lag}} = 2$ meses, $R_0 = 500{,}000$):** Aunque la cuota devengada es solvente ($< 1\%$ de ruina contable), adelantar $1{,}200{,}000$ al contado frente a una caja de $500{,}000$ provoca un **default financiero inmediato de $-700{,}000$** ante el primer paciente (evento con $91.8\%$ de probabilidad durante el primer año).

---

### Ejemplo 4: Padrón Grande ($N = 100{,}000$) bajo Correlación Sistémica ($\rho = 0.015$)

Con $N = 100{,}000$, $X = 100$, $Y = 400$ y $P_{\text{seg}} = 62.50$: bajo independencia ($\rho = 0$), $\sigma_{\bar{C}} = 1.26$ y el margen al $99\%$ es apenas $+2.94$ ($B = 165.44$). Ante una correlación leve $\rho = 0.015$ (ola epidémica o salto inflacionario farmacéutico), $\sigma_{\bar{C}}$ sube a **$49.01$**, multiplicando casi por $17$ el margen de seguridad hasta **$+114.01$** ($B = 276.50$).

---

## 5. Bibliografía

1. **Arrow, K. J. (1963).** Uncertainty and the welfare economics of medical care. *The American Economic Review*, 53(5), 941–973. [https://www.jstor.org/stable/1812044](https://www.jstor.org/stable/1812044) (Reimpreso en *Bulletin of the World Health Organization*, 2004, 82(2), 141–149; PMCID: PMC2585909).
2. **Arrow, K. J. (1974).** Optimal insurance and generalized deductibles. *Scandinavian Actuarial Journal*, 1974(1), 1–42. [https://doi.org/10.1080/03461238.1974.10408659](https://doi.org/10.1080/03461238.1974.10408659)
3. **Berk, M. L., & Monheit, A. C. (2001).** The concentration of health care expenditures, revisited. *Health Affairs*, 20(2), 9–18. [https://doi.org/10.1377/hlthaff.20.2.9](https://doi.org/10.1377/hlthaff.20.2.9)
4. **Borch, K. (1962).** Equilibrium in a reinsurance market. *Econometrica*, 30(3), 424–444.
5. **Bowers, N. L., Gerber, H. U., Hickman, J. C., Jones, D. A., & Nesbitt, C. J. (1997).** *Actuarial Mathematics* (2nd ed.). Schaumburg, IL: Society of Actuaries. ISBN 978-0-938959-46-5.
6. **Cantelli, F. P. (1910).** Intorno ad un teorema fondamentale della teoria del rischio. *Bollettino dell'Associazione degli Attuari Italiani*, 1–23.
7. **Cornish, E. A., & Fisher, R. A. (1938).** Moments and cumulants in the specification of distributions. *Revue de l'Institut International de Statistique / Review of the International Statistical Institute*, 5(4), 307–320. [https://doi.org/10.2307/1400905](https://doi.org/10.2307/1400905)
8. **Cramér, H. (1930).** *On the Mathematical Theory of Risk*. Skandia Jubilee Volume. Stockholm: Centraltryckeriet.
9. **Dickson, D. C. M. (2016).** *Insurance Risk and Ruin* (2nd ed.). Cambridge: Cambridge University Press. ISBN 978-1-107-15460-5. [https://doi.org/10.1017/9781316650776](https://doi.org/10.1017/9781316650776)
10. **Klugman, S. A., Panjer, H. H., & Willmot, G. E. (2019).** *Loss Models: From Data to Decisions* (5th ed.). Hoboken, NJ: John Wiley & Sons. ISBN 978-1-119-52375-8.
11. **Lundberg, F. (1903).** *I. Approximerad Framställning af Sannolikhetsfunktionen. II. Återförsäkring af Kollektivrisker* (Tesis doctoral, Universidad de Uppsala). Uppsala: Almqvist & Wiksell.
12. **Manning, W. G., Newhouse, J. P., Duan, N., Keeler, E. B., Leibowitz, A., & Marquis, M. S. (1987).** Health insurance and the demand for medical care: Evidence from a randomized experiment. *The American Economic Review*, 77(3), 251–277.
