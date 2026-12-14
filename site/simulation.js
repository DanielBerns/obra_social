/* ==========================================================================
   Actuarial Solvency & Catastrophic Stop-Loss Simulator
   Pure JavaScript Analytical + Compound-Poisson Monte Carlo Engine
   ========================================================================== */

(function () {
  "use strict";

  // ------------------------------------------------------------------------
  // 1. Statistical & Mathematical Primitives
  // ------------------------------------------------------------------------

  function mulberry32(seed) {
    let a = seed >>> 0;
    return function () {
      a |= 0;
      a = (a + 0x6d2b79f5) | 0;
      let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  // Beasley-Springer-Moro / Peter Acklam inverse standard normal CDF
  function normInv(p) {
    if (p <= 0) return -8;
    if (p >= 1) return 8;
    const a = [
      -3.969683028665376e1, 2.209460984245205e2, -2.759285104469687e2,
      1.383577518672690e2, -3.066479806614716e1, 2.506628277459239e0
    ];
    const b = [
      -5.447609879822406e1, 1.615858368580409e2, -1.556989798598866e2,
      6.680131188771972e1, -1.328068155288572e1
    ];
    const c = [
      -7.784894002430293e-3, -3.223964580411365e-1, -2.400758277161838e0,
      -2.549732539343734e0, 4.374664141464968e0, 2.938163982698783e0
    ];
    const d = [
      7.784695709041462e-3, 3.224671290700398e-1, 2.445134137142996e0,
      3.754408661907416e0
    ];
    const pLow = 0.02425;
    const pHigh = 1 - pLow;
    let q, r;
    if (p < pLow) {
      q = Math.sqrt(-2 * Math.log(p));
      return (
        (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) /
        ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1)
      );
    } else if (p <= pHigh) {
      q = p - 0.5;
      r = q * q;
      return (
        ((((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q) /
        (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1)
      );
    } else {
      q = Math.sqrt(-2 * Math.log(1 - p));
      return -(
        (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) /
        ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1)
      );
    }
  }

  function randNormal(rng) {
    const u1 = Math.max(1e-12, rng());
    const u2 = rng();
    return Math.sqrt(-2.0 * Math.log(u1)) * Math.cos(2.0 * Math.PI * u2);
  }

  // Marsaglia & Tsang fast exact Gamma(shape, 1) sampler
  function randGamma(shape, rng) {
    if (shape <= 0) return 0;
    if (shape < 1) {
      const u = Math.max(1e-12, rng());
      return randGamma(shape + 1, rng) * Math.pow(u, 1 / shape);
    }
    const d = shape - 1 / 3;
    const c = 1 / Math.sqrt(9 * d);
    while (true) {
      const x = randNormal(rng);
      let v = 1 + c * x;
      if (v <= 0) continue;
      v = v * v * v;
      const u = Math.max(1e-12, rng());
      if (u < 1 - 0.0331 * (x * x) * (x * x)) return d * v;
      if (Math.log(u) < 0.5 * x * x + d * (1 - v + Math.log(v))) return d * v;
    }
  }

  function randPoisson(lambda, rng) {
    if (lambda <= 0) return 0;
    if (lambda < 28) {
      const L = Math.exp(-lambda);
      let k = 0;
      let p = 1.0;
      do {
        k++;
        p *= rng();
      } while (p > L);
      return k - 1;
    }
    if (lambda < 140) {
      // Split into exact Knuth blocks of <= 25
      let rem = lambda;
      let total = 0;
      while (rem > 0) {
        const chunk = Math.min(25, rem);
        total += randPoisson(chunk, rng);
        rem -= chunk;
      }
      return total;
    }
    // Skewness-corrected Normal approximation for large lambda >= 140
    const z = randNormal(rng);
    const val = lambda + Math.sqrt(lambda) * z + (z * z - 1) / 6;
    return Math.max(0, Math.round(val));
  }

  // Exact discrete (1 - alpha) quantile of Poisson(lambda)
  function poissonQuantile(lambda, targetCdf) {
    if (lambda <= 0) return 0;
    if (lambda < 85) {
      let pmf = Math.exp(-lambda);
      let cdf = pmf;
      let k = 0;
      const maxK = Math.ceil(lambda + 12 * Math.sqrt(lambda) + 30);
      while (cdf < targetCdf && k < maxK) {
        k++;
        pmf = (pmf * lambda) / k;
        cdf += pmf;
      }
      return k;
    }
    const z = normInv(targetCdf);
    return Math.max(0, Math.ceil(lambda + z * Math.sqrt(lambda) + (z * z - 1) / 6));
  }

  // Precompute 32 standard-normal quantile midpoints for fast exact severity expectations
  const QUAD_NODES = (function () {
    const M = 32;
    const arr = new Float64Array(M);
    for (let i = 0; i < M; i++) {
      arr[i] = normInv((i + 0.5) / M);
    }
    return arr;
  })();

  // ------------------------------------------------------------------------
  // 2. Scenario Presets (Matching Worked Examples 1-4 in the Article)
  // ------------------------------------------------------------------------

  const PRESETS = {
    mid_insured: {
      N: 5000,
      X: 100,
      cv: 4.0,
      skew: 0,
      rho: 0.0,
      catRate: 0.50,
      catMult: 12000,
      catCv: 0.0,
      insOn: true,
      eta: 0.25,
      dedMult: 0,
      coins: 0.0,
      capMult: 0,
      lag: 0,
      conf: 0.99,
      reserveMo: 1.0,
      admin: 0.0,
      rule: "cf_jump"
    },
    mid_uninsured: {
      N: 5000,
      X: 100,
      cv: 4.0,
      skew: 0,
      rho: 0.0,
      catRate: 0.50,
      catMult: 12000,
      catCv: 0.0,
      insOn: false,
      eta: 0.25,
      dedMult: 0,
      coins: 0.0,
      capMult: 0,
      lag: 0,
      conf: 0.99,
      reserveMo: 1.0,
      admin: 0.0,
      rule: "manual",
      manualBill: 176
    },
    micro_pool: {
      N: 100,
      X: 100,
      cv: 5.0,
      skew: 15,
      rho: 0.0,
      catRate: 0.0,
      catMult: 12000,
      catCv: 0.0,
      insOn: true,
      eta: 0.25,
      dedMult: 0,
      coins: 0.0,
      capMult: 0,
      lag: 0,
      conf: 0.99,
      reserveMo: 1.0,
      admin: 0.0,
      rule: "cf_jump"
    },
    coinsurance_lag: {
      N: 5000,
      X: 100,
      cv: 4.0,
      skew: 0,
      rho: 0.0,
      catRate: 0.50,
      catMult: 12000,
      catCv: 0.0,
      insOn: true,
      eta: 0.25,
      dedMult: 0,
      coins: 0.10,
      capMult: 0,
      lag: 2,
      conf: 0.99,
      reserveMo: 1.0,
      admin: 0.0,
      rule: "reserve_lundberg"
    },
    large_corr: {
      N: 100000,
      X: 100,
      cv: 4.0,
      skew: 0,
      rho: 0.015,
      catRate: 0.50,
      catMult: 12000,
      catCv: 0.0,
      insOn: true,
      eta: 0.25,
      dedMult: 0,
      coins: 0.0,
      capMult: 0,
      lag: 0,
      conf: 0.99,
      reserveMo: 1.0,
      admin: 0.0,
      rule: "cf_jump"
    }
  };

  // ------------------------------------------------------------------------
  // 3. Analytical Actuarial Pricing Engine
  // ------------------------------------------------------------------------

  function evaluateContractPerCase(zVal, insOn, D, coins, L) {
    if (!insOn) {
      return { covered: 0, retained: zVal };
    }
    const excess = Math.max(0, zVal - D);
    let covered = (1 - coins) * excess;
    if (L > 0 && covered > L) {
      covered = L;
    }
    return { covered: covered, retained: zVal - covered };
  }

  function computeCatMoments(params, forceInsOn) {
    const Z = params.catMult * params.X;
    const D = params.dedMult * params.X;
    const L = params.capMult > 0 ? params.capMult * params.X : 0;
    const cvZ = params.catCv;

    if (cvZ <= 1e-6) {
      const res = evaluateContractPerCase(Z, forceInsOn, D, params.coins, L);
      return {
        meanZ: Z,
        meanCovered: res.covered,
        meanRetained: res.retained,
        meanRetainedSq: res.retained * res.retained,
        meanRetainedCube: res.retained * res.retained * res.retained
      };
    }

    const sigma2Ln = Math.log(1 + cvZ * cvZ);
    const sigmaLn = Math.sqrt(sigma2Ln);
    const muLn = Math.log(Z) - 0.5 * sigma2Ln;
    let sumCov = 0;
    let sumRet = 0;
    let sumRet2 = 0;
    let sumRet3 = 0;
    const M = QUAD_NODES.length;

    for (let i = 0; i < M; i++) {
      const zSample = Math.exp(muLn + sigmaLn * QUAD_NODES[i]);
      const res = evaluateContractPerCase(zSample, forceInsOn, D, params.coins, L);
      sumCov += res.covered;
      sumRet += res.retained;
      sumRet2 += res.retained * res.retained;
      sumRet3 += res.retained * res.retained * res.retained;
    }

    return {
      meanZ: Z,
      meanCovered: sumCov / M,
      meanRetained: sumRet / M,
      meanRetainedSq: sumRet2 / M,
      meanRetainedCube: sumRet3 / M
    };
  }

  function computeAnalyticalPricing(params, overrideN, forceInsOn) {
    const N = overrideN !== undefined ? overrideN : params.N;
    const insOn = forceInsOn !== undefined ? forceInsOn : params.insOn;
    const X = params.X;
    const Y = params.cv * X;
    const rho = params.rho;
    const conf = params.conf;
    const alpha = 1 - conf;
    const z = normInv(conf);

    // Catastrophic Poisson rate
    const nBarYear = (params.catRate / 1000) * N;
    const lambdaMo = nBarYear / 12;

    const cat = computeCatMoments(params, insOn);
    const muCatPure = (lambdaMo * cat.meanZ) / N;
    const pIns = insOn ? ((1 + params.eta) * lambdaMo * cat.meanCovered) / N : 0;
    const muRetained = (lambdaMo * cat.meanRetained) / N;

    // Routine per-capita SD including systemic correlation rho
    const varFactorRout = (1 - rho) / N + rho;
    const sdRout = Y * Math.sqrt(varFactorRout);

    // Combined per-capita variance (routine + compound Poisson retained catastrophic)
    const varCatPerCap = (lambdaMo * cat.meanRetainedSq) / (N * N);
    const sdTot = Math.sqrt(sdRout * sdRout + varCatPerCap);

    // Base net expected monthly outlay per member
    const pureNet = X + pIns + muRetained;

    // 1. Baseline CLT Normal Bill
    const billNetCLT = pureNet + z * sdTot;

    // 2. Skewness + Discrete Poisson-Jump Adjusted Bill
    const idioShare = varFactorRout > 0 ? ((1 - rho) / N) / varFactorRout : 1;
    const gammaRout = (params.skew / Math.sqrt(N)) * Math.pow(idioShare, 1.5);
    const zCF_rout = Math.max(z, z + (gammaRout / 6) * (z * z - 1));

    // Combined skewness if treated continuously
    const mu3RoutPerCap = gammaRout * Math.pow(sdRout, 3);
    const mu3CatPerCap = (lambdaMo * cat.meanRetainedCube) / (N * N * N);
    const gammaTot = sdTot > 0 ? (mu3RoutPerCap + mu3CatPerCap) / Math.pow(sdTot, 3) : 0;
    const zCF_tot = Math.max(z, z + (gammaTot / 6) * (z * z - 1));
    const billNetCF_cont = pureNet + zCF_tot * sdTot;

    // Discrete Poisson jump calculation when retained jump per case is non-trivial & sparse
    let billNetCF = billNetCF_cont;
    let isDiscreteJumpRegime = false;
    const jumpPerMember = cat.meanRetained / N;
    if (lambdaMo > 0 && cat.meanRetained > 0 && lambdaMo < 8 && jumpPerMember > 0.35 * sdRout) {
      isDiscreteJumpRegime = true;
      const kQuant = poissonQuantile(lambdaMo, conf);
      const jumpBufferPerMember = (kQuant * cat.meanRetained) / N;
      const billJump = X + pIns + zCF_rout * sdRout + jumpBufferPerMember;
      billNetCF = Math.max(billNetCF_cont, billJump);
    } else if (cat.meanRetained === 0) {
      billNetCF = X + pIns + zCF_rout * sdRout;
    }

    // 3. Reserve-Backed Diffusion (Cramer-Lundberg) Rule
    const R0 = params.reserveMo * N * X;
    let billNetReserve;
    let jumpExceedsReserve = false;
    if (R0 > 0) {
      // Aggregate monthly variance = N^2 * sdTot^2
      const aggMonthlyVar = N * N * sdTot * sdTot;
      const lundbergMargin = (Math.log(1 / alpha) * aggMonthlyVar) / (2 * N * R0);
      billNetReserve = pureNet + lundbergMargin;
      if (lambdaMo > 0 && cat.meanRetained > 0.75 * R0) {
        jumpExceedsReserve = true;
      }
    } else {
      billNetReserve = billNetCF;
    }

    // 4. Cantelli Distribution-Free Bound
    const kCantelli = Math.sqrt((1 - alpha) / alpha);
    const billNetCantelli = pureNet + kCantelli * sdTot;

    const adminDiv = Math.max(0.01, 1 - params.admin);
    const toGross = function (netVal) {
      return netVal / adminDiv;
    };

    const billsGross = {
      cf_jump: toGross(billNetCF),
      clt: toGross(billNetCLT),
      reserve_lundberg: toGross(billNetReserve),
      cantelli: toGross(billNetCantelli),
      manual: params.manualBill
    };

    const activeGross = billsGross[params.rule] || billsGross.cf_jump;
    const activeNet = activeGross * adminDiv;

    return {
      N: N,
      X: X,
      Y: Y,
      z: z,
      alpha: alpha,
      R0: R0,
      nBarYear: nBarYear,
      lambdaMo: lambdaMo,
      cat: cat,
      muCatPure: muCatPure,
      pIns: pIns,
      muRetained: muRetained,
      pureNet: pureNet,
      pureGross: toGross(pureNet),
      sdRout: sdRout,
      sdTot: sdTot,
      billsGross: billsGross,
      activeGross: activeGross,
      activeNet: activeNet,
      isDiscreteJumpRegime: isDiscreteJumpRegime,
      jumpExceedsReserve: jumpExceedsReserve
    };
  }

  // ------------------------------------------------------------------------
  // 4. Fast Compound-Poisson + Shifted-Gamma Monte Carlo Engine
  // ------------------------------------------------------------------------

  function runMonteCarlo(params, pricing, seed) {
    const rng = mulberry32(seed);
    const trials = params.trials;
    const horizon = params.horizon;
    const N = params.N;
    const X = params.X;
    const Y = params.cv * X;
    const rho = params.rho;
    const insOn = params.insOn;
    const lag = insOn ? params.lag : 0;

    const D = params.dedMult * X;
    const L = params.capMult > 0 ? params.capMult * X : 0;
    const Z = params.catMult * X;
    const cvZ = params.catCv;
    const hasCatVar = cvZ > 1e-6;
    const sigma2Ln = hasCatVar ? Math.log(1 + cvZ * cvZ) : 0;
    const sigmaLn = Math.sqrt(sigma2Ln);
    const muLn = hasCatVar ? Math.log(Z) - 0.5 * sigma2Ln : 0;

    const lambdaMo = pricing.lambdaMo;
    const insPremTotal = N * pricing.pIns;
    const monthlyNetRev = N * pricing.activeNet;
    const R0 = pricing.R0;
    const adminDiv = Math.max(0.01, 1 - params.admin);

    // Precompute idiosyncratic shifted-Gamma parameters for aggregate routine claims
    const sdIdioAgg = Math.sqrt(N * (1 - rho)) * Y;
    const sdSysAgg = N * Math.sqrt(rho) * Y;
    const gammaAgg = params.skew / Math.sqrt(N);
    const useGamma = params.skew > 0.05 && gammaAgg > 0.08;
    const gammaShape = useGamma ? 4.0 / (gammaAgg * gammaAgg) : 0;
    const gammaScale = useGamma ? sdIdioAgg / Math.sqrt(gammaShape) : 0;
    const gammaShift = useGamma ? N * X - gammaShape * gammaScale : 0;

    const totalPoolMonths = trials * horizon;
    const monthlyGrossEquiv = new Float64Array(totalPoolMonths);

    // Store cash trajectories normalized in months of routine spending (N * X)
    const normUnit = N * X;
    const cashByMonth = new Array(horizon + 1);
    for (let t = 0; t <= horizon; t++) {
      cashByMonth[t] = new Float64Array(trials);
    }

    // Keep up to 14 sample trajectories for the fan chart
    const maxSamplePaths = 14;
    const samplePaths = [];
    const sampleRuined = [];

    let deficitMonths = 0;
    let cashRuinCount = 0;
    let accrualRuinCount = 0;
    let idxMonthSample = 0;

    const reimbQueue = new Float64Array(horizon + 6);

    for (let p = 0; p < trials; p++) {
      let cash = R0;
      let accrual = R0;
      let isCashRuined = false;
      let isAccrualRuined = false;
      if (lag > 0) reimbQueue.fill(0);

      cashByMonth[0][p] = cash / normUnit;
      const keepPath = p < maxSamplePaths ? new Float64Array(horizon + 1) : null;
      if (keepPath) keepPath[0] = cash / normUnit;

      for (let t = 0; t < horizon; t++) {
        // 1. Aggregate routine claims
        let tIdio;
        if (sdIdioAgg <= 0) {
          tIdio = N * X;
        } else if (useGamma) {
          tIdio = Math.max(0, gammaShift + gammaScale * randGamma(gammaShape, rng));
        } else {
          const zNorm = randNormal(rng);
          const cfZ = gammaAgg > 0 ? zNorm + (gammaAgg / 6) * (zNorm * zNorm - 1) : zNorm;
          tIdio = Math.max(0, N * X + sdIdioAgg * cfZ);
        }
        const tSys = sdSysAgg > 0 ? sdSysAgg * randNormal(rng) : 0;
        const tRout = Math.max(0, tIdio + tSys);

        // 2. Compound Poisson catastrophic claims
        const kCat = randPoisson(lambdaMo, rng);
        let catGross = 0;
        let catCovered = 0;
        let catRetained = 0;
        for (let j = 0; j < kCat; j++) {
          const zDraw = hasCatVar ? Math.exp(muLn + sigmaLn * randNormal(rng)) : Z;
          const split = evaluateContractPerCase(zDraw, insOn, D, params.coins, L);
          catGross += zDraw;
          catCovered += split.covered;
          catRetained += split.retained;
        }

        // 3. Accrual & Cash reserve accounting
        const accrualOutlay = tRout + insPremTotal + catRetained;
        if (accrualOutlay > monthlyNetRev) {
          deficitMonths++;
        }
        accrual += monthlyNetRev - accrualOutlay;
        if (accrual < 0) isAccrualRuined = true;

        let cashOutlay;
        if (lag > 0) {
          cashOutlay = tRout + insPremTotal + catGross - reimbQueue[t];
          reimbQueue[t + lag] += catCovered;
        } else {
          cashOutlay = accrualOutlay;
        }
        cash += monthlyNetRev - cashOutlay;
        if (cash < 0) isCashRuined = true;

        const normCash = cash / normUnit;
        cashByMonth[t + 1][p] = normCash;
        if (keepPath) keepPath[t + 1] = normCash;

        monthlyGrossEquiv[idxMonthSample++] = accrualOutlay / (N * adminDiv);
      }

      if (isCashRuined) cashRuinCount++;
      if (isAccrualRuined) accrualRuinCount++;
      if (keepPath) {
        samplePaths.push(keepPath);
        sampleRuined.push(isCashRuined);
      }
    }

    // Compute percentiles at each month t for the fan chart
    const p05 = new Float64Array(horizon + 1);
    const p50 = new Float64Array(horizon + 1);
    const p95 = new Float64Array(horizon + 1);
    const scratch = new Float64Array(trials);

    for (let t = 0; t <= horizon; t++) {
      scratch.set(cashByMonth[t]);
      scratch.sort();
      p05[t] = scratch[Math.floor(0.05 * (trials - 1))];
      p50[t] = scratch[Math.floor(0.50 * (trials - 1))];
      p95[t] = scratch[Math.floor(0.95 * (trials - 1))];
    }

    // Sort monthlyGrossEquiv copy to get exact empirical (1 - alpha) quantile & histogram bounds
    const sortedMonthly = new Float64Array(monthlyGrossEquiv);
    sortedMonthly.sort();
    const qIdx = Math.min(
      totalPoolMonths - 1,
      Math.floor(params.conf * totalPoolMonths)
    );
    const empiricalQuantileBill = sortedMonthly[qIdx];

    return {
      deficitRate: deficitMonths / totalPoolMonths,
      cashRuinProb: cashRuinCount / trials,
      accrualRuinProb: accrualRuinCount / trials,
      empiricalQuantileBill: empiricalQuantileBill,
      sortedMonthly: sortedMonthly,
      p05: p05,
      p50: p50,
      p95: p95,
      samplePaths: samplePaths,
      sampleRuined: sampleRuined,
      endMedianMo: p50[horizon],
      endP05Mo: p05[horizon]
    };
  }

  // ------------------------------------------------------------------------
  // 5. High-DPI Canvas Chart Renderers
  // ------------------------------------------------------------------------

  function setupCanvas(canvas) {
    const dpr = window.devicePixelRatio || 1;
    const rect = canvas.parentElement.getBoundingClientRect();
    const w = Math.max(260, Math.floor(rect.width));
    const h = Math.max(200, Math.floor(rect.height));
    if (canvas.width !== Math.floor(w * dpr) || canvas.height !== Math.floor(h * dpr)) {
      canvas.width = Math.floor(w * dpr);
      canvas.height = Math.floor(h * dpr);
    }
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);
    return { ctx: ctx, w: w, h: h };
  }

  function fmtNum(val, decimals) {
    if (!isFinite(val)) return "—";
    const d = decimals !== undefined ? decimals : 2;
    return val.toLocaleString("en-US", {
      minimumFractionDigits: d,
      maximumFractionDigits: d
    });
  }

  function fmtCompact(val) {
    const abs = Math.abs(val);
    if (abs >= 1e6) return (val / 1e6).toFixed(2) + "M";
    if (abs >= 1e4) return (val / 1e3).toFixed(1) + "k";
    return fmtNum(val, abs >= 100 ? 0 : 2);
  }

  // Chart 1: Multi-Month Cash Reserve Trajectories & Fan Chart
  function drawReserveChart(canvas, mc, horizon) {
    const { ctx, w, h } = setupCanvas(canvas);
    const pad = { top: 18, right: 20, bottom: 34, left: 56 };
    const pw = w - pad.left - pad.right;
    const ph = h - pad.top - pad.bottom;

    let yMin = Math.min(0, -0.2);
    let yMax = 1.0;
    for (let t = 0; t <= horizon; t++) {
      if (mc.p05[t] < yMin) yMin = mc.p05[t];
      if (mc.p95[t] > yMax) yMax = mc.p95[t];
    }
    for (let i = 0; i < mc.samplePaths.length; i++) {
      const sp = mc.samplePaths[i];
      for (let t = 0; t <= horizon; t++) {
        if (sp[t] < yMin) yMin = sp[t];
        if (sp[t] > yMax) yMax = sp[t];
      }
    }
    const span = Math.max(0.5, yMax - yMin);
    yMin -= 0.06 * span;
    yMax += 0.08 * span;

    const xOf = function (t) {
      return pad.left + (t / horizon) * pw;
    };
    const yOf = function (v) {
      return pad.top + ((yMax - v) / (yMax - yMin)) * ph;
    };

    // Shade insolvency zone (< 0)
    const yZero = yOf(0);
    if (yZero < pad.top + ph) {
      const topZero = Math.max(pad.top, yZero);
      ctx.fillStyle = "rgba(220, 38, 38, 0.06)";
      ctx.fillRect(pad.left, topZero, pw, pad.top + ph - topZero);
    }

    // Horizontal gridlines
    ctx.strokeStyle = "#e2e8f0";
    ctx.lineWidth = 1;
    ctx.fillStyle = "#64748b";
    ctx.font = "11px Inter, sans-serif";
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    const yTicks = 5;
    for (let i = 0; i <= yTicks; i++) {
      const val = yMin + (i / yTicks) * (yMax - yMin);
      const yy = yOf(val);
      ctx.beginPath();
      ctx.moveTo(pad.left, yy);
      ctx.lineTo(pad.left + pw, yy);
      ctx.stroke();
      ctx.fillText(val.toFixed(1) + "m", pad.left - 7, yy);
    }

    // X-axis ticks
    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    const stepT = horizon <= 12 ? 2 : horizon <= 24 ? 4 : horizon <= 36 ? 6 : 12;
    for (let t = 0; t <= horizon; t += stepT) {
      const xx = xOf(t);
      ctx.fillText("M" + t, xx, pad.top + ph + 8);
    }

    // P5-P95 fan band
    ctx.fillStyle = "rgba(15, 98, 254, 0.16)";
    ctx.beginPath();
    for (let t = 0; t <= horizon; t++) {
      const xx = xOf(t);
      const yy = yOf(mc.p95[t]);
      if (t === 0) ctx.moveTo(xx, yy);
      else ctx.lineTo(xx, yy);
    }
    for (let t = horizon; t >= 0; t--) {
      ctx.lineTo(xOf(t), yOf(mc.p05[t]));
    }
    ctx.closePath();
    ctx.fill();

    // Sample trajectories
    for (let i = 0; i < mc.samplePaths.length; i++) {
      const sp = mc.samplePaths[i];
      const ruined = mc.sampleRuined[i];
      ctx.strokeStyle = ruined ? "rgba(220, 38, 38, 0.65)" : "rgba(100, 116, 139, 0.30)";
      ctx.lineWidth = ruined ? 1.4 : 1.0;
      ctx.beginPath();
      for (let t = 0; t <= horizon; t++) {
        const xx = xOf(t);
        const yy = yOf(sp[t]);
        if (t === 0) ctx.moveTo(xx, yy);
        else ctx.lineTo(xx, yy);
      }
      ctx.stroke();
    }

    // Zero Ruin Threshold Line
    if (yZero >= pad.top && yZero <= pad.top + ph) {
      ctx.save();
      ctx.strokeStyle = "#dc2626";
      ctx.lineWidth = 1.6;
      ctx.setLineDash([5, 4]);
      ctx.beginPath();
      ctx.moveTo(pad.left, yZero);
      ctx.lineTo(pad.left + pw, yZero);
      ctx.stroke();
      ctx.fillStyle = "#dc2626";
      ctx.textAlign = "left";
      ctx.textBaseline = "bottom";
      ctx.font = "bold 11px Inter, sans-serif";
      ctx.fillText("Ruin Threshold (Cash = 0)", pad.left + 6, yZero - 3);
      ctx.restore();
    }

    // Median Cash Trajectory
    ctx.strokeStyle = "#0f62fe";
    ctx.lineWidth = 2.6;
    ctx.beginPath();
    for (let t = 0; t <= horizon; t++) {
      const xx = xOf(t);
      const yy = yOf(mc.p50[t]);
      if (t === 0) ctx.moveTo(xx, yy);
      else ctx.lineTo(xx, yy);
    }
    ctx.stroke();
  }

  // Chart 2: Monthly Per-Capita Cost Distribution vs. Active Bill B
  function drawHistogramChart(canvas, mc, pricing) {
    const { ctx, w, h } = setupCanvas(canvas);
    const pad = { top: 18, right: 18, bottom: 34, left: 46 };
    const pw = w - pad.left - pad.right;
    const ph = h - pad.top - pad.bottom;

    const data = mc.sortedMonthly;
    const n = data.length;
    const bill = pricing.activeGross;

    const minVal = Math.max(0, data[Math.floor(0.002 * n)] * 0.92);
    const p995 = data[Math.min(n - 1, Math.floor(0.996 * n))];
    const maxVal = Math.max(p995 * 1.05, bill * 1.12, minVal + 10);

    const bins = 34;
    const counts = new Int32Array(bins);
    const binWidth = (maxVal - minVal) / bins;

    for (let i = 0; i < n; i++) {
      const v = data[i];
      if (v < minVal) continue;
      const bIdx = Math.min(bins - 1, Math.floor((v - minVal) / binWidth));
      counts[bIdx]++;
    }

    let maxCount = 1;
    for (let b = 0; b < bins; b++) {
      if (counts[b] > maxCount) maxCount = counts[b];
    }

    const xOf = function (v) {
      return pad.left + ((v - minVal) / (maxVal - minVal)) * pw;
    };

    // Gridlines
    ctx.strokeStyle = "#e2e8f0";
    ctx.lineWidth = 1;
    for (let i = 0; i <= 4; i++) {
      const yy = pad.top + (i / 4) * ph;
      ctx.beginPath();
      ctx.moveTo(pad.left, yy);
      ctx.lineTo(pad.left + pw, yy);
      ctx.stroke();
    }

    // Bars
    for (let b = 0; b < bins; b++) {
      const x0 = pad.left + (b / bins) * pw;
      const bw = Math.max(1, pw / bins - 1.5);
      const binMid = minVal + (b + 0.5) * binWidth;
      const barH = (counts[b] / maxCount) * ph;
      ctx.fillStyle = binMid > bill ? "rgba(220, 38, 38, 0.78)" : "rgba(13, 148, 136, 0.75)";
      ctx.fillRect(x0, pad.top + ph - barH, bw, barH);
    }

    // X-axis ticks
    ctx.fillStyle = "#64748b";
    ctx.font = "11px Inter, sans-serif";
    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    for (let i = 0; i <= 4; i++) {
      const v = minVal + (i / 4) * (maxVal - minVal);
      ctx.fillText(fmtCompact(v), xOf(v), pad.top + ph + 8);
    }

    // Vertical Active Bill Line
    if (bill >= minVal && bill <= maxVal) {
      const xBill = xOf(bill);
      ctx.save();
      ctx.strokeStyle = "#0f172a";
      ctx.lineWidth = 2.2;
      ctx.setLineDash([4, 3]);
      ctx.beginPath();
      ctx.moveTo(xBill, pad.top);
      ctx.lineTo(xBill, pad.top + ph);
      ctx.stroke();

      ctx.fillStyle = "#0f172a";
      ctx.font = "bold 11px Inter, sans-serif";
      ctx.textAlign = xBill > pad.left + 0.65 * pw ? "right" : "left";
      const labelX = xBill > pad.left + 0.65 * pw ? xBill - 6 : xBill + 6;
      ctx.fillText("Bill B = " + fmtNum(bill, 1), labelX, pad.top + 4);
      ctx.restore();
    }
  }

  // Chart 3: Pool-Size Scaling Curve (Required Bill vs. N from 50 to 100,000)
  function drawScalingChart(canvas, params, currentPricing) {
    const { ctx, w, h } = setupCanvas(canvas);
    const pad = { top: 18, right: 20, bottom: 34, left: 54 };
    const pw = w - pad.left - pad.right;
    const ph = h - pad.top - pad.bottom;

    const logMin = Math.log10(50);
    const logMax = 5.0;
    const pts = 42;
    const logNs = new Float64Array(pts);
    const curveIns = new Float64Array(pts);
    const curveUnins = new Float64Array(pts);
    const curveRes = new Float64Array(pts);

    let yMin = params.X * 0.85;
    let yMax = params.X * 2.0;

    for (let i = 0; i < pts; i++) {
      const lg = logMin + (i / (pts - 1)) * (logMax - logMin);
      logNs[i] = lg;
      const nVal = Math.round(Math.pow(10, lg));
      const pInsured = computeAnalyticalPricing(params, nVal, true);
      const pUninsured = computeAnalyticalPricing(params, nVal, false);
      curveIns[i] = pInsured.billsGross.cf_jump;
      curveRes[i] = pInsured.billsGross.reserve_lundberg;
      curveUnins[i] = pUninsured.billsGross.cf_jump;
      yMin = Math.min(yMin, curveRes[i] * 0.94);
    }

    // Cap yMax reasonably so extreme N=50 uninsured spikes don't flatten the insured curve
    const currentUnins = computeAnalyticalPricing(params, params.N, false).billsGross.cf_jump;
    yMax = Math.max(
      curveIns[0] * 1.15,
      currentUnins * 1.15,
      currentPricing.activeGross * 1.25
    );

    const xOfLog = function (lg) {
      return pad.left + ((lg - logMin) / (logMax - logMin)) * pw;
    };
    const yOf = function (v) {
      const clamped = Math.min(yMax, Math.max(yMin, v));
      return pad.top + ((yMax - clamped) / (yMax - yMin)) * ph;
    };

    // Gridlines
    ctx.strokeStyle = "#e2e8f0";
    ctx.lineWidth = 1;
    ctx.fillStyle = "#64748b";
    ctx.font = "11px Inter, sans-serif";
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    for (let i = 0; i <= 4; i++) {
      const val = yMin + (i / 4) * (yMax - yMin);
      const yy = yOf(val);
      ctx.beginPath();
      ctx.moveTo(pad.left, yy);
      ctx.lineTo(pad.left + pw, yy);
      ctx.stroke();
      ctx.fillText(fmtCompact(val), pad.left - 6, yy);
    }

    // Log-N ticks
    const tickNs = [50, 200, 1000, 5000, 25000, 100000];
    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    for (let i = 0; i < tickNs.length; i++) {
      const xx = xOfLog(Math.log10(tickNs[i]));
      ctx.fillText(fmtCompact(tickNs[i]), xx, pad.top + ph + 8);
    }

    function plotLine(arr, color, width, dash) {
      ctx.save();
      ctx.strokeStyle = color;
      ctx.lineWidth = width;
      if (dash) ctx.setLineDash(dash);
      ctx.beginPath();
      for (let i = 0; i < pts; i++) {
        const xx = xOfLog(logNs[i]);
        const yy = yOf(arr[i]);
        if (i === 0) ctx.moveTo(xx, yy);
        else ctx.lineTo(xx, yy);
      }
      ctx.stroke();
      ctx.restore();
    }

    plotLine(curveUnins, "#d97706", 2.0, [5, 3]);
    plotLine(curveIns, "#0f62fe", 2.4, null);
    plotLine(curveRes, "#0d9488", 2.0, null);

    // Marker for current N & Active Bill
    const curX = xOfLog(Math.log10(params.N));
    const curY = yOf(currentPricing.activeGross);
    ctx.fillStyle = "#0f172a";
    ctx.beginPath();
    ctx.arc(curX, curY, 5, 0, 2 * Math.PI);
    ctx.fill();
    ctx.strokeStyle = "#ffffff";
    ctx.lineWidth = 1.8;
    ctx.stroke();
  }

  // ------------------------------------------------------------------------
  // 6. Dashboard DOM Binding & State Orchestration
  // ------------------------------------------------------------------------

  let currentSeed = 20261214;

  const els = {
    nLog: document.getElementById("ctrl-N-log"),
    valN: document.getElementById("val-N"),
    X: document.getElementById("ctrl-X"),
    valX: document.getElementById("val-X"),
    cv: document.getElementById("ctrl-cv"),
    valCv: document.getElementById("val-cv"),
    skew: document.getElementById("ctrl-skew"),
    valSkew: document.getElementById("val-skew"),
    rho: document.getElementById("ctrl-rho"),
    valRho: document.getElementById("val-rho"),
    catRate: document.getElementById("ctrl-cat-rate"),
    valCatRate: document.getElementById("val-cat-rate"),
    catMult: document.getElementById("ctrl-cat-mult"),
    valCatMult: document.getElementById("val-cat-mult"),
    catCv: document.getElementById("ctrl-cat-cv"),
    valCatCv: document.getElementById("val-cat-cv"),
    insOn: document.getElementById("ctrl-ins-on"),
    insBlock: document.getElementById("ins-params-block"),
    eta: document.getElementById("ctrl-eta"),
    valEta: document.getElementById("val-eta"),
    ded: document.getElementById("ctrl-ded"),
    valDed: document.getElementById("val-ded"),
    coins: document.getElementById("ctrl-coins"),
    valCoins: document.getElementById("val-coins"),
    cap: document.getElementById("ctrl-cap"),
    lag: document.getElementById("ctrl-lag"),
    conf: document.getElementById("ctrl-conf"),
    reserve: document.getElementById("ctrl-reserve"),
    valReserve: document.getElementById("val-reserve"),
    admin: document.getElementById("ctrl-admin"),
    valAdmin: document.getElementById("val-admin"),
    rule: document.getElementById("ctrl-rule"),
    manualRow: document.getElementById("manual-bill-row"),
    manualBill: document.getElementById("ctrl-manual-bill"),
    valManualBill: document.getElementById("val-manual-bill"),
    horizon: document.getElementById("ctrl-horizon"),
    trials: document.getElementById("ctrl-trials"),
    btnRerun: document.getElementById("btn-rerun"),
    banner: document.getElementById("diagnostic-banner"),
    kpiBill: document.getElementById("kpi-bill"),
    kpiBillSub: document.getElementById("kpi-bill-sub"),
    kpiUnins: document.getElementById("kpi-uninsured"),
    kpiUninsSub: document.getElementById("kpi-uninsured-sub"),
    kpiMonthDef: document.getElementById("kpi-month-def"),
    kpiMonthDefSub: document.getElementById("kpi-month-def-sub"),
    kpiRuin: document.getElementById("kpi-ruin"),
    kpiRuinSub: document.getElementById("kpi-ruin-sub"),
    kpiCat: document.getElementById("kpi-cat"),
    kpiCatSub: document.getElementById("kpi-cat-sub"),
    kpiEndRes: document.getElementById("kpi-end-res"),
    kpiEndResSub: document.getElementById("kpi-end-res-sub"),
    segRoutine: document.getElementById("seg-routine"),
    segIns: document.getElementById("seg-ins"),
    segRetCat: document.getElementById("seg-ret-cat"),
    segSafety: document.getElementById("seg-safety"),
    segAdmin: document.getElementById("seg-admin"),
    breakdownLegend: document.getElementById("breakdown-legend"),
    formulaTbody: document.getElementById("formula-tbody"),
    canvasReserve: document.getElementById("canvas-reserve"),
    canvasHist: document.getElementById("canvas-hist"),
    canvasScale: document.getElementById("canvas-scale")
  };

  function readParamsFromDOM() {
    const rawN = Math.pow(10, parseFloat(els.nLog.value));
    const N = rawN >= 1000 ? Math.round(rawN / 50) * 50 : Math.round(rawN);
    return {
      N: Math.max(50, N),
      X: parseFloat(els.X.value),
      cv: parseFloat(els.cv.value),
      skew: parseFloat(els.skew.value),
      rho: parseFloat(els.rho.value),
      catRate: parseFloat(els.catRate.value),
      catMult: parseFloat(els.catMult.value),
      catCv: parseFloat(els.catCv.value),
      insOn: els.insOn.checked,
      eta: parseFloat(els.eta.value),
      dedMult: parseFloat(els.ded.value),
      coins: parseFloat(els.coins.value),
      capMult: parseFloat(els.cap.value),
      lag: parseInt(els.lag.value, 10),
      conf: parseFloat(els.conf.value),
      reserveMo: parseFloat(els.reserve.value),
      admin: parseFloat(els.admin.value),
      rule: els.rule.value,
      manualBill: parseFloat(els.manualBill.value),
      horizon: parseInt(els.horizon.value, 10),
      trials: parseInt(els.trials.value, 10)
    };
  }

  function applyPreset(presetKey, scrollToTop) {
    const p = PRESETS[presetKey];
    if (!p) return;

    els.nLog.value = Math.log10(p.N).toFixed(5);
    els.X.value = p.X;
    els.cv.value = p.cv;
    els.skew.value = p.skew;
    els.rho.value = p.rho;
    els.catRate.value = p.catRate;
    els.catMult.value = p.catMult;
    els.catCv.value = p.catCv;
    els.insOn.checked = p.insOn;
    els.eta.value = p.eta;
    els.ded.value = p.dedMult;
    els.coins.value = p.coins;
    els.cap.value = String(p.capMult);
    els.lag.value = String(p.lag);
    els.conf.value = String(p.conf);
    els.reserve.value = p.reserveMo;
    els.admin.value = p.admin;
    els.rule.value = p.rule;
    if (p.manualBill !== undefined) {
      els.manualBill.value = p.manualBill;
    }

    document.querySelectorAll(".preset-btn").forEach(function (btn) {
      btn.classList.toggle("active", btn.dataset.preset === presetKey);
    });

    updateAll();

    if (scrollToTop) {
      const simEl = document.getElementById("simulator");
      if (simEl) simEl.scrollIntoView({ behavior: "smooth", block: "start" });
    }
  }

  function updateControlLabels(params) {
    const Y = params.cv * params.X;
    const nBar = (params.catRate / 1000) * params.N;
    const Z = params.catMult * params.X;
    const D = params.dedMult * params.X;

    els.valN.textContent = params.N.toLocaleString("en-US");
    els.valX.textContent = fmtNum(params.X, 0);
    els.valCv.textContent = params.cv.toFixed(1) + " (Y=" + fmtCompact(Y) + ")";
    els.valSkew.textContent = String(params.skew);
    els.valRho.textContent = params.rho.toFixed(3);
    els.valCatRate.textContent =
      params.catRate.toFixed(2) + " (n\u0304=" + fmtNum(nBar, 2) + "/yr)";
    els.valCatMult.textContent =
      params.catMult.toLocaleString("en-US") + "\u00d7 (" + fmtCompact(Z) + ")";
    els.valCatCv.textContent = params.catCv.toFixed(2);
    els.valEta.textContent = Math.round(params.eta * 100) + "%";
    els.valDed.textContent = params.dedMult + "\u00d7 (" + fmtCompact(D) + ")";
    els.valCoins.textContent = Math.round(params.coins * 100) + "%";
    els.valReserve.textContent = params.reserveMo.toFixed(2) + " mo";
    els.valAdmin.textContent = Math.round(params.admin * 100) + "%";
    els.valManualBill.textContent = fmtNum(params.manualBill, 0);

    els.insBlock.classList.toggle("disabled-block", !params.insOn);
    els.manualRow.style.display = params.rule === "manual" ? "block" : "none";
  }

  function updateDiagnosticBanner(params, pricing, mc, uninsPricing) {
    let cls = "diagnostic-banner";
    let html = "";

    if (!params.insOn && params.catRate > 0) {
      cls += " danger";
      html =
        "<strong>Uninsured Catastrophic Jump Regime:</strong> Without stop-loss reinsurance, sparse arrivals (&lambda;<sub>mo</sub> = " +
        fmtNum(pricing.lambdaMo, 3) +
        "/mo) inflict discrete jumps of <strong>" +
        fmtCompact(pricing.cat.meanZ) +
        "</strong> (" +
        fmtNum(pricing.cat.meanZ / (params.N * params.X), 2) +
        "&times; the entire monthly routine budget). Normal CLT underprices tail risk, and multi-year cash ruin reaches <strong>" +
        fmtNum(mc.cashRuinProb * 100, 1) +
        "%</strong>.";
    } else if (params.insOn && params.lag > 0 && mc.cashRuinProb > mc.accrualRuinProb + 0.04) {
      cls += " danger";
      html =
        "<strong>Liquidity / Reimbursement-Lag Trap Detected:</strong> Accrual ruin is only <strong>" +
        fmtNum(mc.accrualRuinProb * 100, 1) +
        "%</strong>, yet <strong>" +
        fmtNum(mc.cashRuinProb * 100, 1) +
        "%</strong> of paths suffer <strong>cash default</strong> because paying " +
        fmtCompact(pricing.cat.meanZ) +
        " upfront and waiting " +
        params.lag +
        " month(s) for insurer reimbursement drains initial cash reserves (" +
        fmtCompact(pricing.R0) +
        "). Negotiate direct settlement (&tau;<sub>lag</sub> = 0) or open a working-capital credit line.";
    } else if (params.insOn && (params.coins >= 0.05 || (params.capMult > 0 && params.capMult < params.catMult))) {
      cls += " warn";
      html =
        "<strong>Residual Catastrophic Exposure (Coinsurance / Cap Trap):</strong> Despite paying P<sub>ins</sub> = " +
        fmtNum(pricing.pIns, 2) +
        "/member, the pool still retains <strong>" +
        fmtCompact(pricing.cat.meanRetained) +
        "</strong> per catastrophic case, re-introducing discrete jump volatility.";
    } else if (params.rho >= 0.008) {
      cls += " warn";
      const floorSd = Math.sqrt(params.rho) * pricing.Y;
      html =
        "<strong>Systemic Correlation Floor Active (&rho; = " +
        params.rho.toFixed(3) +
        "):</strong> Even as N &rarr; &infin;, per-member volatility cannot drop below &radic;&rho;&middot;Y = <strong>" +
        fmtNum(floorSd, 2) +
        "</strong>. Index monthly bills to medical inflation alongside routine risk pooling.";
    } else {
      const savings = uninsPricing.billsGross.cf_jump - pricing.activeGross;
      html =
        "<strong>Well-Structured Risk Architecture:</strong> Stop-loss reinsurance converts catastrophic jump risk into a predictable premium of <strong>" +
        fmtNum(pricing.pIns, 2) +
        "</strong>/member" +
        (savings > 1
          ? " (saving <strong>" +
            fmtNum(savings, 2) +
            "</strong>/member vs. self-insuring 1-month tail spikes)"
          : "") +
        ", achieving a <strong>" +
        fmtNum(mc.cashRuinProb * 100, 1) +
        "%</strong> multi-year cash ruin rate across " +
        params.horizon +
        " months.";
    }

    els.banner.className = cls;
    els.banner.innerHTML = html;
  }

  function updateKPIsAndTables(params, pricing, mc, uninsPricing) {
    const activeBill = pricing.activeGross;
    const pureGross = pricing.pureGross;
    const surchargePct = pureGross > 0 ? ((activeBill - pureGross) / pureGross) * 100 : 0;

    // KPI 1: Active Monthly Bill
    els.kpiBill.textContent = fmtNum(activeBill, 2);
    els.kpiBillSub.textContent =
      "Pure mean: " +
      fmtNum(pureGross, 2) +
      " (+" +
      fmtNum(surchargePct, 1) +
      "% safety margin)";

    // KPI 2: Uninsured Benchmark
    const uninsBill = uninsPricing.billsGross.cf_jump;
    els.kpiUnins.textContent = fmtNum(uninsBill, 2);
    const diffUnins = uninsBill - activeBill;
    els.kpiUninsSub.textContent =
      params.insOn && params.catRate > 0
        ? (diffUnins >= 0 ? "Saves " : "Costs ") +
          fmtNum(Math.abs(diffUnins), 2) +
          "/member vs. self-insuring Z"
        : "Jump-adjusted zero-reserve 1-mo benchmark";

    // KPI 3: Single-Month Deficit Rate
    const defPct = mc.deficitRate * 100;
    const targetAlphaPct = pricing.alpha * 100;
    els.kpiMonthDef.textContent = fmtNum(defPct, 2) + "%";
    els.kpiMonthDef.className =
      "kpi-value " +
      (defPct <= targetAlphaPct * 1.35
        ? "good"
        : defPct <= targetAlphaPct * 3
        ? "warn"
        : "bad");
    els.kpiMonthDefSub.textContent =
      "Target \u03b1 = " +
      fmtNum(targetAlphaPct, 2) +
      "% (MC quantile bill: " +
      fmtNum(mc.empiricalQuantileBill, 2) +
      ")";

    // KPI 4: Multi-Year Cash Ruin Probability
    const ruinPct = mc.cashRuinProb * 100;
    els.kpiRuin.textContent = fmtNum(ruinPct, 1) + "%";
    els.kpiRuin.className =
      "kpi-value " + (ruinPct <= 2.0 ? "good" : ruinPct <= 10.0 ? "warn" : "bad");
    els.kpiRuinSub.textContent =
      params.lag > 0 && params.insOn
        ? "Accrual ruin (no lag): " + fmtNum(mc.accrualRuinProb * 100, 1) + "%"
        : "Over " + params.horizon + " months (R\u2080 = " + params.reserveMo.toFixed(2) + " mo)";

    // KPI 5: Catastrophic Layer
    els.kpiCat.textContent = params.insOn
      ? fmtNum(pricing.pIns, 2)
      : fmtNum(pricing.muCatPure, 2);
    els.kpiCatSub.textContent =
      "Pure \u03bc_cat = " +
      fmtNum(pricing.muCatPure, 2) +
      " (" +
      fmtNum((pricing.muCatPure / params.X) * 100, 0) +
      "% of X) | \u03bb_mo = " +
      fmtNum(pricing.lambdaMo, 3);

    // KPI 6: Ending Reserve
    els.kpiEndRes.textContent = fmtNum(mc.endMedianMo, 2) + " mo";
    els.kpiEndResSub.textContent =
      "5th percentile worst-case: " + fmtNum(mc.endP05Mo, 2) + " mo of N\u00b7X";

    // Stacked Breakdown Bar
    const adminCost = activeBill - pricing.activeNet;
    const safetyNet = Math.max(0, pricing.activeNet - pricing.pureNet);
    const denom = Math.max(1e-6, activeBill);
    const parts = [
      { el: els.segRoutine, val: pricing.X, label: "Routine Mean X", color: "#0f62fe" },
      { el: els.segIns, val: pricing.pIns, label: "Insurance Premium P_ins", color: "#0d9488" },
      { el: els.segRetCat, val: pricing.muRetained, label: "Retained Cat Mean", color: "#d97706" },
      { el: els.segSafety, val: safetyNet, label: "Safety Loading", color: "#7c3aed" },
      { el: els.segAdmin, val: Math.max(0, adminCost), label: "Admin Overhead", color: "#64748b" }
    ];

    let legendHtml = "";
    parts.forEach(function (pt) {
      const pct = Math.max(0, (pt.val / denom) * 100);
      pt.el.style.width = pct.toFixed(2) + "%";
      if (pt.val > 0.005) {
        legendHtml +=
          '<span class="legend-item"><span class="legend-swatch" style="background:' +
          pt.color +
          ';"></span>' +
          pt.label +
          ": <strong>" +
          fmtNum(pt.val, 2) +
          "</strong> (" +
          fmtNum(pct, 1) +
          "%)</span>";
      }
    });
    els.breakdownLegend.innerHTML = legendHtml;

    // Formula Comparison Table
    const rows = [
      {
        key: "cf_jump",
        name: "Skewness + Poisson-Jump Adjusted",
        badge: '<span class="badge badge-blue">Recommended</span>',
        bill: pricing.billsGross.cf_jump,
        note: pricing.isDiscreteJumpRegime
          ? "Cornish-Fisher routine + exact discrete Poisson jump quantile"
          : "Cornish-Fisher Normal-Power expansion for skewed claims"
      },
      {
        key: "clt",
        name: "Baseline Central Limit Theorem (Normal)",
        badge: "",
        bill: pricing.billsGross.clt,
        note:
          params.skew > 8 && params.N < 1000
            ? "Underestimates skewed tail in small pools"
            : !params.insOn && params.catRate > 0 && pricing.lambdaMo < 2
            ? "Invalid for sparse uninsured Poisson jumps (\u03bb_mo < 2)"
            : "Accurate when N is large and catastrophic jumps are insured"
      },
      {
        key: "reserve_lundberg",
        name: "Reserve-Backed Diffusion (Lundberg Rule)",
        badge: '<span class="badge badge-teal">Multi-Month</span>',
        bill: pricing.billsGross.reserve_lundberg,
        note:
          pricing.R0 <= 0
            ? "Requires initial reserve R\u2080 > 0 (falls back to 1-mo rule)"
            : pricing.jumpExceedsReserve
            ? "Warning: single retained jump exceeds R\u2080 (diffusion invalid)"
            : "Targets infinite-horizon ruin \u2264 \u03b1 using R\u2080 = " +
              fmtCompact(pricing.R0)
      },
      {
        key: "cantelli",
        name: "Cantelli Distribution-Free Upper Bound",
        badge: '<span class="badge badge-amber">Worst-Case</span>',
        bill: pricing.billsGross.cantelli,
        note: "Strict one-sided Chebyshev ceiling for any finite-variance distribution"
      },
      {
        key: "mc_empirical",
        name: "Empirical Monte Carlo (" + fmtNum(params.conf * 100, 1) + "% Monthly Quantile)",
        badge: "",
        bill: mc.empiricalQuantileBill,
        note:
          "Measured directly across " +
          (params.trials * params.horizon).toLocaleString("en-US") +
          " simulated pool-months"
      }
    ];

    let tbodyHtml = "";
    rows.forEach(function (r) {
      const margin = r.bill - pureGross;
      const pct = pureGross > 0 ? (margin / pureGross) * 100 : 0;
      const isAct = params.rule === r.key;
      tbodyHtml +=
        '<tr class="' +
        (isAct ? "active-row" : "") +
        '">' +
        "<td>" +
        r.name +
        (r.badge ? " " + r.badge : "") +
        "</td>" +
        '<td class="num">' +
        fmtNum(r.bill, 2) +
        "</td>" +
        '<td class="num">' +
        (margin >= 0 ? "+" : "") +
        fmtNum(margin, 2) +
        "</td>" +
        '<td class="num">' +
        (pct >= 0 ? "+" : "") +
        fmtNum(pct, 1) +
        "%</td>" +
        "<td>" +
        r.note +
        "</td>" +
        "</tr>";
    });
    els.formulaTbody.innerHTML = tbodyHtml;
  }

  let lastState = null;

  function updateAll() {
    const params = readParamsFromDOM();
    updateControlLabels(params);

    const pricing = computeAnalyticalPricing(params);
    const uninsPricing = computeAnalyticalPricing(params, params.N, false);
    const mc = runMonteCarlo(params, pricing, currentSeed);

    lastState = { params: params, pricing: pricing, mc: mc };

    updateDiagnosticBanner(params, pricing, mc, uninsPricing);
    updateKPIsAndTables(params, pricing, mc, uninsPricing);

    drawReserveChart(els.canvasReserve, mc, params.horizon);
    drawHistogramChart(els.canvasHist, mc, pricing);
    drawScalingChart(els.canvasScale, params, pricing);
  }

  // Optional KaTeX progressive enhancement (gracefully keeps HTML math if offline)
  function upgradeMathWithKatex() {
    if (!window.katex) return;
    document.querySelectorAll("[data-tex]").forEach(function (el) {
      try {
        window.katex.render(el.getAttribute("data-tex"), el, {
          displayMode: el.classList.contains("math-block"),
          throwOnError: false
        });
      } catch (_err) {
        // Keep clean HTML fallback
      }
    });
  }

  // Bind all inputs
  function initEvents() {
    const inputs = document.querySelectorAll(
      ".controls-panel input, .controls-panel select"
    );
    inputs.forEach(function (inp) {
      inp.addEventListener("input", function () {
        document.querySelectorAll(".preset-btn").forEach(function (b) {
          b.classList.remove("active");
        });
        updateAll();
      });
      inp.addEventListener("change", updateAll);
    });

    els.btnRerun.addEventListener("click", function () {
      currentSeed = (currentSeed * 1664525 + 1013904223) >>> 0;
      updateAll();
    });

    document.querySelectorAll("[data-preset]").forEach(function (btn) {
      btn.addEventListener("click", function () {
        const isFromArticle = btn.classList.contains("btn-load-example");
        applyPreset(btn.getAttribute("data-preset"), isFromArticle);
      });
    });

    window.addEventListener("resize", function () {
      if (!lastState) return;
      drawReserveChart(els.canvasReserve, lastState.mc, lastState.params.horizon);
      drawHistogramChart(els.canvasHist, lastState.mc, lastState.pricing);
      drawScalingChart(els.canvasScale, lastState.params, lastState.pricing);
    });

    window.addEventListener("load", upgradeMathWithKatex);
  }

  initEvents();
  applyPreset("mid_insured", false);
  upgradeMathWithKatex();
})();
