# Econometric Model Selector

An interactive, 100% client-side web application for automated econometric model estimation, specification search, diagnostic validation, and customizable multi-criteria ranking. Runs entirely in the browser with **zero backend**, **\$0 hosting cost**, and **complete data privacy** (uploaded datasets never leave the user's device).

**Live Application (GitHub Pages):** https://ramonplfx.github.io/econometric_model_selector/

---

## Core Capabilities

### 1. Client-Side Data Ingestion & Common Effective Sample
* Upload **CSV** (`.csv`) or **Excel** (`.xlsx`, with multi-sheet selection) datasets locally, or load the built-in 100-observation macro-financial sample dataset.
* Automatic date-column detection and optional chronological date-range filtering.
* **Strict Common Effective Sample:** Computes the complete-case intersection across the dependent variable ($Y$), all candidate regressors ($X$), `maxLag` truncation, and optional chronological holdout split ($h$) before estimation so every candidate specification is compared on identical observations.

### 2. Model-Specific Estimation & UI Separation

#### OLS (Linear Combinatorial Search)
* Generates all valid subsets of candidate regressors (and optional explicit lags of $Y$ and $X$), enforcing **focus variable** (`var_interes`, at least one required) and **forced variable** constraints.
* Estimates OLS via column-pivoted **Householder QR decomposition** (`tol = 1e-7`, matching R's `stats::lm`) inside a Web Worker.
* Evaluates coefficient $t$-tests, $R^2$, Adjusted $R^2$, R-standard `AIC`/`BIC`, residual diagnostics, and optional 1-step-ahead holdout forecasting (`RMSE`, `MAE`, `MAPE`).
* **Never** computes, displays, or requires the ARDL Bounds cointegration test.

#### ARDL (Dynamic Lag Search & Long-Run Analysis)
* Supports two explicit analytical objectives:
  * **Long-Run Analysis:** Searches lag orders $(p, q_1, \dots, q_k)$, derives the **Unrestricted Error Correction Model (UECM)**, computes **Long-Run Multipliers** with **Delta Method** standard errors, and performs the **Pesaran–Shin–Smith (2001) Bounds $F$-test** (Case II for $k = 1\dots 5$ or Case III for $k = 1\dots 10$) at user-selected $\alpha \in \{1\%, 5\%, 10\%\}$.
  * **Short-Run / Forecasting:** Searches lag orders and evaluates static 1-step or dynamic multi-step holdout forecasts without requiring cointegration testing.
* **Search-Space Budget & Strategy Guardrail:** Exhaustive ARDL search is allowed up to a configurable computational budget (default **5,000** candidate models). Above that threshold, the app warns the user and requires explicit approval to either narrow lag/variable bounds or switch to **Uniform Lag Order** or **Stepwise Coordinate-Descent** (labeled clearly as approximate searches that do not guarantee global optimality).

---

## Model-Selection Methodology

### Step 1: Hard Filters (Eligibility Gate)
Hard filters determine whether a specification is eligible **before** scoring or ranking:
* **Residual Diagnostics (OLS & ARDL):** Breusch–Godfrey serial correlation, Breusch–Pagan (Koenker) heteroskedasticity, Jarque–Bera normality, Ramsey RESET functional form, Max VIF multicollinearity cap, and minimum share of statistically significant regressors.
* **ARDL Long-Run Cointegration Gates:**
  * Separate classification into **Main Long-Run Ranking** (`Cointegrated`, $F > I(1)$), **Inconclusive Bounds** ($I(0) \le F \le I(1)$), **No Cointegration** ($F < I(0)$), and **Failed Restrictions**.
  * Optional negative and significant UECM speed-of-adjustment ($\pi_y < 0$).
  * Cointegration testing and residual diagnostics are evaluated **independently**—passing the Bounds test never implies correct model specification.

### Step 2: Customizable Composite Scoring (`0–100`) & Live Re-Ranking
Eligible models are scored using normalized user weights ($w_{\text{IC}} + w_{\text{Sig}} + w_{\text{Diag}} + w_{\text{Fcst}} = 100\%$):
1. **Information Criteria:** R-standard `AIC`, `BIC`, or `50/50` blend (min-max normalized across eligible models).
2. **Statistical Significance:** Share of non-intercept regressors significant at $\alpha_{\text{sig}}$.
3. **Model Diagnostics:** Diagnostic pass/margin score across Breusch–Godfrey, Breusch–Pagan, Jarque–Bera, and RESET.
4. **Forecasting Performance:** Out-of-sample holdout `RMSE` or `MAE` (automatically disabled and weight redistributed when holdout $h = 0$).

Adjusting any hard filter or weight slider re-evaluates and re-ranks results **instantaneously on the main thread** without re-running Web Worker estimations.

### R-Standard AIC & BIC Conventions
For sample size $n$, residual sum of squares $\text{RSS}$, and $k_{\text{params}} = k_{\text{coef}} + 1$ (regression coefficients including intercept plus $\sigma^2$):

$$\ell = -\frac{n}{2}\left(\ln(2\pi) + 1 + \ln\left(\frac{\text{RSS}}{n}\right)\right)$$

$$\text{AIC} = -2\ell + 2\,k_{\text{params}}, \qquad \text{BIC} = -2\ell + \ln(n)\,k_{\text{params}}$$

This matches R's `stats::logLik()`, `stats::AIC()`, and `stats::BIC()` identically.

---

## Statistical Limitations & Safeguards

* **No-$I(2)$ Assumption (PSS Bounds Test):** Pesaran–Shin–Smith (2001) Bounds testing is valid only when variables are $I(0)$ or $I(1)$. In ARDL Long-Run mode, the app runs an automated first-difference **Augmented Dickey–Fuller (ADF)** check (`tau2`, MacKinnon 2010 critical values) and raises a warning—and blocks equilibrium interpretation—if any series exhibits potential $I(2)$ behavior.
* **Equilibrium Interpretation Guard:** Long-run multipliers are endorsed as equilibrium relationships only when cointegration holds ($F > I(1)$), error-correction is negative and significant ($\pi_y < 0$), no $I(2)$ warning is active, and residual diagnostics pass.
* **Asymptotic Bounds Tables:** Uses asymptotic PSS (2001) critical values (Case II: $k=1\dots 5$; Case III: $k=1\dots 10$) rather than Monte Carlo exact $p$-values ($R = 40{,}000$) to maintain browser responsiveness.
* **Durbin–Watson Advisory:** The Durbin–Watson $p$-value uses normal approximation (`exact = FALSE` in R's `lmtest::dwtest`) and is flagged as advisory when lagged dependent variables are present, where Breusch–Godfrey should be used.
* **Approximate Search Modes:** Uniform-$q$ and stepwise coordinate-descent ARDL searches reduce runtime on large search spaces and do not guarantee finding the globally optimal IC specification.

---

## Local Execution

### Prerequisites
* Node.js 20+ (tested on Node.js v26.15.1 / npm 11.21.3)

### Commands
```bash
# Install dependencies
npm install

# Run the automated unit & R-parity test suite (Vitest)
npm test

# Start the local development server
npm run dev

# Build the production static bundle and preview it locally
npm run build
npm run preview
```

---

## Deployment (GitHub Pages)

The repository includes [`.github/workflows/deploy.yml`](.github/workflows/deploy.yml), which automatically installs dependencies, runs `npm test`, builds `dist/` with Vite (`base: '/econometric_model_selector/'`), and deploys the static artifact to GitHub Pages on every push to `main`.

To enable GitHub Pages on the repository (one-time setup):
1. Open **Settings → Pages** in `https://github.com/ramonplfx/econometric_model_selector`.
2. Under **Build and deployment → Source**, select **GitHub Actions**.
3. Wait for the **Deploy to GitHub Pages** workflow in the **Actions** tab to complete, then visit:
   `https://ramonplfx.github.io/econometric_model_selector/`
