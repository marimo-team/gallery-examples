# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "ambr==0.11.1",
#     "marimo>=0.23.8",
#     "matplotlib>=3.10.0",
#     "numpy>=2.0.0",
#     "polars>=1.18.0",
# ]
# ///

import marimo

__generated_with = "0.23.8"
app = marimo.App(auto_download=["html"])


@app.cell(hide_code=True)
def _():
    import io
    import math
    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    import polars as pl
    import ambr as am

    plt.rcParams.update(
        {
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#cbd5e1",
            "axes.linewidth": 0.9,
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.titleweight": "semibold",
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )

    def render_fig(fig, dpi=105):
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight", facecolor="white")
        plt.close(fig)
        return mo.image(src=buf.getvalue(), style={"maxWidth": "100%", "height": "auto"})

    return am, math, mo, np, pl, plt, render_fig


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Did a third of the boys escape the school flu of 1978?

    In January 1978, influenza swept through an English boarding school of
    **763 boys** living in **11 houses** (one junior house of 113 and ten houses
    of about 65). Over two weeks, **512 boys fell ill**, peaking at **298 in
    bed** on 27 January (*BMJ*, 1978).

    The daily bed counts are one of epidemiology's most famous textbook SIR
    examples — yet that classic fit predicts **744 boys ill**, leaving **232
    missing sick boys**. Below we build the school boy-by-boy in
    [AMBER ABM](https://github.com/a11to1n3/AMBER) (a columnar agent-based
    framework built on Polars) to see *why* daily counts cannot tell what
    happened — and how realistic influenza biology narrows five competing
    explanations down to three.
    """)
    return


@app.cell(hide_code=True)
def _(math, np):
    # Daily observations: 22 January to 4 February 1978 (BMJ, 1978; R package `outbreaks`).
    IN_BED = np.array([3, 8, 26, 76, 225, 298, 258, 233, 189, 128, 68, 29, 14, 4])
    CONVALESCENT = np.array([0, 0, 0, 0, 9, 17, 105, 162, 176, 166, 150, 85, 47, 20])
    ILL_OBSERVED = 512
    BOYS = 763
    HOUSE_SIZES = np.array([113] + [65] * 10)
    HOUSE_NAMES = ["Junior (113)"] + [f"House {i} (65)" for i in range(1, 11)]
    HOUSES = np.repeat(np.arange(11), HOUSE_SIZES)
    DAYS = len(IN_BED)
    EARLIEST = 12
    PER_DAY = 8
    DATE_LABELS = [
        "Jan 22", "Jan 23", "Jan 24", "Jan 25", "Jan 26", "Jan 27", "Jan 28",
        "Jan 29", "Jan 30", "Jan 31", "Feb 1", "Feb 2", "Feb 3", "Feb 4",
    ]

    # Cohesive palette shared across inline SVG, matplotlib charts, and Three.js replay.
    C_SUSCEPTIBLE = "#94a3b8"
    C_INFECTIOUS = "#f59e0b"
    C_SILENT = "#7c3aed"
    C_ILL = "#dc2626"
    C_CONV = "#2563eb"
    C_RECOV = "#059669"
    C_TEXTBOOK = "#d97706"

    STATUS_PALETTE = {
        0: C_SUSCEPTIBLE,
        1: C_INFECTIOUS,
        2: C_SILENT,
        3: C_ILL,
        4: C_CONV,
        5: C_RECOV,
    }
    STATUS_LABELS = {
        0: "Susceptible / immune",
        1: "Infectious (pre-bed)",
        2: "Silent carrier",
        3: "In bed",
        4: "Convalescent",
        5: "Recovered",
    }

    # ABC-SMC median parameter fits recorded in AMBER's school_flu case study.
    PRESETS = {
        "Silent carriers (~32% asymptomatic)": dict(
            R=8.47, latent=0.58, infectious=1.40, shape=4.38,
            in_bed=3.07, bed_shape=4.14, convalescent=1.90, up_shape=3.42,
            start=2.50, own=0.0, immune=0.0, varied=0.0, silent=0.316,
        ),
        "Prior immunity (~31% immune)": dict(
            R=10.75, latent=0.55, infectious=1.46, shape=3.58,
            in_bed=3.01, bed_shape=4.15, convalescent=1.79, up_shape=2.71,
            start=2.53, own=0.0, immune=0.313, varied=0.0, silent=0.0,
        ),
        "Varied susceptibility (CV ≈ 1.58)": dict(
            R=9.68, latent=0.57, infectious=1.47, shape=4.69,
            in_bed=3.10, bed_shape=4.63, convalescent=1.94, up_shape=3.17,
            start=2.44, own=0.0, immune=0.0, varied=1.584, silent=0.0,
        ),
        "All alike (forced fast fit)": dict(
            R=1.71, latent=0.20, infectious=0.51, shape=6.24,
            in_bed=3.07, bed_shape=5.15, convalescent=1.86, up_shape=3.70,
            start=2.56, own=0.0, immune=0.0, varied=0.0, silent=0.0,
        ),
        "Separate houses (42% in-house)": dict(
            R=1.74, latent=0.20, infectious=0.50, shape=7.68,
            in_bed=3.07, bed_shape=4.39, convalescent=1.84, up_shape=3.79,
            start=3.12, own=0.416, immune=0.0, varied=0.0, silent=0.0,
        ),
    }

    def solve_textbook_sir(days=DAYS):
        """Classic homogeneous SIR fit (RK4) to the daily bed counts."""
        def curve(b, c):
            s = np.full(b.shape, BOYS - 3.0)
            i = np.full(b.shape, 3.0)
            rows, h = [i], 1.0 / 20.0

            def slope(s_val, i_val):
                new = b * s_val * i_val / BOYS
                return -new, new - c * i_val

            for _ in range((days - 1) * 20):
                k1 = slope(s, i)
                k2 = slope(s + h / 2 * k1[0], i + h / 2 * k1[1])
                k3 = slope(s + h / 2 * k2[0], i + h / 2 * k2[1])
                k4 = slope(s + h * k3[0], i + h * k3[1])
                s = s + h / 6 * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0])
                i = i + h / 6 * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1])
                rows.append(i)
            return np.array(rows[::20])

        b, c, width = 2.0, 0.5, 0.4
        for _ in range(12):
            gb, gc = np.meshgrid(
                b * np.exp(np.linspace(-width, width, 21)),
                c * np.exp(np.linspace(-width, width, 21)),
            )
            err = ((curve(gb, gc) - IN_BED[:, None, None]) ** 2).mean(axis=0)
            best = np.unravel_index(err.argmin(), err.shape)
            b, c, width = gb[best], gc[best], width / 2.0
        left = 0.5
        for _ in range(1_000):
            left = (BOYS - 3.0) / BOYS * math.exp(-b / c * (1.0 - left))
        return {
            "R": float(b / c),
            "infectious": float(1.0 / c),
            "ill": float(BOYS * (1.0 - left)),
            "error": float(math.sqrt(err.min())),
            "in_bed": curve(np.array(b), np.array(c)),
        }

    TEXTBOOK = solve_textbook_sir()

    def draw_boy_waffle(ax, segments, title, subtitle="", cols=35):
        """Draw all 763 boys as a crisp icon grid colored by final outcome."""
        colors = []
        for count, color in segments:
            colors.extend([color] * int(count))
        colors = (colors + ["#e2e8f0"] * max(0, BOYS - len(colors)))[:BOYS]
        idx = np.arange(BOYS)
        xs = idx % cols
        ys = (BOYS - 1) // cols - (idx // cols)
        ax.scatter(xs, ys, c=colors, marker="s", s=11.5, edgecolors="none")
        ax.set_xlim(-1.0, cols)
        ax.set_ylim(-1.0, (BOYS - 1) // cols + 1.0)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_title(title, fontsize=10, fontweight="semibold", pad=8, color="#0f172a")
        if subtitle:
            ax.text(
                0.5, -0.06, subtitle, transform=ax.transAxes,
                ha="center", va="top", fontsize=8.5, color="#475569",
            )

    return (
        BOYS,
        CONVALESCENT,
        C_CONV,
        C_ILL,
        C_INFECTIOUS,
        C_RECOV,
        C_SILENT,
        C_SUSCEPTIBLE,
        C_TEXTBOOK,
        DATE_LABELS,
        DAYS,
        EARLIEST,
        HOUSES,
        HOUSE_NAMES,
        HOUSE_SIZES,
        ILL_OBSERVED,
        IN_BED,
        PER_DAY,
        PRESETS,
        STATUS_LABELS,
        STATUS_PALETTE,
        TEXTBOOK,
        draw_boy_waffle,
    )


@app.cell(hide_code=True)
def _(
    BOYS,
    C_CONV,
    C_ILL,
    C_INFECTIOUS,
    C_RECOV,
    C_SILENT,
    C_SUSCEPTIBLE,
    C_TEXTBOOK,
    DATE_LABELS,
    ILL_OBSERVED,
    IN_BED,
    TEXTBOOK,
    draw_boy_waffle,
    mo,
    np,
    plt,
    render_fig,
):
    fig_puzzle = plt.figure(figsize=(11.2, 3.8))
    gs = fig_puzzle.add_gridspec(1, 3, width_ratios=[1.55, 1.0, 1.0], wspace=0.24)

    ax_curve = fig_puzzle.add_subplot(gs[0, 0])
    days_x = np.arange(len(DATE_LABELS))
    ax_curve.plot(
        days_x, TEXTBOOK["in_bed"], color=C_TEXTBOOK, lw=2.3, ls="--",
        label=f"Textbook SIR (R₀ = {TEXTBOOK['R']:.2f})",
    )
    ax_curve.scatter(
        days_x, IN_BED, color=C_ILL, s=36, zorder=4, label="1978 BMJ data: boys in bed",
    )
    ax_curve.annotate(
        f"RMSE = {TEXTBOOK['error']:.1f} boys\nLooks like a great fit!",
        xy=(5, IN_BED[5]), xytext=(7.0, 210),
        fontsize=8.2, color="#92400e", fontweight="semibold",
        arrowprops=dict(arrowstyle="->", color=C_TEXTBOOK, lw=1.2, connectionstyle="arc3,rad=-0.12"),
        bbox=dict(boxstyle="round,pad=0.35", fc="#fffbeb", ec="#fcd34d", lw=0.9),
    )
    ax_curve.set_ylim(-12, 375)
    ax_curve.set_xticks(days_x[::3])
    ax_curve.set_xticklabels(DATE_LABELS[::3], fontsize=8.5)
    ax_curve.set_ylabel("Boys in bed")
    ax_curve.set_title("Daily counts: textbook SIR fits closely", pad=10)
    ax_curve.legend(fontsize=8, frameon=False, loc="upper left")
    ax_curve.grid(axis="y", alpha=0.22)

    tb_ill = round(TEXTBOOK["ill"])
    ax_obs = fig_puzzle.add_subplot(gs[0, 1])
    draw_boy_waffle(
        ax_obs,
        [(ILL_OBSERVED, C_ILL), (BOYS - ILL_OBSERVED, C_SUSCEPTIBLE)],
        "1978 Reality (763 boys)",
        f"{ILL_OBSERVED} fell ill  ·  {BOYS - ILL_OBSERVED} stayed well",
    )

    ax_tb = fig_puzzle.add_subplot(gs[0, 2])
    draw_boy_waffle(
        ax_tb,
        [(tb_ill, C_ILL), (BOYS - tb_ill, C_SUSCEPTIBLE)],
        f"Textbook SIR ({tb_ill - ILL_OBSERVED} too many!)",
        f"{tb_ill} predicted ill  ·  {BOYS - tb_ill} stayed well",
    )
    fig_puzzle.suptitle("The Puzzle: A Great Curve Fit With 232 Missing Sick Boys", fontsize=12, fontweight="bold", y=1.03)
    puzzle_img = render_fig(fig_puzzle)

    diagram_html = mo.Html(
        f"""
        <div style="background:#f8fafc;border:1px solid #e2e8f0;border-radius:12px;padding:12px 14px;margin-top:6px;">
          <div style="font-size:12px;font-weight:600;color:#334155;margin-bottom:6px;letter-spacing:0.02em;">
            One boy's timeline in the agent-based model (infections happen <em>before</em> boys go to bed)
          </div>
          <svg viewBox="0 0 880 158" width="100%" style="display:block;font-family:system-ui,-apple-system,sans-serif;" role="img" aria-label="State transition diagram for a single boy in the 1978 boarding-school flu ABM">
            <defs>
              <marker id="arr-dark" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
                <path d="M 0 1 L 10 5 L 0 9 z" fill="#475569"/>
              </marker>
              <marker id="arr-violet" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
                <path d="M 0 1 L 10 5 L 0 9 z" fill="{C_SILENT}"/>
              </marker>
            </defs>
            <rect x="14" y="54" width="110" height="44" rx="10" fill="{C_SUSCEPTIBLE}" fill-opacity="0.22" stroke="{C_SUSCEPTIBLE}" stroke-width="1.8"/>
            <text x="69" y="73" text-anchor="middle" font-size="12" font-weight="600" fill="#0f172a">Susceptible</text>
            <text x="69" y="88" text-anchor="middle" font-size="9.5" fill="#475569">exposed in house/school</text>

            <rect x="160" y="54" width="96" height="44" rx="10" fill="#e2e8f0" stroke="#64748b" stroke-width="1.6"/>
            <text x="208" y="73" text-anchor="middle" font-size="12" font-weight="600" fill="#0f172a">Latent</text>
            <text x="208" y="88" text-anchor="middle" font-size="9.5" fill="#475569">Gamma duration</text>

            <rect x="292" y="54" width="128" height="44" rx="10" fill="{C_INFECTIOUS}" fill-opacity="0.22" stroke="{C_INFECTIOUS}" stroke-width="1.8"/>
            <text x="356" y="73" text-anchor="middle" font-size="12" font-weight="600" fill="#0f172a">Infectious</text>
            <text x="356" y="88" text-anchor="middle" font-size="9.5" fill="#78350f">spreads flu pre-bed</text>

            <rect x="466" y="20" width="116" height="42" rx="10" fill="{C_ILL}" fill-opacity="0.18" stroke="{C_ILL}" stroke-width="1.8"/>
            <text x="524" y="38" text-anchor="middle" font-size="12" font-weight="600" fill="#7f1d1d">In bed</text>
            <text x="524" y="52" text-anchor="middle" font-size="9.5" fill="#991b1b">isolated · counted</text>

            <rect x="616" y="20" width="116" height="42" rx="10" fill="{C_CONV}" fill-opacity="0.18" stroke="{C_CONV}" stroke-width="1.8"/>
            <text x="674" y="38" text-anchor="middle" font-size="12" font-weight="600" fill="#1e3a8a">Convalescent</text>
            <text x="674" y="52" text-anchor="middle" font-size="9.5" fill="#1d4ed8">up · counted</text>

            <rect x="466" y="96" width="266" height="38" rx="10" fill="{C_SILENT}" fill-opacity="0.13" stroke="{C_SILENT}" stroke-width="1.8" stroke-dasharray="5,3"/>
            <text x="599" y="113" text-anchor="middle" font-size="11.5" font-weight="600" fill="#5b21b6">Silent carrier bypass (probability p)</text>
            <text x="599" y="126" text-anchor="middle" font-size="9.5" fill="#6d28d9">spreads flu just as long · never enters bed counts</text>

            <rect x="768" y="54" width="98" height="44" rx="10" fill="{C_RECOV}" fill-opacity="0.18" stroke="{C_RECOV}" stroke-width="1.8"/>
            <text x="817" y="73" text-anchor="middle" font-size="12" font-weight="600" fill="#065f46">Recovered</text>
            <text x="817" y="88" text-anchor="middle" font-size="9.5" fill="#047857">no longer sheds</text>

            <rect x="14" y="10" width="128" height="24" rx="12" fill="#f1f5f9" stroke="#64748b" stroke-width="1.2" stroke-dasharray="4,2"/>
            <text x="78" y="25" text-anchor="middle" font-size="9.5" font-weight="600" fill="#334155">Immune beforehand</text>
            <line x1="69" y1="34" x2="69" y2="52" stroke="#64748b" stroke-width="1.2" stroke-dasharray="3,2"/>

            <line x1="124" y1="76" x2="157" y2="76" stroke="#475569" stroke-width="1.7" marker-end="url(#arr-dark)"/>
            <line x1="256" y1="76" x2="289" y2="76" stroke="#475569" stroke-width="1.7" marker-end="url(#arr-dark)"/>
            <path d="M 420 68 L 443 68 L 443 41 L 463 41" fill="none" stroke="#475569" stroke-width="1.7" marker-end="url(#arr-dark)"/>
            <line x1="582" y1="41" x2="613" y2="41" stroke="#475569" stroke-width="1.7" marker-end="url(#arr-dark)"/>
            <path d="M 732 41 L 750 41 L 750 68 L 765 68" fill="none" stroke="#475569" stroke-width="1.7" marker-end="url(#arr-dark)"/>
            <path d="M 420 84 L 443 84 L 443 115 L 463 115" fill="none" stroke="{C_SILENT}" stroke-width="1.7" stroke-dasharray="5,3" marker-end="url(#arr-violet)"/>
            <path d="M 732 115 L 750 115 L 750 84 L 765 84" fill="none" stroke="{C_SILENT}" stroke-width="1.7" stroke-dasharray="5,3" marker-end="url(#arr-violet)"/>
          </svg>
        </div>
        """
    )

    mo.vstack([puzzle_img, diagram_html], gap=0.6)
    return


@app.cell
def _(BOYS, CONVALESCENT, DAYS, EARLIEST, HOUSES, HOUSE_SIZES, ILL_OBSERVED, IN_BED, PER_DAY, am, np):
    def rms_distance(in_bed, convalescent, ill):
        sq = (
            ((in_bed - IN_BED) ** 2).mean(axis=1)
            + ((convalescent - CONVALESCENT) ** 2).mean(axis=1)
            + (ill - ILL_OBSERVED) ** 2
        )
        return np.sqrt(sq / 3.0)

    def generation_time(params):
        # Mean time (days) from a boy's infection to the infections he causes:
        # E[I^2] / (2 E[I]) = mean * (1 + 1 / shape) / 2, plus one step (1 / PER_DAY).
        return (
            params["latent"]
            + params["infectious"] * (1.0 + 1.0 / params["shape"]) / 2.0
            + 1.0 / PER_DAY
        )

    class SchoolFlu(am.Model):
        """Vectorized AMBER ensemble holding ``n_schools`` copies of the 763-boy school."""

        def setup(self):
            schools = len(self.p.table["R"])
            school = np.repeat(np.arange(schools), BOYS)
            zeros = np.zeros(schools * BOYS)
            self.add_agents(
                schools * BOYS,
                school=school,
                house=np.tile(HOUSES, schools) + school * 11,
                caught=zeros, latent=zeros, to_bed=zeros,
                up=zeros, well=zeros, easy=zeros, silent=zeros,
            )
            self.counts = {"in_bed": [], "convalescent": []}

        def _begin(self):
            rng = self.rng
            school = self.agents.array("school")
            p = {k: np.asarray(v, dtype=float) for k, v in self.p.table.items()}
            size, schools = school.size, len(p["R"])

            def gamma(shape):
                return rng.standard_gamma(shape, size) / shape

            def days(mean, shape):
                return p[mean][school] * gamma(p[shape][school])

            latent = days("latent", "shape")
            to_bed = latent + days("infectious", "shape")
            up = to_bed + days("in_bed", "bed_shape")
            well = up + days("convalescent", "up_shape")

            easy = (rng.random(size) >= p["immune"][school]).astype(float)
            if float(p["varied"].max()) > 0:
                easy = easy * gamma(1.0 / (p["varied"][school] ** 2))

            caught = np.full(size, np.inf)
            caught[rng.integers(0, BOYS, schools) + np.arange(schools) * BOYS] = -p["start"]

            self.agents.set(
                caught=caught, latent=latent, to_bed=to_bed, up=up, well=well,
                silent=(rng.random(size) < p["silent"][school]).astype(float),
                easy=easy * (p["R"] / p["infectious"])[school],
            )
            self.own = p["own"][:, None]
            self.house_size = HOUSE_SIZES

        def step(self):
            if self.t == 0:
                self._begin()
            dt = 1.0 / PER_DAY
            now = self.t * dt - EARLIEST
            house, caught, latent, to_bed, easy = self.agents.array(
                "house", "caught", "latent", "to_bed", "easy"
            )
            infectious = ((now - caught) >= latent) & ((now - caught) < to_bed)
            sick = np.bincount(
                house, weights=infectious, minlength=11 * len(self.own)
            ).reshape(-1, 11)
            risk = (
                self.own * sick / self.house_size
                + (1.0 - self.own) * sick.sum(axis=1, keepdims=True) / BOYS
            ).ravel()
            catches = self.rng.random(caught.size) < -np.expm1(-easy * risk[house] * dt)
            self.agents.caught = np.where(np.isinf(caught) & catches, now + dt, caught)
            day, rest = divmod(self.t + 1, PER_DAY)
            if rest == 0 and day >= EARLIEST:
                self._count(day - EARLIEST)

        def _count(self, now):
            school, caught, to_bed, up, well, silent = self.agents.array(
                "school", "caught", "to_bed", "up", "well", "silent"
            )
            since, schools = now - caught, len(self.own)
            falls_ill = (silent == 0) & (since >= to_bed)
            self.counts["in_bed"].append(
                np.bincount(school, weights=falls_ill & (since < up), minlength=schools)
            )
            self.counts["convalescent"].append(
                np.bincount(
                    school,
                    weights=falls_ill & (since >= up) & (since < well),
                    minlength=schools,
                )
            )
            self.ill = np.bincount(school, weights=falls_ill, minlength=schools)
            self.infected = np.bincount(school, weights=(since >= 0), minlength=schools)

    def run_schools_ensemble(params, n_schools, seed):
        table = {k: np.full(n_schools, float(v)) for k, v in params.items()}
        model = SchoolFlu(
            {
                "table": table,
                "seed": int(seed),
                "show_progress": False,
                "steps": (EARLIEST + DAYS - 1) * PER_DAY,
            }
        ).cpu(mode="vectorized")
        model.run()
        return (
            np.asarray(model.counts["in_bed"]).T,
            np.asarray(model.counts["convalescent"]).T,
            model.ill,
            model.infected,
        )

    def _dorm_coordinates():
        xs, ys = [], []
        for h in range(11):
            count = int(HOUSE_SIZES[h])
            cols = 12 if h == 0 else 9
            ox = (h % 4) * 12.0
            oy = (2 - h // 4) * 10.0
            idx = np.arange(count)
            xs.append(ox + (idx % cols) * 0.85)
            ys.append(oy + (idx // cols) * 0.85)
        return np.concatenate(xs), np.concatenate(ys)

    class SingleSchoolReplay(am.Model):
        """One 763-boy school laid out across 11 dorm blocks, stepping 1 day per frame."""

        def setup(self):
            p = self.p.params
            x, y = _dorm_coordinates()
            rng = self.rng

            def gamma(shape):
                return rng.standard_gamma(shape, BOYS) / shape

            latent = p["latent"] * gamma(p["shape"])
            to_bed = latent + p["infectious"] * gamma(p["shape"])
            up = to_bed + p["in_bed"] * gamma(p["bed_shape"])
            well = up + p["convalescent"] * gamma(p["up_shape"])

            easy = (rng.random(BOYS) >= p["immune"]).astype(float)
            if p["varied"] > 0:
                easy = easy * gamma(1.0 / (p["varied"] ** 2))
            easy = easy * (p["R"] / p["infectious"])

            caught = np.full(BOYS, np.inf)
            caught[int(rng.integers(0, BOYS))] = -p["start"]
            silent = (rng.random(BOYS) < p["silent"]).astype(float)

            self._house = HOUSES
            self._house_size = HOUSE_SIZES
            self._own = float(p["own"])
            self._caught = caught
            self._latent = latent
            self._to_bed = to_bed
            self._up = up
            self._well = well
            self._easy = easy
            self._silent = silent
            self._substep = 0

            dt = 1.0 / PER_DAY
            for _ in range(EARLIEST * PER_DAY):
                self._advance(self._substep * dt - EARLIEST, dt)
                self._substep += 1

            status = self._status_at(0.0)
            self.add_agents(BOYS, x=x, y=y, status=status)
            self.record_model("in_bed", int((status == 3).sum()))
            self.record_model("convalescent", int((status == 4).sum()))

        def _advance(self, now, dt):
            since = now - self._caught
            infectious = (since >= self._latent) & (since < self._to_bed)
            sick = np.bincount(self._house, weights=infectious, minlength=11)
            risk = (
                self._own * sick / self._house_size
                + (1.0 - self._own) * sick.sum() / BOYS
            )
            catches = self.rng.random(BOYS) < -np.expm1(
                -self._easy * risk[self._house] * dt
            )
            self._caught = np.where(np.isinf(self._caught) & catches, now + dt, self._caught)

        def _status_at(self, now):
            since = now - self._caught
            st = np.zeros(BOYS, dtype=np.int64)
            is_inf = (since >= self._latent) & (since < self._to_bed)
            st[is_inf & (self._silent == 0)] = 1
            st[is_inf & (self._silent == 1)] = 2
            st[(self._silent == 0) & (since >= self._to_bed) & (since < self._up)] = 3
            st[(self._silent == 0) & (since >= self._up) & (since < self._well)] = 4
            st[(self._silent == 0) & (since >= self._well)] = 5
            st[(self._silent == 1) & (since >= self._to_bed)] = 5
            return st

        def house_outcomes(self):
            since = (DAYS - 1) - self._caught
            fell_ill = (self._silent == 0) & (since >= self._to_bed)
            silent_inf = (self._silent == 1) & (since >= 0)
            return (
                np.bincount(self._house, weights=fell_ill, minlength=11),
                np.bincount(self._house, weights=silent_inf, minlength=11),
            )

        def step(self):
            dt = 1.0 / PER_DAY
            for _ in range(PER_DAY):
                self._advance(self._substep * dt - EARLIEST, dt)
                self._substep += 1
            self.agents.status = self._status_at(self.t + 1.0)

        def update(self):
            status = self.agents.status.to_numpy()
            self.record_model("in_bed", int((status == 3).sum()))
            self.record_model("convalescent", int((status == 4).sum()))

    return SingleSchoolReplay, generation_time, rms_distance, run_schools_ensemble


@app.cell(hide_code=True)
def _(mo):
    eq_p = mo.ui.slider(
        0.05, 0.55, step=0.05, value=0.32,
        label="Hidden share p (silent in A / immune in B)",
    )
    eq_R = mo.ui.slider(
        3.0, 12.0, step=0.5, value=8.5,
        label="School A reproduction number R",
    )
    mo.vstack(
        [
            mo.md(r"""
            ## Why daily counts can never decide

            Compare two completely different schools with the same hidden share $p$:

            - **School A (Silent carriers):** a fraction $p$ of infected boys spread the flu silently; reproduction number is $R$.
            - **School B (Prior immunity):** a fraction $p$ of boys cannot be infected; reproduction number is $R / (1 - p)$.

            Drag $p$ or $R$ — the daily curves stay virtually identical, while a blood test would see two opposite worlds.
            """),
            mo.hstack([eq_p, eq_R], justify="start", gap=2.0),
        ],
        gap=0.5,
    )
    return eq_R, eq_p


@app.cell(hide_code=True)
def _(
    BOYS,
    CONVALESCENT,
    C_CONV,
    C_ILL,
    C_SILENT,
    C_SUSCEPTIBLE,
    DATE_LABELS,
    IN_BED,
    draw_boy_waffle,
    eq_R,
    eq_p,
    mo,
    np,
    plt,
    render_fig,
    run_schools_ensemble,
):
    _p_val = float(eq_p.value)
    _R_a = float(eq_R.value)
    _R_b = _R_a / (1.0 - _p_val)
    _shared = dict(
        latent=0.56, infectious=1.43, shape=4.0,
        in_bed=3.04, bed_shape=4.15, convalescent=1.85, up_shape=3.1,
        start=2.50, own=0.0, varied=0.0,
    )
    _bed_a, _conv_a, _ill_a, _inf_a = run_schools_ensemble(
        {**_shared, "R": _R_a, "silent": _p_val, "immune": 0.0}, n_schools=80, seed=7
    )
    _bed_b, _conv_b, _ill_b, _inf_b = run_schools_ensemble(
        {**_shared, "R": _R_b, "silent": 0.0, "immune": _p_val}, n_schools=80, seed=11
    )

    _x = np.arange(len(DATE_LABELS))
    _fig, _axes = plt.subplots(2, 2, figsize=(10.6, 6.2), gridspec_kw={"height_ratios": [1.25, 1.0]})

    _qa_bed = np.quantile(_bed_a, [0.1, 0.5, 0.9], axis=0)
    _qb_bed = np.quantile(_bed_b, [0.1, 0.5, 0.9], axis=0)
    _axes[0, 0].fill_between(_x, _qa_bed[0], _qa_bed[2], color=C_SILENT, alpha=0.14)
    _axes[0, 0].plot(_x, _qa_bed[1], color=C_SILENT, lw=2.3, label=f"School A: silent ({_p_val:.0%}), R={_R_a:.1f}")
    _axes[0, 0].plot(_x, _qb_bed[1], color="#0f766e", lw=2.2, ls="--", label=f"School B: immune ({_p_val:.0%}), R={_R_b:.1f}")
    _axes[0, 0].scatter(_x, IN_BED, color=C_ILL, s=26, zorder=4, label="1978 BMJ data")
    _axes[0, 0].set_xticks(_x[::3])
    _axes[0, 0].set_xticklabels(DATE_LABELS[::3], fontsize=8.5)
    _axes[0, 0].set_ylabel("Boys")
    _axes[0, 0].set_title("What the school doctor sees — In bed")
    _axes[0, 0].legend(fontsize=7.7, frameon=False)
    _axes[0, 0].grid(axis="y", alpha=0.22)

    _qa_conv = np.quantile(_conv_a, [0.1, 0.5, 0.9], axis=0)
    _qb_conv = np.quantile(_conv_b, [0.1, 0.5, 0.9], axis=0)
    _axes[0, 1].fill_between(_x, _qa_conv[0], _qa_conv[2], color=C_SILENT, alpha=0.14)
    _axes[0, 1].plot(_x, _qa_conv[1], color=C_SILENT, lw=2.3, label="School A: silent carriers")
    _axes[0, 1].plot(_x, _qb_conv[1], color="#0f766e", lw=2.2, ls="--", label="School B: prior immunity")
    _axes[0, 1].scatter(_x, CONVALESCENT, color=C_CONV, marker="s", s=24, zorder=4, label="1978 BMJ data")
    _axes[0, 1].set_xticks(_x[::3])
    _axes[0, 1].set_xticklabels(DATE_LABELS[::3], fontsize=8.5)
    _axes[0, 1].set_title("What the school doctor sees — Convalescent")
    _axes[0, 1].legend(fontsize=7.7, frameon=False)
    _axes[0, 1].grid(axis="y", alpha=0.22)

    _a_ill = round(float(np.median(_ill_a)))
    _a_inf = round(float(np.median(_inf_a)))
    _a_sil = max(0, _a_inf - _a_ill)
    _a_esc = max(0, BOYS - _a_inf)
    draw_boy_waffle(
        _axes[1, 0],
        [(_a_ill, C_ILL), (_a_sil, C_SILENT), (_a_esc, C_SUSCEPTIBLE)],
        f"What a blood test reveals — School A ({_a_inf} infected)",
        f"{_a_ill} ill  ·  {_a_sil} silent carriers  ·  {_a_esc} escaped",
    )

    _b_ill = round(float(np.median(_ill_b)))
    _b_esc = max(0, BOYS - _b_ill)
    draw_boy_waffle(
        _axes[1, 1],
        [(_b_ill, C_ILL), (_b_esc, C_SUSCEPTIBLE)],
        f"What a blood test reveals — School B ({_b_ill} infected)",
        f"{_b_ill} ill  ·  0 silent carriers  ·  {_b_esc} protected / escaped",
    )
    _fig.tight_layout(h_pad=1.6)

    _callout = mo.callout(
        mo.md(
            f"**Same daily curve, opposite hidden reality:** School A leaves **{_a_esc} boys uninfected** "
            f"and School B leaves **{_b_esc} boys uninfected**. At Christ's Hospital boarding school in "
            "February 1978, annual blood samples showed **27 of 29 boys (93%) were infected** — "
            "and 6 had no symptoms (Davies et al., 1984)."
        ),
        kind="info",
    )
    mo.vstack([render_fig(_fig), _callout], gap=0.6)
    return


@app.cell(hide_code=True)
def _(PRESETS, mo):
    preset = mo.ui.dropdown(
        options=list(PRESETS.keys()),
        value="Silent carriers (~32% asymptomatic)",
        label="Explanation preset (ABC median fit)",
    )
    return (preset,)


@app.cell(hide_code=True)
def _(PRESETS, mo, preset):
    base = PRESETS[preset.value]
    s_R = mo.ui.slider(1.0, 20.0, step=0.1, value=float(base["R"]), label="R (new infections per case)")
    s_latent = mo.ui.slider(0.1, 2.5, step=0.05, value=float(base["latent"]), label="Latent period (days)")
    s_inf = mo.ui.slider(0.3, 3.5, step=0.05, value=float(base["infectious"]), label="Infectious period (days)")
    s_immune = mo.ui.slider(0.0, 0.7, step=0.01, value=float(base["immune"]), label="Share immune beforehand")
    s_silent = mo.ui.slider(0.0, 0.7, step=0.01, value=float(base["silent"]), label="Share silent carriers")
    s_varied = mo.ui.slider(0.0, 2.5, step=0.05, value=float(base["varied"]), label="Susceptibility CV")
    s_own = mo.ui.slider(0.0, 1.0, step=0.02, value=float(base["own"]), label="Contacts in own house")
    s_schools = mo.ui.slider(50, 300, step=25, value=150, label="Simulated schools")
    s_seed = mo.ui.number(start=1, stop=9999, value=42, step=1, label="Random seed")

    mo.vstack(
        [
            mo.md("## Interactive 5-hypothesis sandbox"),
            preset,
            mo.hstack([s_R, s_latent, s_inf], justify="start", gap=1.5),
            mo.hstack([s_immune, s_silent, s_varied, s_own], justify="start", gap=1.5),
            mo.hstack([s_schools, s_seed], justify="start", gap=1.5),
        ],
        gap=0.65,
    )
    return base, s_R, s_immune, s_inf, s_latent, s_own, s_schools, s_seed, s_silent, s_varied


@app.cell(hide_code=True)
def _(
    base,
    generation_time,
    rms_distance,
    run_schools_ensemble,
    s_R,
    s_immune,
    s_inf,
    s_latent,
    s_own,
    s_schools,
    s_seed,
    s_silent,
    s_varied,
):
    current_params = {
        **base,
        "R": float(s_R.value),
        "latent": float(s_latent.value),
        "infectious": float(s_inf.value),
        "immune": float(s_immune.value),
        "silent": float(s_silent.value),
        "varied": float(s_varied.value),
        "own": float(s_own.value),
    }
    in_bed, convalescent, ill, infected = run_schools_ensemble(
        current_params, int(s_schools.value), int(s_seed.value)
    )
    distances = rms_distance(in_bed, convalescent, ill)
    gen_days = generation_time(current_params)
    return convalescent, current_params, distances, gen_days, ill, in_bed, infected


@app.cell(hide_code=True)
def _(
    CONVALESCENT,
    C_CONV,
    C_ILL,
    C_SILENT,
    C_TEXTBOOK,
    DATE_LABELS,
    ILL_OBSERVED,
    IN_BED,
    TEXTBOOK,
    convalescent,
    distances,
    gen_days,
    ill,
    in_bed,
    infected,
    mo,
    np,
    plt,
    render_fig,
    s_schools,
):
    _med_ill = float(np.median(ill))
    _med_inf = float(np.median(infected))
    _med_err = float(np.median(distances))
    _speed_ok = "Yes (1.5–2.7 d)" if 1.5 <= gen_days <= 2.7 else "Too fast / slow"
    _tb_ill = round(TEXTBOOK["ill"])

    _stats = mo.hstack(
        [
            mo.stat(label="Median boys ill", value=f"{_med_ill:.0f}", caption=f"Observed: {ILL_OBSERVED} (textbook: {_tb_ill})"),
            mo.stat(label="Median infected", value=f"{_med_inf:.0f}", caption="Includes silent cases"),
            mo.stat(label="Median RMS error", value=f"{_med_err:.1f} boys", caption=f"Across {s_schools.value} schools"),
            mo.stat(label="Generation time", value=f"{gen_days:.2f} days", caption=f"Realistic flu: {_speed_ok}"),
        ],
        widths="equal",
        gap=1.0,
    )

    _x = np.arange(len(DATE_LABELS))
    _bed_q = np.quantile(in_bed, [0.05, 0.5, 0.95], axis=0)
    _conv_q = np.quantile(convalescent, [0.05, 0.5, 0.95], axis=0)

    _fig, (_ax1, _ax2) = plt.subplots(1, 2, figsize=(10.8, 3.8))
    _ax1.plot(_x, TEXTBOOK["in_bed"], color=C_TEXTBOOK, lw=1.4, ls=":", alpha=0.85, label="Textbook SIR (in bed)")
    _ax1.fill_between(_x, _bed_q[0], _bed_q[2], color=C_ILL, alpha=0.17)
    _ax1.plot(_x, _bed_q[1], color=C_ILL, lw=2.1, label="In bed (median & 90% band)")
    _ax1.scatter(_x, IN_BED, color="#7f1d1d", s=26, zorder=4, label="1978 data: in bed")
    _ax1.fill_between(_x, _conv_q[0], _conv_q[2], color=C_CONV, alpha=0.15)
    _ax1.plot(_x, _conv_q[1], color=C_CONV, lw=2.1, label="Convalescent (median & 90% band)")
    _ax1.scatter(_x, CONVALESCENT, color="#1e3a8a", marker="s", s=22, zorder=4, label="1978 data: convalescent")
    _ax1.set_xticks(_x[::2])
    _ax1.set_xticklabels(DATE_LABELS[::2], fontsize=8.5)
    _ax1.set_ylabel("Boys")
    _ax1.set_title("Daily epidemic curve vs. 1978 data")
    _ax1.legend(fontsize=7.6, frameon=False)
    _ax1.grid(axis="y", alpha=0.22)

    _ax2.hist(ill, bins=24, color=C_ILL, alpha=0.60, edgecolor="white", label="Total fell ill")
    _ax2.hist(infected, bins=24, color=C_SILENT, alpha=0.38, edgecolor="white", label="Total infected")
    _ax2.axvline(ILL_OBSERVED, color="#111827", lw=2.0, ls="--", label=f"Observed ill ({ILL_OBSERVED})")
    _ax2.axvline(_tb_ill, color=C_TEXTBOOK, lw=1.8, ls=":", label=f"Textbook SIR ({_tb_ill})")
    _ax2.set_xlabel("Boys (out of 763)")
    _ax2.set_ylabel("Simulated schools")
    _ax2.set_title("Final outbreak size distribution")
    _ax2.legend(fontsize=7.8, frameon=False)
    _ax2.grid(axis="y", alpha=0.22)

    _fig.tight_layout()
    mo.vstack([_stats, render_fig(_fig)], gap=0.8)
    return


@app.cell(hide_code=True)
def _(
    BOYS,
    C_ILL,
    C_RECOV,
    C_SILENT,
    C_SUSCEPTIBLE,
    ILL_OBSERVED,
    PRESETS,
    generation_time,
    mo,
    np,
    pl,
    plt,
    render_fig,
    rms_distance,
    run_schools_ensemble,
):
    _short_labels = {
        "Silent carriers (~32% asymptomatic)": "Silent carriers",
        "Prior immunity (~31% immune)": "Prior immunity",
        "Varied susceptibility (CV ≈ 1.58)": "Varied susceptibility",
        "All alike (forced fast fit)": "All alike",
        "Separate houses (42% in-house)": "Separate houses",
    }
    _offsets = {
        "Silent carriers": (-10, 12, "right"),
        "Prior immunity": (12, 6, "left"),
        "Varied susceptibility": (12, -10, "left"),
        "All alike": (12, -1, "left"),
        "Separate houses": (12, -1, "left"),
    }

    _rows = []
    _plot_pts = []
    for _idx, (_label, _params) in enumerate(PRESETS.items()):
        _b, _c, _n_ill, _n_inf = run_schools_ensemble(_params, n_schools=100, seed=100 + _idx)
        _err = float(np.median(rms_distance(_b, _c, _n_ill)))
        _gt = generation_time(_params)
        _m_ill = round(float(np.median(_n_ill)))
        _m_inf = round(float(np.median(_n_inf)))
        _ok = 1.5 <= _gt <= 2.7
        _plot_pts.append((_short_labels[_label], _gt, _err, _m_ill, max(0, _m_inf - _m_ill), max(0, BOYS - _m_inf), _ok))
        _rows.append(
            {
                "Explanation": _label,
                "Median ill (obs 512)": _m_ill,
                "Median infected": _m_inf,
                "Median RMS error (boys)": round(_err, 1),
                "Generation time (days)": round(_gt, 2),
                "Matches flu speed (1.5-2.7 d)": "Yes" if _ok else "Too fast",
            }
        )

    _fig, (_ax_map, _ax_bar) = plt.subplots(1, 2, figsize=(11.0, 3.9), gridspec_kw={"width_ratios": [1.15, 1.1]})
    _ax_map.axvspan(1.5, 2.7, color=C_RECOV, alpha=0.14, label="Human flu challenge range (1.5–2.7 d)")
    _ax_map.axvline(1.5, color=C_RECOV, lw=1.0, ls="--", alpha=0.7)
    _ax_map.axvline(2.7, color=C_RECOV, lw=1.0, ls="--", alpha=0.7)
    for _name, _gt, _err, _, _, _, _ok in _plot_pts:
        _col = C_RECOV if _ok else C_ILL
        _ax_map.scatter([_gt], [_err], color=_col, s=85, edgecolors="white", linewidths=1.2, zorder=4)
        _dx, _dy, _ha = _offsets[_name]
        _ax_map.annotate(
            _name, (_gt, _err), xytext=(_dx, _dy), textcoords="offset points",
            ha=_ha, va="center", fontsize=8.5, fontweight="semibold", color="#1e293b",
        )
    _ax_map.set_xlim(0.35, 2.85)
    _ax_map.set_ylim(18, 86)
    _ax_map.set_xlabel("Implied generation time (days)")
    _ax_map.set_ylabel("Median RMS error (boys, lower is better)")
    _ax_map.set_title("Speed vs. Fit: two explanations break flu biology")
    _ax_map.legend(fontsize=7.8, frameon=False, loc="upper right")
    _ax_map.grid(alpha=0.22)

    _names = [pt[0] for pt in _plot_pts][::-1]
    _ills = np.array([pt[3] for pt in _plot_pts][::-1])
    _sils = np.array([pt[4] for pt in _plot_pts][::-1])
    _escs = np.array([pt[5] for pt in _plot_pts][::-1])
    _y = np.arange(len(_names))

    _ax_bar.barh(_y, _ills, color=C_ILL, alpha=0.86, label="Fell ill")
    _ax_bar.barh(_y, _sils, left=_ills, color=C_SILENT, alpha=0.85, label="Infected silently")
    _ax_bar.barh(_y, _escs, left=_ills + _sils, color=C_SUSCEPTIBLE, alpha=0.55, label="Never infected")
    _ax_bar.axvline(ILL_OBSERVED, color="#0f172a", lw=1.8, ls="--", label=f"Observed ill ({ILL_OBSERVED})")
    for _i, (_il, _si, _es) in enumerate(zip(_ills, _sils, _escs)):
        _ax_bar.text(_il / 2, _i, f"{_il}", va="center", ha="center", color="white", fontsize=8.3, fontweight="bold")
        if _si >= 45:
            _ax_bar.text(_il + _si / 2, _i, f"{_si}", va="center", ha="center", color="white", fontsize=8.0, fontweight="bold")
        if _es >= 45:
            _ax_bar.text(_il + _si + _es / 2, _i, f"{_es}", va="center", ha="center", color="#0f172a", fontsize=8.0, fontweight="semibold")
    _ax_bar.set_yticks(_y)
    _ax_bar.set_yticklabels(_names, fontsize=8.8)
    _ax_bar.set_xlim(0, BOYS)
    _ax_bar.set_xlabel("Boys (out of 763)")
    _ax_bar.set_title("Where did the 763 boys end up?")
    _ax_bar.legend(fontsize=7.7, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.21), ncol=2)

    _fig.tight_layout()
    _table = pl.DataFrame(_rows)

    mo.vstack(
        [
            mo.md(r"""
            ## All five explanations side by side ($381{,}500$ simulated boys)

            Each point simulates **100 copies of the school** for that preset.
            Only **silent carriers**, **prior immunity**, and **varied
            susceptibility** fit the counts inside the 1.5–2.7 day human
            influenza generation-time window (Carrat et al., 2008).
            """),
            render_fig(_fig),
            _table,
        ],
        gap=0.8,
    )
    return


@app.cell(hide_code=True)
def _(
    C_ILL,
    C_SILENT,
    C_SUSCEPTIBLE,
    HOUSE_NAMES,
    HOUSE_SIZES,
    ILL_OBSERVED,
    BOYS,
    STATUS_LABELS,
    STATUS_PALETTE,
    SingleSchoolReplay,
    am,
    current_params,
    mo,
    np,
    plt,
    preset,
    render_fig,
    s_seed,
):
    _replay = SingleSchoolReplay(
        {"params": current_params, "seed": int(s_seed.value), "show_progress": False}
    )
    _recording = am.animate(
        _replay,
        steps=13,
        x="x",
        y="y",
        color="status",
        palette=STATUS_PALETTE,
        labels=STATUS_LABELS,
        chart=["in_bed", "convalescent"],
        title=f"1978 Boarding School — {preset.value}",
        height=500,
        fps=2,
    )
    _h_ill, _h_sil = _replay.house_outcomes()
    _pct_ill = 100.0 * _h_ill / HOUSE_SIZES
    _pct_sil = 100.0 * _h_sil / HOUSE_SIZES
    _pct_esc = np.maximum(0.0, 100.0 - _pct_ill - _pct_sil)

    _fig, _ax = plt.subplots(figsize=(10.2, 3.2))
    _idx = np.arange(len(HOUSE_NAMES))[::-1]
    _ax.barh(_idx, _pct_ill, color=C_ILL, alpha=0.86, label="Fell ill (%)")
    _ax.barh(_idx, _pct_sil, left=_pct_ill, color=C_SILENT, alpha=0.82, label="Silent infection (%)")
    _ax.barh(_idx, _pct_esc, left=_pct_ill + _pct_sil, color=C_SUSCEPTIBLE, alpha=0.50, label="Never infected (%)")
    _obs_pct = 100.0 * ILL_OBSERVED / BOYS
    _ax.axvline(_obs_pct, color="#0f172a", lw=1.6, ls="--", label=f"Observed overall ill ({_obs_pct:.1f}%)")
    _ax.set_yticks(_idx)
    _ax.set_yticklabels(HOUSE_NAMES, fontsize=8.3)
    _ax.set_xlim(0, 100)
    _ax.set_xlabel("Share of boys in house (%)")
    _ax.set_title("Attack rate across the 11 boarding houses in this replayed school")
    _ax.legend(fontsize=7.8, frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.22))
    _fig.tight_layout()

    mo.vstack(
        [
            mo.md(r"""
            ## Replay one school across its 11 houses

            The inline Three.js player below is generated directly by
            `am.animate(...)` with zero external CDN or server. Top-left is
            the 113-boy junior house; the remaining ten blocks hold 65 boys
            each. Try raising **Contacts in own house** above and press
            **Play** to watch dorm-by-dorm spread.
            """),
            mo.Html(_recording._repr_html_()),
            render_fig(_fig),
        ],
        gap=0.7,
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## What the counts can (and cannot) tell us

    - **All alike** and **separate houses** can only hit 512 ill boys by
      shrinking the generation time to **~0.6–0.7 days** — far faster than human
      influenza shedding allows.
    - **Prior immunity**, **varied susceptibility**, and **silent carriers** all
      fit the daily bed counts, convalescents, and total ill equally well inside
      the **1.5–2.7 day** window (marginal-median presets above sit near
      ~1.6 days; full posterior medians in the case study are ~1.9–2.0 days).
    - Daily counts alone cannot distinguish them — blood samples can. At
      Christ's Hospital boarding school the same winter, 27 of 29 boys had
      antibodies, and 6 of those 27 had no symptoms (Davies et al., 1984).

    ### References

    - *British Medical Journal* (1978). Influenza in a boarding school. *BMJ*, 1(6112), 587.
    - Avilov, K. K., et al. (2024). The 1978 English boarding school influenza outbreak: where the classic SEIR model fails. *J. R. Soc. Interface*, 21, 20240394.
    - Beaumont, M. A., et al. (2009). Adaptive approximate Bayesian computation. *Biometrika*, 96, 983–990.
    - Carrat, F., et al. (2008). Time lines of infection and disease in human influenza. *Am. J. Epidemiol.*, 167(7), 775–785.
    - Davies, J. R., Grilli, E. A., & Smith, A. J. (1984). Influenza A: infection and reinfection. *J. Hygiene*, 92, 125–127.
    - Full AMBER ABM case study (14 million simulated schools on GPU): [school_flu.html](https://ambr.readthedocs.io/en/stable/science/school_flu.html)
    """)
    return


if __name__ == "__main__":
    app.run()
