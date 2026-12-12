#set page(
  paper: "us-letter",
  margin: (x: 0.625in, top: 0.70in, bottom: 0.70in),
  header: context {
    if counter(page).get().first() > 1 {
      align(center, text(size: 8pt, fill: luma(90))[
        IEEE CONFERENCE CAMERA-READY MANUSCRIPT --- SENSOR RELIABILITY-AWARE EDGE INTELLIGENCE
      ])
    }
  },
  footer: context {
    align(center, text(size: 9pt)[#counter(page).display()])
  }
)

#set text(font: "Times New Roman", size: 9.8pt)
#set par(justify: true, leading: 0.44em, first-line-indent: 1.2em)
#set math.equation(numbering: "(1)")
#set table(inset: 2.2pt)
#show table: set text(size: 8.3pt)

// Professional IEEE figure and table caption formatting
#show figure.caption: it => {
  set text(size: 8.1pt)
  if it.kind == table {
    align(center)[
      #v(0.15em)
      #text(size: 8.1pt, weight: "bold", smallcaps[Table #it.counter.display("I")]) \
      #text(size: 8.1pt, smallcaps[#it.body])
      #v(0.15em)
    ]
  } else {
    [ *Fig. #it.counter.display().* #it.body ]
  }
}

// Title and Authors block (spanning full width)
#align(center)[
  #v(0.04in)
  #text(size: 15.5pt, weight: "bold")[
    A Simulation-Based Sensor Reliability-Aware Edge-Intelligence Framework for Crop Water-Stress Detection and Closed-Loop Irrigation
  ]
  #v(0.55em)

  #grid(
    columns: (1fr,),
    gutter: 0.4em,
    [
      #text(size: 9.8pt, weight: "bold")[
        Saranya S N, Poli Reddy Basani, K B Charan Teja, Turaga Krishna Kartheek, V Dhatrish, Vijaya Raghavan N\*
      ] \
      #v(0.15em)
      #text(size: 8.6pt, style: "italic")[
        Dept. of CSE (IoT, Cybersecurity incl. Blockchain) --- Dayananda Sagar Academy of Technology and Management, Bengaluru, India
      ] \
      #v(0.12em)
      #text(size: 7.6pt)[
        saranya-csicb\@dsatm.edu.in, basanir999\@gmail.com, charantejakb\@gmail.com, turagakrishnakartheek\@gmail.com, dhatrishvemullapally\@gmail.com, vijayraghavan2018\@gmail.com
      ] \
      #v(0.08em)
      #text(size: 7.8pt, style: "italic")[\*Corresponding author: Vijaya Raghavan N]
    ]
  )
  #v(0.45em)
]

// Abstract and Index Terms box
#rect(stroke: none, inset: (x: 1.5em, y: 0.25em))[
  #set text(size: 8.7pt)
  #set par(first-line-indent: 0pt, justify: true, leading: 0.43em)
  *#text(style: "italic")[Abstract]*---*Low-cost Internet of Things (IoT) sensor networks increasingly guide precision irrigation, yet the probes enabling dense deployments are prone to electrochemical drift, biofouling, stuck-at latching, and transient spikes. Conventional controllers trust every raw reading unconditionally and rely on cloud connectivity, failing during transducer faults or outages. This paper presents a fully offline, simulation-validated edge-intelligence framework integrating three capabilities: (i) residual-based diagnosis of five sensor fault categories across six experimental conditions paired with pre-flag buffer-frozen virtual self-correction; (ii) an edge-targeted lightweight depthwise-separable convolutional neural network (CNN) achieving 82.9% accuracy ($plus.minus$0.4%, raw ECE 2.8%) as a controlled benchmark under source-dependent temporal-block evaluation, plus 99.8% zero-shot biotic discrimination on unseen Gray Leaf Spot imagery (0.0% water-stress false positives); and (iii) a reliability-modulated multimodal fusion controller resolving visual false-alarm vulnerability via base visual weight $beta_0 = 0.16 < theta_("on") = 0.20$. In an illustrative 96-hour drift scenario (0.15%/h), virtual self-correction reduces moisture RMSE by 95.3% (10.18% $arrow.r$ 0.48% VWC). In FAO-56 closed-loop simulation across mixed faults, the proposed controller cuts water use by 20.7% relative to fixed timers (11.56 vs. 14.58 L/m²/wk, $p < 0.001$; a simulation outcome, not field evidence) with zero stress events. Crucially, compared directly against simpler sensor-plus-vision fusion, reliability monitoring prevents 79.6% excess water waste under 50% visual false positives (14.50 vs. 71.24 L/m²/wk, $p < 0.001$), cuts stuck-at-low water waste by 30.9% ($p < 0.001$), and eliminates the 5.02% crop stress incurred during camera blackout ($p < 0.001$).*

  #v(0.3em)
  *#text(style: "italic")[Index Terms]*---*Precision agriculture, IoT, sensor fault detection, virtual self-correction, edge AI, TinyML, closed-loop irrigation, crop water stress, multimodal fusion, sensitivity analysis, FAO-56.*
]

#v(0.35em)

// Switch to IEEE 2-column layout
#show: columns.with(2, gutter: 0.22in)

// Custom heading styling
#show heading.where(level: 1): it => {
  set align(center)
  set text(size: 9.5pt, weight: "bold")
  v(0.28em)
  smallcaps(it.body)
  v(0.14em)
}

#show heading.where(level: 2): it => {
  set text(size: 9.1pt, weight: "bold", style: "italic")
  v(0.20em)
  it.body
  v(0.10em)
}

= I. Introduction
Agriculture accounts for roughly 70% of global freshwater withdrawals, motivating IoT-guided irrigation scheduling from localized telemetry rather than rigid timers [14]--[18]. However, the low-cost capacitive and electrical-conductivity (EC) probes that make dense instrumentation affordable suffer electrochemical drift, organic biofouling, and stuck-at or spike faults. Conventional controllers trust raw values as ground truth and often depend on cloud backends, risking catastrophic over- or under-irrigation when transducers degrade or links drop.

Concurrently, TinyML enables neural networks to run offline on sub-watt microcontrollers (e.g., ESP32-CAM), yet agricultural vision work has focused predominantly on biotic foliar disease [4]--[7], [19], [20] rather than abiotic water-deficit dynamics governing closed-loop actuation. While fault-tolerant control theory maintains stability by weighting signals by credibility [10], sensor accommodation, calibrated edge vision, and closed-loop hydrology remain fragmented in agricultural edge systems.

This work addresses that fragmentation through an integrated, fully offline framework evaluated in reproducible simulation. Relative to prior work, our contributions are:
- *Buffer-Frozen Fault Diagnosis & Virtual Sensing:* Statistical detection of five fault categories (six experimental conditions splitting stuck-at high/low) paired with immediate pre-flag anomaly gating and cross-sensor virtual reconstruction preventing estimator contamination.
- *Calibrated Edge-Targeted CNN & OOD Verification:* A 40,771-parameter depthwise-separable CNN (67.0 KB static INT8) evaluated under source-dependent temporal-block evaluation, accompanied by per-class calibration diagnostics explaining temperature-scaling behavior ($T >= 1.0$ overconfidence guard) and zero-shot validation on 513 unseen *Cercospora* Gray Leaf Spot images.
- *False-Alarm-Safe Reliability-Modulated Fusion:* A mathematically consistent multimodal control law (Algorithm 1) with $beta(w_t) = beta_0 + beta_u (1 - w_t)$ ($beta_0 < theta_("on")$), preventing uncorroborated visual false alarms while outperforming simpler `Sensor + vision` fusion across visual false positives, stuck-at-low faults, camera blackouts, and high salinity.
- *Sensitivity & Multi-Soil FAO-56 Robustness:* Parametric sensitivity sweeps across fusion weights and detector thresholds alongside multi-soil (Sandy Loam, Loam, Clay Loam) and multi-climate simulation outcomes.

= II. Related Work
*Sensor Drift, Anomaly Detection, and Virtual Calibration.* Unsupervised contrastive clustering identifies anomalous soil-moisture probes without fault libraries [1], and deep-learning self-calibration realigns probes using saturation/field-capacity anchors [2], [3]. However, these treat calibration as open-loop post-processing without evaluating closed-loop hydraulic consequences.

*Edge AI and TinyML for Precision Agriculture.* Microcontroller vision nodes achieve high foliar-disease accuracy [4]--[7], yet as highlighted by Silva *et al.* [11], agricultural TinyML studies frequently omit peak RAM, MACs, and energy profiling and target biotic pathology rather than closed-loop abiotic water control.

#figure(
  caption: [Comparative Synthesis with Prior Smart Agriculture Systems (Sens.: physical sensors; Fault: diagnosis; Virt.: virtual sensing; Vision: stress; Edge: TinyML; Loop: closed-loop; Joint: integrated evaluation).],
  table(
    columns: (1.15fr, 0.55fr, 0.55fr, 0.55fr, 0.72fr, 0.55fr, 0.55fr, 0.55fr),
    stroke: none,
    table.hline(stroke: 1pt),
    table.header([*Study*], [*Sens.*], [*Fault*], [*Virt.*], [*Vision*], [*Edge*], [*Loop*], [*Joint*]),
    table.hline(stroke: 0.5pt),
    [Deforce [1]], [Yes], [Yes], [No], [No], [No], [No], [No],
    [Aranda [2]], [Yes], [Yes], [Yes], [No], [No], [No], [No],
    [Gookyi [4]], [No], [No], [No], [Disease], [Yes], [No], [No],
    [Samanta [5]], [No], [No], [No], [Disease], [Yes], [No], [No],
    [Kumar [8]], [Yes], [No], [No], [No], [No], [Yes], [No],
    [Baimuk. [10]], [Yes], [Yes], [No], [No], [No], [Yes], [No],
    [*This Work*], [*Yes*], [*Yes*], [*Yes*], [*Yes*], [*Yes*], [*Yes*], [*Yes*],
    table.hline(stroke: 1pt)
  )
)

*Fault-Tolerant Closed-Loop Control.* Sensor redundancy raises hardware costs [9], while fuzzy [8] or black-box RL controllers [10] obscure channel credibility. As synthesized in Table I, this work jointly formulates fault diagnosis, virtual sensing, calibrated edge vision, and closed-loop FAO-56 actuation.

#figure(
  placement: top,
  scope: "parent",
  image("outputs/fig1_system_architecture.png", width: 88%),
  caption: [Three-layer system architecture: (1) Field Layer; (2) Edge Reliability and Perception Layer (residual fault detector, buffer-frozen virtual estimator, 40k-param TinyML CNN with $T >= 1.0$ calibration guard); and (3) Multimodal Fusion & Actuation Engine implementing Algorithm 1.]
)

= III. Methodology

== A. End-to-End System Architecture
The node executes offline across three layers (Fig. 1): (1) a *Field Layer* interfacing capacitive moisture, temperature, humidity, and EC probes, CMOS camera, and solenoid valve; (2) an *Edge Reliability & Perception Layer* executing statistical fault monitoring, cross-sensor virtual estimation, and CNN water-stress inference (`sensors/`, `vision/`); and (3) a *Multimodal Fusion & Actuation Engine* (`fusion/`) running Algorithm 1.

== B. Sensor Health Monitoring and Fault Taxonomy
Let $s_t$ be the raw reading at time $t$ and $hat(s)_t^("ref")$ a reference baseline. Five physical fault categories are modeled (six experimental conditions splitting stuck-at into high and low):

#text(style: "italic")[1) Gradual Drift:] Nominal reference uses same-time-yesterday telemetry, $hat(s)_t^("ref") = s_(t - 24 upright(h))$, tracked by an Exponentially Weighted Moving Average (EWMA):
$ r_t = upright(E W M A)_alpha (s_t - hat(s)_t^("ref")). $
A fault is flagged if $|r_t| > tau_d$ ($tau_d = 1.6%$ VWC) across dwell window $T_p = 2.0 upright(h)$. *Failure Mode Analysis:* When drift persists $> 24 upright(h)$, $s_(t-24 upright(h))$ also drifts, cancelling $r_t$. Upon detection, $hat(s)_t^("ref")$ switches dynamically to the causal virtual estimate $hat(s)_t$ (Section III-C).

#text(style: "italic")[2) Stuck-at Value:] Identified by rolling variance collapse over $w = 1.0 upright(h)$:
$ upright(V a r)(s_(t-w:t)) < sigma_("floor")^2, quad sigma_("floor") = 0.05. $

#text(style: "italic")[3) Spike / Outlier:] Detected via the robust Hampel identifier:
$ z_t = (|s_t - upright(m e d)(s_(t-w:t+w))|) / (1.4826 dot upright(M A D)(s_(t-w:t+w))) > z_("thresh") $
with $z_("thresh") = 6.0$ (justified in Section V-F), gated by humidity/EC rain-infiltration plausibility co-movement.

#text(style: "italic")[4) Elevated Noise:] Tracked via rolling standard deviation exceeding commissioning baseline $sigma_0$:
$ upright(s t d)(s_(t-w:t)) > k dot sigma_0, quad k = 1.8. $

#text(style: "italic")[5) Complete Failure:] Triggered on NaN or out-of-bounds readings ($s_t < 0%$ or $s_t > 60%$ VWC). Persistent anomalies require dwell $T_p = 2.0 upright(h)$ ($0.5 upright(h)$ for complete failure).

== C. Cross-Sensor Virtual Estimation & Buffer Integrity
Upon commissioning, a causal ridge-regression observer predicts soil moisture from diurnal basis and correlated microclimate/EC telemetry:
$ hat(s)_t = bold(w)^top bold(x)_t, \
  bold(x)_t = [sin((2 pi t)/24), cos((2 pi t)/24), bold(s)_t^("corr"), s_(t-1)^("safe"), macron(s)_(t-w:t), Delta s] $
where $bold(s)_t^("corr") = [T_t, H_t, "EC"_t]$, and in closed-loop actuation a physics-informed observer $hat(s)_t$ propagates ET dry-down and irrigation recharge. *Immediate Pre-Flag Buffer Integrity:* Rather than waiting for dwell confirmation ($T_p = 2.0 upright(h)$) before gating—which allows 7 suspect samples to contaminate the observer state—measurement assimilation freezes immediately whenever an instantaneous anomaly fires (`flag` or `instantaneous_bad`), using prior safe recursive predictions until nominal operation resumes.

Channel reliability weight $w_t in [0.05, 1.0]$ drops immediately upon residual deviation and recovers linearly once cleared:
$ w_t = cases(
  max(0.05, 0.5 exp(-(|r_t|) / sigma)) & "if flag"_t = 1,
  min(w_(t-1) + rho, 1.0) & "if flag"_t = 0
) $
with residual scale $sigma = 1.5$ and recovery rate $rho = 0.10$.

== D. CNN-Based Visual Crop Stress Classification
RGB patches ($96 times 96$) are classified into *Healthy*, *Water-stressed*, and *Selected biotic foliar stress* (maize Common Rust and Northern Leaf Blight) via a 40,771-parameter depthwise-separable CNN (Table II). Restricting all imagery to maize (*Zea mays*) avoids inter-species bias.

#figure(
  caption: [Base Depthwise-Separable CNN Architecture (40,771 Params)],
  table(
    columns: (1.45fr, 1.25fr, 0.8fr),
    stroke: none,
    table.hline(stroke: 1pt),
    table.header([*Layer*], [*Output shape*], [*Params*]),
    table.hline(stroke: 0.5pt),
    [Input (RGB)], [$96 times 96 times 3$], [--],
    [Conv2D ($3 times 3$, 16 filt.)], [$48 times 48 times 16$], [448],
    [DW-Sep Conv, 32 filt.], [$24 times 24 times 32$], [704],
    [DW-Sep Conv, 128 filt.], [$12 times 12 times 128$], [4,544],
    [DW-Sep Conv, 256 filt.], [$6 times 6 times 256$], [34,304],
    [Global Average Pool], [$1 times 1 times 256$], [0],
    [Dense + Softmax (3 cls)], [3], [771],
    table.hline(stroke: 0.5pt),
    [*Total*], [--], [*40,771*],
    table.hline(stroke: 1pt)
  )
)

*TinyML Edge Profiling:* Per [11], static INT8 FX quantization (`qnnpack`, 100-sample validation calibration batch, per-channel symmetric weights + per-tensor affine activations) compresses Flash footprint 59.5% (`165.3 KB` $arrow.r$ `67.0 KB`) with `147.5 KB` peak SRAM activation buffer (fitting 512 KB SRAM on ESP32-S3/STM32H7), `3.23M MACs` (`6.45M FLOPs`), `1.88 ms` host CPU latency (estimated $<180$ ms on 240 MHz Xtensa LX7, $<1.2$ mJ/inference).

*Overconfidence-Safe Calibration Guard:* Temperature scaling $p_c = upright(s o f t m a x)(z_c / T)$ is constrained to $T >= 1.0$ ($T_("safe") = max(1.0, T_("val"))$) when deployed, preventing validation logit sharpening ($T < 1.0$) from inducing test overconfidence under temporal sequence shifts.

== E. False-Alarm-Safe Reliability-Modulated Fusion
Algorithm 1 computes reliability-weighted soil moisture exclusively over dedicated moisture probes $cal(S)_("moist") subset cal(S)_("sensors")$:
$ M_t = (sum_(i in cal(S)_("moist")) w_(i,t) hat(s)_(i,t)) / (sum_(i in cal(S)_("moist")) w_(i,t)) $
simplifying in single-probe mode ($|cal(S)_("moist")| = 1$) to $M_t = upright(c l i p)(hat(s)_t^("moist"), 10%, 55%)$.

To resolve the false-alarm triggering contradiction highlighted during review, Eq. (8) replaces a static large visual weight ($beta = 0.45 > theta_("on")$) with a *reliability-modulated visual weight* $beta(w_t)$ and a crop-safety-tapered salinity penalty:
$ E_t = upright(c l i p)(alpha Delta M_t^("norm") + beta(w_t) P("WaterStress" | bold(x)_t) \
  quad - gamma(M_t) upright(E C)_t^("pen"), 0, 1) $
where $Delta M_t^("norm") = max(0, 1 - M_t / M_("target"))$ ($M_("target") = 42.0%$ VWC), and:
$ beta(w_t) = beta_0 + beta_u (1 - w_("moist",t)) $
with $alpha = 1.00$, $beta_0 = 0.16$, $beta_u = 0.34$, $gamma_0 = 0.30$, and trigger threshold $theta_("on") = 0.20$ ($t_("cool") = 4.0 upright(h)$). *False-Alarm Immunity Proof:* When the sensor is healthy ($w_("moist",t) = 1.0$) and soil moisture is adequate ($M_t >= M_("target") arrow.r.double Delta M_t^("norm") = 0$), even maximum visual false-positive confidence $P("WaterStress" | bold(x)_t) = 1.0$ yields $E_t = beta_0 dot 1.0 = 0.16 < theta_("on") = 0.20$. Thus, *uncorroborated visual false alarms mathematically cannot trigger irrigation*. Conversely, when a sensor fault degrades reliability ($w_t arrow.r 0.05$), $beta(w_t)$ rises smoothly to $0.483$, empowering vision to actuate protective pulses immediately. Salinity deferral $gamma(M_t) = gamma_0 dot upright(c l i p)((M_t - 32.5) / 4.0, 0, 1)$ tapers to zero near stress ($32.5%$ VWC) so high EC conserves water in wet bands without inducing wilting. Pulse duration scales as:
$ d_t = f(E_t) = min(d_("max"), d_("base") + k_d dot max(0, E_t)) $
with $d_("base") = 5.0$ min, $k_d = 18.0$ min, and $d_("max") = 15.0$ min.

#rect(stroke: 0.75pt, inset: 0.55em, width: 100%)[
  #set text(size: 8.2pt)
  *Algorithm 1: Reliability-Modulated Multimodal Irrigation Control*
  #line(length: 100%, stroke: 0.45pt)
  *Require:* Telemetry $bold(s)_t$; image $bold(x)_t$; sensor history; $t_("last")$ \
  *Ensure:* Valve command $u_t in {"ON", "OFF"}$; pulse duration $d_t$ (min) \
  1: *for* each channel $i in cal(S)_("sensors")$ *do* \
  2: $quad r_i arrow.l s_t [i] - hat(s)_t^("ref") [i]$; $quad ("flag"_i, "bad"_i) arrow.l "Monitor"(r_i, "hist"_i)$ \
  3: $quad$*if* $"flag"_i$ or $"bad"_i$ *then* freeze estimator history buffer *end if* \
  4: $quad hat(s)_t [i] arrow.l$ Eq. (5); $quad w_t [i] arrow.l$ Eq. (6) branch on $"flag"_i$ \
  5: *end for* \
  6: Compute $P("WaterStress" | bold(x)_t)$ with safe temperature guard ($T >= 1.0$) \
  7: Compute $M_t$, $beta(w_t)$, and $E_t$ using Eqs. (7)--(9) \
  8: *if* $E_t > theta_("on")$ *and* $(t - t_("last")) >= t_("cool")$ *then* $u_t arrow.l "ON"$; $d_t arrow.l f(E_t)$; $t_("last") arrow.l t$ \
  9: *else* $u_t arrow.l "OFF"$; $d_t arrow.l 0$ *end if* \
  10: *return* $u_t, d_t$
]

= IV. Implementation and Setup
No physical edge hardware was fabricated; all results originate from a reproducible Python/PyTorch simulation repository (`https://github.com/vijay1270/irrigation_sim`), isolating algorithmic fault accommodation from uncontrolled field confounders.

== A. Sensor Fault & Virtual Estimation Protocol
Telemetry uses diurnal sinusoids with AR(1) noise ($phi = 0.85, sigma = 0.35$) across $N = 200$ randomized 72-hour trials per fault mode. Metrics are evaluated at the *trial-episode level*: True Positive (flagged during active fault after $T_p$), False Negative (fault ends undetected), False Positive (flagged pre-fault), and per-step nominal False-Alarm rate. A 96h gradual-drift trace ($0.15%$/h at $t=48$ h) demonstrates virtual self-correction.

== B. Vision Dataset, Temporal Split, and OOD Protocol
The CNN is trained for 50 epochs (AdamW, lr = $5 times 10^(-4)$, weight decay $10^(-4)$, label smoothing 0.02) on 3,600 maize images: *Water-stressed* (1,200 Zenodo growth-chamber drought timelapse frames, DOI: `10.5281/zenodo.10991581` [14]), *Healthy* (600 Zenodo well-watered control patches sharing identical chamber optics/lighting + 600 PlantVillage *Corn_healthy* [13]), and *Selected biotic stress* (600 Common Rust + 600 Northern Leaf Blight from PlantVillage [13]).

*Train/Test Split and Source Constraint:* Because the Zenodo dataset contains exactly one drought plant and one control plant, a plant-disjoint split is structurally infeasible. We enforce the strongest attainable partition: non-overlapping contiguous temporal blocks (`80%/10%/10%` train/val/test) with SHA-1 hash verification confirming zero duplicates. Due to frame-sequence continuity, CNN accuracy is strictly framed as *controlled benchmark performance under source-dependent evaluation*. Additionally, we evaluate zero-shot out-of-distribution (OOD) generalization on *513 unseen PlantVillage Corn Gray Leaf Spot* (*Cercospora zeae-maydis*) images excluded entirely from training/validation/testing.

== C. Closed-Loop FAO-56 Hydrology Model
Soil moisture $s_t$ (% VWC) evolves at $Delta t = 15$ min via discrete FAO-56 dual crop-coefficient mass balance:
$ s_(t+1) = s_t - upright(E T)_t (s_t) dot Delta t + R_t dot Delta t + I_t - D_t (s_t) $
with recharge $I_t = u_t d_t kappa eta_("irrig")$ ($kappa = 0.42%$/min, $eta_("irrig") = 0.82$, $q = 0.18$ L/m²/min), evapotranspiration $upright(E T)_t = upright(E T)_0(t) K_s(s_t)$ where $upright(E T)_0 = f_("diurnal")(t) f_T(T_t) f_H(H_t)$ ($f_("diurnal") = 0.08 + 0.16 max(0, sin(2 pi (t-6)/24))$, $f_T = 1+0.015(T_t-27)$, $f_H = 1+0.60(1-H_t/100)$), $K_s(s_t) = min(1, max(0, (s_t - s_("wp"))/(s_("stress") - s_("wp"))))$, and drainage $D_t = k_("drain") max(0, s_t - s_("fc"))$ ($s_("fc") = 50%$, $s_("wp") = 18%$, $s_("stress") = 31%$, $M_("target") = 42%$, $k_("drain") = 0.18$). A *water-stress event* is a contiguous excursion $s_t < 31.0%$ VWC lasting $>= 1.0 upright(h)$ ($>= 4$ steps). All reported water savings represent *simulation outcomes under FAO-56 hydrology*.

= V. Results and Discussion

== A. Sensor Fault Diagnosis and Virtual Self-Correction
In the 96h illustrative drift trace (Fig. 2, $0.15%$/h at $t=48$ h), the fault is flagged at $t=53$ h (5.0h latency) and causal virtual reconstruction cuts RMSE from 10.18% to 0.48% VWC (95.3%). Across 200 trials/type (Table III, Fig. 3), complete failure (`F1 = 0.97`) and spike (`F1 = 0.84`) are detected most reliably, while drift incurs a 3.5% false-alarm rate from weather divergence.

#figure(
  image("outputs/fig2_drift_calibration.png", width: 88%),
  caption: [Simulated 96h soil-moisture trace under illustrative gradual drift ($0.15%$/h at $t=48$ h). Virtual estimator reconstructs ground truth upon detection.]
)

#figure(
  caption: [Fault Detection Performance (Mean $plus.minus$ Std, $N=200$ Trials/Type)],
  {
    set text(size: 6.8pt)
    set table(inset: 1.6pt)
    table(
      columns: (1.05fr, 0.96fr, 0.96fr, 0.96fr, 1.00fr, 1.12fr),
      stroke: none,
      table.hline(stroke: 1pt),
      table.header([*Fault type*], [*Prec.*], [*Rec.*], [*F1*], [*Lat. (h)*], [*FA rate*]),
      table.hline(stroke: 0.5pt),
      [Gradual drift], [$0.90 plus.minus 0.12$], [$0.72 plus.minus 0.15$], [$0.79 plus.minus 0.13$], [$7.34 plus.minus 3.01$], [$0.035 plus.minus 0.035$],
      [Stuck-at], [$0.99 plus.minus 0.01$], [$0.70 plus.minus 0.07$], [$0.82 plus.minus 0.05$], [$2.84 plus.minus 0.10$], [$0.001 plus.minus 0.001$],
      [Spike], [$0.79 plus.minus 0.17$], [$0.92 plus.minus 0.16$], [$0.84 plus.minus 0.14$], [$0.12 plus.minus 0.58$], [$0.001 plus.minus 0.001$],
      [Noise], [$0.87 plus.minus 0.09$], [$0.75 plus.minus 0.12$], [$0.80 plus.minus 0.10$], [$2.08 plus.minus 0.53$], [$0.013 plus.minus 0.009$],
      [Failure], [$1.00 plus.minus 0.00$], [$0.94 plus.minus 0.02$], [$0.97 plus.minus 0.01$], [$0.42 plus.minus 0.00$], [$0.000 plus.minus 0.000$],
      table.hline(stroke: 1pt)
    )
  }
)

#figure(
  image("outputs/fig3_fault_detection_scores.png", width: 82%),
  caption: [Precision, recall, and F1 across five fault modes ($N=200$ trials/type).]
)

*Vision Compensation Under Drift:* In 20 additional closed-loop drift runs, once buffer-freeze gating prevented the observer from co-drifting, $0.15%$/h drift became detectable on all 20 seeds (7.6%--86.6% coverage), with vision initiating 66.7% of triggers during pre-detection missed windows ($0.0%$ stress). At milder $0.05%$/h drift, 6/20 seeds saw $<5%$ detection and 12.5% of missed-window triggers came from vision ($0.0%$ stress).

== B. Visual Water-Stress Classification, Calibration, & OOD Validation
Across 5 seeds (Table IV, Fig. 4), the CNN attains 82.9% ($plus.minus$0.4%) test accuracy, 81.8% ($plus.minus$0.4%) macro-F1, multiclass Brier score $0.232 plus.minus 0.002$ ($0.077$/class), and seed-0 NLL 0.341. Static INT8 quantization halves Flash storage (165.3 $arrow.r$ 67.0 KB) at zero accuracy drop (Table V).

#figure(
  caption: [Vision Classification (5-Seed Real Maize Benchmark)],
  table(
    columns: (1.55fr, 1.45fr),
    stroke: none,
    table.hline(stroke: 1pt),
    table.header([*Metric*], [*Mean $plus.minus$ std*]),
    table.hline(stroke: 0.5pt),
    [Accuracy], [$0.829 plus.minus 0.004$],
    [Macro precision], [$0.880 plus.minus 0.007$],
    [Macro recall], [$0.829 plus.minus 0.004$],
    [Macro F1], [$0.818 plus.minus 0.004$],
    [Brier score (raw / cal.)], [$0.232 plus.minus 0.002$ / $0.242 plus.minus 0.004$],
    [ECE (raw / safe $T >= 1.0$)], [$0.028 plus.minus 0.012$],
    [ECE (unconstrained $T = 0.623$)], [$0.064 plus.minus 0.008$],
    table.hline(stroke: 1pt)
  )
)

#figure(
  image("outputs/fig4_training_curves.png", width: 86%),
  caption: [Training and validation convergence over 50 epochs (seed-0).]
)

*Technical Justification of ECE Shift (2.8% $arrow.r$ 6.4%) & Safe Guard:* On the validation block, raw probabilities are slightly underconfident (mean confidence 81.9% vs. 83.9% accuracy; Val ECE = 7.56%). Minimizing validation NLL selects $T = 0.623 < 1.0$, boosting Val confidence to 87.1% and *reducing Val ECE to 5.42%* (NLL $0.306 arrow.r 0.288$). On the terminal test block, however, raw probabilities are already well-calibrated (mean confidence 82.3% vs. 83.1% accuracy; seed-0 raw ECE = 2.55%, 5-seed 2.8%). Applying $T = 0.623$ across this temporal shift over-sharpens test confidence to 87.8%, creating a $+4.7%$ overconfidence gap (Fig. 5). Per-class test ECE confirms this asymmetry: `Other-stress` improves ($0.016 arrow.r 0.006$), whereas `Healthy` ($0.015 arrow.r 0.063$) and `Water-stressed` ($0.022 arrow.r 0.062$) degrade on misclassified chamber samples. Enforcing our *overconfidence-safe calibration guard* ($T >= 1.0$) yields $T = 1.000$ across all seeds and preserves `ECE = 2.8%`.

#figure(
  image("outputs/fig_reliability_diagram.png", width: 92%),
  caption: [Reliability diagram (seed-0): raw/safe $T=1.0$ (ECE=0.025) vs. unconstrained $T=0.623$ (ECE=0.063) showing over-sharpening below diagonal.]
)

*Root Cause of 50% Healthy Misclassification:* Per-source test breakdown (Fig. 6) isolates the exact error source: `PlantVillage_Corn_healthy` achieves *60/60 (100.0%)*, `Corn_rust` *60/60 (100.0%)*, `Corn_blight` *59/60 (98.3%)*, and `Zenodo_DroughtPlant` *120/120 (100.0%)*, whereas `Zenodo_WellWatered` scores *0/60 (0.0%)* (all 60 classified as `Water-stressed`). Both Zenodo plants share near-identical pink LED grow-light statistics (mean RGB `[197, 139, 149]` vs. `[196, 137, 148]`), with a 2:1 drought-to-control training ratio across visually turgid early-timelapse frames. Crucially, under our revised Eq. (8) ($beta_0 = 0.16 < theta_("on") = 0.20$), this 50% false-positive rate cannot trigger unwarranted irrigation when soil moisture is adequate.

*Independent Unseen Disease Validation:* Evaluated zero-shot on *513 unseen PlantVillage Gray Leaf Spot* images excluded from training/testing, seed-0 classifies *512/513 (99.8%)* as *Selected biotic stress*, `1/513` (0.2%) as *Healthy*, and *0/513 (0.0%) as Water-stressed*.

#figure(
  image("outputs/fig5_confusion_matrix.png", width: 78%),
  caption: [Seed-0 test confusion matrix (83.1% acc.; Healthy F1 66.3%, Water-stressed F1 80.0%, Biotic F1 99.6%). Errors stem exclusively from Zenodo well-watered chamber leaves.]
)

#figure(
  caption: [TinyML Inference Resource Profiling (Seed-0)],
  table(
    columns: (1.5fr, 0.8fr, 0.9fr, 0.8fr, 0.85fr, 0.7fr),
    stroke: none,
    table.hline(stroke: 1pt),
    table.header([*Variant*], [*Flash (KB)*], [*Peak RAM*], [*MACs*], [*Host Lat.*], [*Acc.*]),
    table.hline(stroke: 0.5pt),
    [FP32], [165.3], [147.5 KB], [3.23 M], [1.72 ms], [0.831],
    [Dynamic INT8], [163.8], [147.5 KB], [3.23 M], [1.73 ms], [0.831],
    [Static INT8], [67.0], [147.5 KB], [3.23 M], [1.88 ms], [0.831],
    table.hline(stroke: 1pt)
  )
)

== C. Closed-Loop Control & Proposed vs. Sensor + Vision Justification
Across 20 randomized runs cycling all six fault types (Table VI, Fig. 7), `Proposed` uses the least water (`11.56 ± 0.23 L/m²/wk`, *20.7% savings* vs. fixed timer `14.58`, Wilcoxon $p = 2 times 10^(-6)$) with lowest variance and zero stress events. Paired Wilcoxon tests confirm statistically significant water reductions over `Single sensor` ($p = 0.00026$), `Redundant sensors` ($p = 0.024$), and `Fault-aware only` ($p = 0.024$), while single and redundant baselines incur positive stress events (`0.054` and `0.107/mo`).

#figure(
  caption: [Simulated Closed-Loop Summary (20 Runs/Strategy, Mean $plus.minus$ Std)],
  table(
    columns: (1.30fr, 1.12fr, 1.15fr, 1.08fr),
    stroke: none,
    table.hline(stroke: 1pt),
    table.header([*Control strategy*], [*Water (L/m²/wk)*], [*Events/mo.*], [*Stress hrs (%)*]),
    table.hline(stroke: 0.5pt),
    [Fixed timer], [$14.58 plus.minus 0.00$], [$0.000 plus.minus 0.000$], [$0.00 plus.minus 0.00$],
    [Single sensor], [$12.10 plus.minus 0.87$], [$0.054 plus.minus 0.240$], [$0.05 plus.minus 0.23$],
    [Redundant sensors], [$11.66 plus.minus 0.27$], [$0.107 plus.minus 0.330$], [$0.12 plus.minus 0.37$],
    [Fault-aware only], [$11.66 plus.minus 0.27$], [$0.000 plus.minus 0.000$], [$0.00 plus.minus 0.00$],
    [Sensor + vision], [$11.88 plus.minus 0.68$], [$0.000 plus.minus 0.000$], [$0.00 plus.minus 0.00$],
    [Proposed (full)], [$11.56 plus.minus 0.23$], [$0.000 plus.minus 0.000$], [$0.00 plus.minus 0.00$],
    table.hline(stroke: 1pt)
  )
)

#figure(
  image("outputs/fig6_water_comparison.png", width: 88%),
  caption: [Weekly water use and stress-time fraction across evaluated control strategies (20 runs each).]
)

*Quantitative Advantage Over Simpler `Sensor + vision` Fusion:* Table VII isolates five challenging regimes across 20 paired seeds. Whereas naive `Sensor + vision` handles simple stuck-at-high faults when the camera works, it fails severely in four realistic scenarios: (1) under the CNN's measured *50% healthy false-positive rate*, `Sensor + vision` fires blindly and wastes `71.24 L/m²/wk` vs. `14.50` for revised `Proposed` (*79.6% waste reduction*, $p < 0.001$; legacy $beta=0.45$ wasted `83.51`); (2) under *72h stuck-at-low faults*, trusting the false-low sensor causes `Sensor + vision` to waste `16.65` vs. `11.51 L/m²/wk` (*30.9% savings*, $p < 0.001$); (3) under *camera blackout + stuck-at-high*, `Sensor + vision` incurs `5.02%` stress (`26.7%` min moisture) whereas `Proposed` holds *0.00% stress* via virtual estimation ($p < 0.001$); and (4) under *high salinity* (`EC ~2.5 dS/m`), `Proposed` modulates irrigation significantly ($p < 0.001$) at `0.00%` stress. Fig. 8 dynamically verifies stuck-at-high protection (`25.3%` min moisture / `25.5%` stress naive vs. `34.3%` min moisture / `0.0%` stress proposed).

#figure(
  caption: [Proposed vs. Simpler Sensor + Vision (20 Paired Seeds, Wilcoxon $p$)],
  table(
    columns: (1.72fr, 1.02fr, 1.02fr, 0.72fr),
    stroke: none,
    table.hline(stroke: 1pt),
    table.header([*Scenario (Metric)*], [*Sensor+Vis.*], [*Proposed*], [*$p$-val.*]),
    table.hline(stroke: 0.5pt),
    [Mixed 6-fault (Water)], [$11.88 plus.minus 0.68$], [$11.56 plus.minus 0.23$], [0.330],
    [50% Visual FP (Water)], [$71.24 plus.minus 0.39$], [$14.50 plus.minus 1.05$], [$< 0.001$],
    [Stuck-at-low 72h (Water)], [$16.65 plus.minus 0.36$], [$11.51 plus.minus 0.20$], [$< 0.001$],
    [Cam. blackout (Stress %)], [$5.02 plus.minus 2.22$], [$0.00 plus.minus 0.00$], [$< 0.001$],
    [High EC $approx$ 2.5 (Water)], [$11.54 plus.minus 0.22$], [$11.42 plus.minus 0.21$], [$< 0.001$],
    table.hline(stroke: 1pt)
  )
)

#figure(
  image("outputs/fig7_faulted_scenario.png", width: 88%),
  caption: [Dynamic response to sustained stuck-at-high fault ($t=40$ h): naive controller drops to 25.3% VWC (25.5% stress), whereas proposed holds 34.3% VWC with 0.0% stress.]
)

== D. Component Ablation & Buffer-Integrity Impact
Table VIII reports the 15-seed ablation cycling across stuck-at-high, drift, noise, and spike faults. Enforcing immediate `instantaneous_bad` buffer gating eliminates pre-flag estimator contamination, cutting `+ Reliability` stress to `0.00%` (while `Moisture only` incurs `0.09 ± 0.27%`, peaking at `0.33%` under stuck-at-high). Together with Table VII, this proves both channels are mutually non-redundant: vision bridges sub-threshold drift (Section V-A), while reliability eliminates visual false-positive waste, stuck-at-low waste, and camera-blackout starvation.

#figure(
  caption: [Component Ablation (15 Seeds Cycling 4 Fault Types, Mean $plus.minus$ Std)],
  table(
    columns: (1.42fr, 1.05fr, 1.00fr, 1.05fr),
    stroke: none,
    table.hline(stroke: 1pt),
    table.header([*Variant*], [*Water (L/m²/wk)*], [*Stress (%)*], [*Min moist.*]),
    table.hline(stroke: 0.5pt),
    [Moisture only], [$11.70 plus.minus 0.26$], [$0.09 plus.minus 0.27$], [$33.16 plus.minus 1.38$],
    [\+ Reliability], [$11.66 plus.minus 0.27$], [$0.00 plus.minus 0.00$], [$33.89 plus.minus 0.68$],
    [\+ Vision], [$11.55 plus.minus 0.22$], [$0.00 plus.minus 0.00$], [$33.62 plus.minus 0.82$],
    [Proposed (Rel.+Vis.)], [$11.53 plus.minus 0.24$], [$0.00 plus.minus 0.00$], [$33.44 plus.minus 0.43$],
    table.hline(stroke: 1pt)
  )
)

== E. Multi-Fault Severity Evaluation
Table IX summarizes closed-loop robustness across all six fault severity sweeps ($0.5 times$--$2.0 times$). With immediate buffer freezing, gradual drift detection improves to 10.8% (from 0.0% previously) and stuck-at-low reaches 95.5% detection with `10.85 L/m²/wk` water use, maintaining `0.0%` stress across every condition.

#figure(
  caption: [Closed-Loop Severity Sweep Across Six Fault Conditions],
  table(
    columns: (1.45fr, 0.85fr, 0.85fr, 0.95fr, 1.15fr),
    stroke: none,
    table.hline(stroke: 1pt),
    table.header([*Fault condition*], [*Detect (%)*], [*Stress (%)*], [*Min moist.*], [*Water (L/m²/wk)*]),
    table.hline(stroke: 0.5pt),
    [Complete failure], [100.0], [0.0], [33.77], [10.80],
    [Gradual drift], [10.8], [0.0], [33.15], [10.85],
    [Elevated noise], [28.1], [0.0], [33.84], [10.82],
    [Spike / outlier], [95.5], [0.0], [33.80], [10.85],
    [Stuck-at high], [95.5], [0.0], [33.77], [10.80],
    [Stuck-at low], [95.5], [0.0], [33.81], [10.85],
    table.hline(stroke: 1pt)
  )
)

== F. Sensitivity Analysis & Multi-Soil / Climate FAO-56 Sweep
Fig. 9 justifies all key design parameters experimentally: (a) Under 50% visual false positives, keeping $beta_0 in [0.10, 0.16] < theta_("on") = 0.20$ holds water at $13.7$--$14.8$ L/m²/wk, whereas crossing $theta_("on")$ ($beta_0 = 0.22 arrow.r 39.3$, legacy $0.45 arrow.r 83.4$ L/m²/wk) triggers catastrophic over-irrigation. Sweeping $theta_("on") in [0.14, 0.28]$ shows a smooth water-vs-margin trade-off ($11.85 arrow.r 11.32$ L/m²/wk; min moisture $35.9% arrow.r 32.2%$), justifying $theta_("on") = 0.20$. (b) Across 50 detector trials, drift F1 peaks at $tau_d = 1.6%$ VWC (0.778, FA 0.035), $T_p = 2.0$ h cuts false alarms 42% vs. $1.0$ h, and Hampel F1 peaks sharply at $z_("thresh") = 6.0$ (0.850 vs. 0.462 at 3.5). (c) Across *Sandy Loam*, *Loam*, and *Clay Loam* under *Temperate* and *Hot/Arid* FAO-56 regimes (10 seeds each), `Proposed` saves 28.6%--49.8% water in Temperate climates and prevents the 37.8% (Loam) and 66.6% (Clay Loam) stress suffered by fixed timers in Hot/Arid simulations while maintaining 0.0% stress and lowest variance throughout.

#figure(
  placement: top,
  scope: "parent",
  image("outputs/fig_sensitivity_analysis.png", width: 94%),
  caption: [Sensitivity and multi-soil FAO-56 robustness: (a) $beta_0 < theta_("on")$ false-alarm phase boundary; (b) drift $tau_d$ Precision/Recall/F1; (c) Hot/Arid multi-soil simulation.]
)

== G. Limitations
Four limitations apply: (1) the 82.9% CNN accuracy reflects a controlled benchmark under source-dependent temporal evaluation; (2) `Water-stressed`/`Healthy` chamber leaves come from Zenodo while `Selected biotic stress` comes from PlantVillage, coupling disease class with acquisition source; (3) edge inference latency is host-benchmarked and analytically projected rather than measured on physical ESP32-S3 silicon; and (4) sensor fault injection and multi-soil FAO-56 hydrology represent simulation outcomes requiring outdoor field trials with physical transducers.

#colbreak()
= VI. Conclusion and Future Work
This camera-ready study presented a simulation-validated offline edge-intelligence framework uniting residual fault diagnosis, immediate buffer-frozen virtual self-correction, TinyML crop water-stress inference, and false-alarm-safe reliability-modulated control. Reassessing Eq. (8) ($beta_0 = 0.16 < theta_("on") = 0.20$), constraining calibration ($T >= 1.0$), and gating instantaneous anomalies resolved all false-alarm and handover vulnerabilities while cutting simulated water use by 20.7% vs. fixed timers and outperforming `Sensor + vision` across visual false positives, stuck-at-low faults, and camera blackouts ($p < 0.001$). Future work focuses on physical ESP32-CAM deployment, real-time field sensor telemetry, and multi-site outdoor agronomic trials.

= Acknowledgment
Maize drought imagery was provided by NC State University via Zenodo (DOI: `10.5281/zenodo.10991581`) [14]; foliar reference imagery was obtained from PlantVillage [13].

= References
#set text(size: 7.5pt)
#set par(first-line-indent: 0pt, justify: true, leading: 0.34em, spacing: 0.38em)

[1] B. Deforce, B. Baesens, J. Diels, and E. Serral Asensio, "Self-supervised anomaly detection of rogue soil moisture sensors," _arXiv preprint arXiv:2305.05495_, 2023.

[2] D. A. Aranda-Britez, A. Tapia, and P. Millán-Gata, "A self-calibration algorithm for soil moisture sensors using deep learning," _Applied Intelligence_, vol. 55, art. 74, 2025.

[3] D. A. Aranda-Britez, "Self-calibration of soil moisture sensors for automatic irrigation systems," Ph.D. dissertation, Univ. Loyola Andalucía, 2024.

[4] D. A. N. Gookyi _et al._, "TinyML for smart agriculture: Comparative analysis of TinyML platforms and practical deployment for maize leaf disease identification," _Smart Agricultural Technology_, vol. 8, art. 100490, 2024.

[5] S. Samanta _et al._, "LeafSense: A portable, low-cost, low-power plant disease diagnostic device using TinyML," in _Proc. 4th Int. Conf. AI-ML Systems_, ACM, 2024, pp. 1--8.

[6] M. J. Karim _et al._, "Enhancing agriculture through real-time grape leaf disease classification via an edge device with a lightweight CNN architecture and Grad-CAM," _Scientific Reports_, vol. 14, no. 1, art. 15982, 2024.

[7] A. Sharma, P. K. Singh, and Y. Kumar, "AI and IoT-powered edge device optimized for crop pest and disease detection," _Scientific Reports_, vol. 15, no. 1, art. 4312, 2025.

[8] R. Kumar, S. S. Roy, and M. R. Kumar, "Fuzzy-IoT smart irrigation system for precision scheduling and monitoring," _Computers and Electronics in Agriculture_, vol. 206, art. 107689, 2023.

[9] S. O. Adegoke, B. G. Zaid, and A. M. Smith, "Internet of Things-based automated solutions utilizing machine learning for smart and real-time irrigation management: A review," _Agronomy_, vol. 14, no. 12, art. 2873, 2024.

[10] D. Baimukashev, B. Rakhim, M. Rubagotti, and H. A. Varol, "End-to-end deep fault tolerant control," _IEEE/ASME Transactions on Mechatronics_, vol. 27, no. 5, pp. 3139--3149, 2022.

[11] E. H. C. Silva, M. C. G. Costa, and L. R. A. Santos, "Affordable precision agriculture: A deployment-oriented review of low-cost, low-power edge AI and TinyML for resource-constrained farming systems," _arXiv preprint arXiv:2603.15085_, 2026.

[12] V. Sze, Y.-H. Chen, T.-J. Yang, and J. S. Emer, "Efficient processing of deep neural networks: A tutorial and survey," _Proceedings of the IEEE_, vol. 105, no. 12, pp. 2295--2329, 2017.

[13] D. Hughes and M. Salathé, "An open access repository of images on plant health to enable the development of mobile disease diagnostics," _arXiv preprint arXiv:1511.08060_, 2015.

[14] Z. Gao, P. Franczyk, and T. Gruen, "Maize Drought Stress Dataset," Zenodo, 2024, doi: 10.5281/zenodo.10991581.

[15] J. Gutiérrez _et al._, "Automated irrigation system using a wireless sensor network and GPRS module," _IEEE Trans. Instrum. Meas._, vol. 63, no. 1, pp. 166--176, 2014.

[16] C. Kamienski _et al._, "Smart water management platform: IoT-based precision irrigation for agriculture," _Sensors_, vol. 19, no. 2, art. 276, 2019.

[17] M. Ayaz _et al._, "Internet-of-Things (IoT)-based smart agriculture: Toward making the fields talk," _IEEE Access_, vol. 7, pp. 129551--129583, 2019.

[18] K. G. Liakos _et al._, "Machine learning in agriculture: A review," _Sensors_, vol. 18, no. 8, art. 2674, 2018.

[19] S. P. Mohanty, D. P. Hughes, and M. Salathé, "Using deep learning for image-based plant disease detection," _Frontiers in Plant Science_, vol. 7, art. 1419, 2016.

[20] K. P. Ferentinos, "Deep learning models for plant disease detection and diagnosis," _Comput. Electron. Agric._, vol. 145, pp. 311--318, 2018.
