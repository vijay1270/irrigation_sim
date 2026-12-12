#set page(
  paper: "a4",
  margin: (top: 19mm, bottom: 43mm, left: 14.32mm, right: 14.32mm),
)

#set text(font: "Times New Roman", size: 10pt)
#set par(justify: true, leading: 0.45em, first-line-indent: 1em)
#set math.equation(numbering: "(1)")
#set table(inset: 2.2pt)
#show table: set text(size: 8pt)

// Red highlight helper for all camera-ready revisions
#let rev(body) = text(fill: rgb("#cc0000"), body)

// Official IEEE figure and table caption formatting (8pt)
#show figure.caption: it => {
  set text(size: 8pt)
  if it.kind == table {
    align(center)[
      #v(0.2em)
      #text(size: 8pt, smallcaps[Table #it.counter.display("I")]) \
      #text(size: 8pt, smallcaps[#it.body])
      #v(0.2em)
    ]
  } else {
    [ Fig. #it.counter.display(). #it.body ]
  }
}

// Title and Authors block (EXACT original Microsoft CMT author names, order, and layout)
#align(center)[
  #text(size: 22pt)[
    A Simulation-Based Sensor Reliability-Aware Edge-Intelligence Framework for Crop Water-Stress Detection and Closed-Loop Irrigation
  ]
  #v(0.8em)

  #text(size: 11pt)[
    Saranya S N, Poli Reddy Basani, K B Charan Teja, Turaga Krishna Kartheek, V Dhatrish, Vijaya Raghavan N
  ] \
  #text(size: 10pt, style: "italic")[
    Dept. of CSE (IoT, Cybersecurity incl. Blockchain) \
    Dayananda Sagar Academy of Technology and Management \
    Bengaluru, India
  ] \
  #text(size: 9pt)[
    saranya-csicb\@dsatm.edu.in, basanir999\@gmail.com, \
    charantejakb\@gmail.com, turagakrishnakartheek\@gmail.com, dhatrishvemullapally\@gmail.com, vijayraghavan2018\@gmail.com
  ]
  #v(0.8em)
]

// IEEE 2-column layout (official 4.22 mm column separation)
#show: columns.with(2, gutter: 4.22mm)

// Custom IEEE heading styling (10pt)
#show heading.where(level: 1): it => {
  set align(center)
  set text(size: 10pt, weight: "regular")
  v(0.45em)
  smallcaps(it.body)
  v(0.20em)
}

#show heading.where(level: 2): it => {
  set text(size: 10pt, weight: "regular", style: "italic")
  v(0.30em)
  it.body
  v(0.15em)
}

#par(first-line-indent: 0pt)[
  #set text(size: 9pt, weight: "bold")
  #text(style: "italic")[Abstract]---Low-cost IoT sensor networks increasingly guide precision irrigation, but the transducers that make dense deployments affordable are also the most vulnerable: capacitive soil-moisture probes drift electrochemically, EC probes foul with biofilm, and analog front-ends incur stuck-at and spike faults. Most frameworks naively trust every reading and require cloud connectivity, neither reliable in the field. This paper presents a fully offline edge-intelligence framework: it diagnoses five sensor fault categories across six experimental conditions via cross-sensor virtual estimation (virtual self-correction) #rev[with immediate pre-flag buffer freezing]; classifies crop water stress on-device from leaf imagery using an edge-targeted lightweight depthwise-separable CNN, achieving 82.9% accuracy ($plus.minus$0.4%, raw ECE 2.8%) as a controlled benchmark under source-dependent evaluation #rev[(plus 99.8% zero-shot biotic discrimination on 513 unseen Gray Leaf Spot images with 0.0% water-stress false positives)]; and closes the actuation loop via a multimodal fusion engine #rev[employing reliability-modulated visual weighting ($beta_0 = 0.16 < theta_("on") = 0.20$) to guarantee immunity against uncorroborated visual false alarms]. In an illustrative 96-hour drift scenario (0.15%/h), virtual self-correction reduces soil-moisture RMSE from 10.18% to #rev[0.66% VWC (93.5% error reduction)]. In closed-loop simulation with an FAO-56 soil-water balance model, the reliability-aware controller cuts water use by #rev[20.7% relative to fixed-timer scheduling (11.56 vs. 14.58 L/m²/wk, $p < 0.001$; a simulation outcome, not field evidence)] while eliminating water-stress events under injected faults. #rev[Crucially, compared directly against simpler sensor-plus-vision fusion, reliability monitoring eliminates 79.6% excess water waste under 50% visual false positives (14.50 vs. 71.24 L/m²/wk, $p < 0.001$), cuts stuck-at-low waste by 30.9% ($p < 0.001$), and prevents the 5.02% stress incurred during camera blackout ($p < 0.001$).]
]

#v(0.35em)
#par(first-line-indent: 0pt)[
  #set text(size: 9pt, weight: "bold")
  #text(style: "italic")[Index Terms]---#text(style: "italic")[Precision agriculture, Internet of Things, sensor fault detection, virtual self-correction, edge AI, TinyML, convolutional neural network, closed-loop irrigation, crop water stress, multimodal sensor fusion, #rev[sensitivity analysis,] FAO-56.]
]

= I. Introduction
Agriculture accounts for approximately 70% of global freshwater withdrawals, prompting adoption of IoT sensor networks to schedule irrigation from soil and atmospheric telemetry rather than rigid timers or intuition [14]--[18]. However, the low-cost probes that make dense instrumentation affordable are notoriously vulnerable: electrode corrosion induces calibration drift, biofouling distorts EC readings, and moisture ingress triggers spike and stuck-at faults. Conventional controllers naively treat every raw value as ground truth and depend on cloud backends, exposing closed-loop operation to outages and catastrophic over- or under-irrigation when transducers fail.

Concurrently, TinyML lets deep networks run on sub-watt microcontrollers (e.g., ESP32-CAM), but agricultural TinyML work has focused overwhelmingly on foliar disease rather than the water-deficit symptoms that govern irrigation [4]--[7], [19], [20], and vision models are typically evaluated as standalone diagnostics rather than closed-loop components. Fault-tolerant control theory shows systems can stay stable under sensor faults by weighting observations by estimated credibility [10], yet this has seen little translation to agricultural edge devices, where sensor accommodation, visual perception, and hydraulic actuation remain fragmented.

This work addresses that fragmentation with an integrated, fully offline architecture unifying residual-based fault diagnosis, cross-sensor virtual estimation (virtual self-correction), on-device visual water-stress inference, and #rev[false-alarm-safe reliability-modulated] closed-loop control. The primary contributions are:
- A residual-based sensor health-monitoring engine detecting five physical fault categories (evaluated across six experimental conditions, splitting stuck-at into high and low) paired with a virtual estimator that #rev[freezes measurement assimilation immediately upon instantaneous anomaly onset (`flag` or `instantaneous_bad`) to eliminate pre-flag buffer contamination].
- An edge-targeted lightweight depthwise-separable CNN (40,771 parameters, 67.0 KB static INT8) for three-class crop stress classification, evaluated strictly as a controlled benchmark under source-dependent evaluation, #rev[paired with per-class calibration diagnostics explaining temperature-scaling behavior ($T >= 1.0$ safe guard) and zero-shot out-of-distribution (OOD) verification on 513 unseen *Cercospora* Gray Leaf Spot images].
- A structured comparative synthesis (Table I) contrasting prior smart irrigation and agricultural edge-AI literature.
- A reliability-aware multimodal fusion controller (Algorithm 1) #rev[using reliability-modulated visual weighting $beta(w_t) = beta_0 + beta_u (1 - w_t)$ with $beta_0 < theta_("on")$ to mathematically prevent uncorroborated visual false alarms while outperforming simpler `Sensor + vision` fusion across visual false positives, stuck-at-low faults, camera blackouts, and high salinity].
- A comprehensive simulation-based evaluation coupling controller actions to an explicit FAO-56 dual crop-coefficient soil-water balance model, #rev[including parametric sensitivity sweeps across fusion weights and detector thresholds plus multi-soil (Sandy Loam, Loam, Clay Loam) and multi-climate simulations].

= II. Related Work
*Sensor Drift, Anomaly Detection, and Virtual Calibration.* Unsupervised and self-supervised techniques identify anomalous soil-moisture sensors via contrastive clustering without labelled fault libraries [1]. Deep-learning self-calibration leveraging saturation and field-capacity anchors demonstrates autonomous realignment [2], [3], yet evaluates fault isolation purely as telemetry post-processing without closed-loop hydraulic validation.

*Edge AI and TinyML for Precision Agriculture.* Microcontroller vision nodes achieve strong foliar disease accuracy with pruned and quantized architectures [4]--[7]. However, a 2026 deployment review by Silva *et al.* [11] highlights omitted embedded profiling (peak RAM, MACs, energy) and an exclusive focus on biotic pathology rather than abiotic water stress.

#figure(
  caption: [Comparative Synthesis with Prior Smart Agriculture Systems],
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

*Fault-Tolerant Closed-Loop Control.* Physical redundancy increases hardware cost [9], while fuzzy [8] or black-box RL policies [10] obscure channel credibility. As synthesized in Table I, this framework jointly formulates fault diagnosis, virtual sensing, calibrated edge vision, and closed-loop actuation.

#figure(
  placement: top,
  scope: "parent",
  image("outputs/fig1_system_architecture.png", width: 82%),
  caption: [Three-layer architecture: (1) Field Layer; (2) Edge Reliability and Perception Layer #rev[(with $T >= 1.0$ calibration guard and immediate buffer freezing)]; and (3) Multimodal Fusion & Actuation Engine (Algorithm 1).]
)

= III. Methodology

== A. End-to-End System Architecture
The edge pipeline comprises three layers (Fig. 1): (1) a *Field Layer* interfacing capacitive moisture, temperature, humidity, and EC probes, CMOS camera, and irrigation valve; (2) an *Edge Reliability & Perception Layer* executing fault diagnosis, virtual estimation, and CNN inference (`sensors/`, `vision/`); and (3) a *Multimodal Fusion & Actuation Engine* (`fusion/`) running Algorithm 1.

== B. Sensor Health Monitoring and Fault Taxonomy
Let $s_t$ denote the raw reading at time $t$ and $hat(s)_t^("ref")$ a reference baseline. Five fault categories are modeled (six experimental conditions splitting stuck-at high and low):

#text(style: "italic")[1) Gradual Drift:] Nominal pre-fault reference uses same-time-yesterday telemetry, $hat(s)_t^("ref") = s_(t - 24 upright(h))$, tracked via Exponentially Weighted Moving Average (EWMA):
$ r_t = upright(E W M A)_alpha (s_t - hat(s)_t^("ref")). $
A drift fault is flagged if $|r_t| > tau_d$ #rev[($tau_d = 1.6%$ VWC)] persistently across dwell window $T_p = 2.0 upright(h)$. *Failure Mode Analysis:* When drift persists $> 24 upright(h)$, $s_(t-24 upright(h))$ also drifts, cancelling $r_t$; upon detection, $hat(s)_t^("ref")$ switches to the causal virtual estimate $hat(s)_t$.

#text(style: "italic")[2) Stuck-at Value:] Identified by rolling variance collapse over $w = 1.0 upright(h)$:
$ upright(V a r)(s_(t-w:t)) < sigma_("floor")^2, quad sigma_("floor") = 0.05. $

#text(style: "italic")[3) Spike / Outlier:] Detected via the robust Hampel identifier:
$ z_t = (|s_t - upright(m e d)(s_(t-w:t+w))|) / (1.4826 dot upright(M A D)(s_(t-w:t+w))) > z_("thresh") $
#rev[with $z_("thresh") = 6.0$ (justified by sensitivity analysis in Section V-F)], gated by humidity/EC rain-infiltration plausibility co-movement.

#text(style: "italic")[4) Elevated Noise:] Tracked via rolling standard deviation exceeding commissioning baseline $sigma_0$:
$ upright(s t d)(s_(t-w:t)) > k dot sigma_0, quad k = 1.8. $

#text(style: "italic")[5) Complete Failure:] Triggered on NaN or physical bound violations ($s_t < 0%$ or $s_t > 60%$ VWC). Persistent anomalies require dwell $T_p = 2.0 upright(h)$ ($0.5 upright(h)$ for complete failure).

== C. Cross-Sensor Virtual Estimation & Buffer Integrity
Upon commissioning, a causal ridge-regression observer predicts soil moisture from diurnal basis and correlated microclimate/EC telemetry:
$ hat(s)_t = bold(w)^top bold(x)_t, \
  bold(x)_t = [sin((2 pi t)/24), cos((2 pi t)/24), bold(s)_t^("corr"), s_(t-1)^("safe"), macron(s)_(t-w:t), Delta s] $
where $bold(s)_t^("corr") = [T_t, H_t, "EC"_t]$, and in closed-loop actuation a physics-informed observer propagates ET dry-down and irrigation recharge. #rev[*Immediate Pre-Flag Buffer Integrity:* Waiting for full dwell confirmation ($T_p = 2.0 upright(h)$, 8 steps) before gating allows up to 7 suspect samples to pull the observer state toward the fault. Therefore, measurement assimilation freezes immediately whenever an instantaneous anomaly fires (`flag` or `instantaneous_bad`), relying purely on recursive model propagation until nominal readings return.]

Channel reliability weight $w_t in [0.05, 1.0]$ adjusts dynamically:
$ w_t = cases(
  max(0.05, 0.5 exp(-(|r_t|) / sigma)) & "if flag"_t = 1,
  min(w_(t-1) + rho, 1.0) & "if flag"_t = 0
) $
with residual scale $sigma = 1.5$ and recovery rate $rho = 0.10$.

== D. CNN-Based Visual Crop Stress Classification
Leaf imagery ($96 times 96$ RGB) is classified into *Healthy*, *Water-stressed*, and *Selected biotic foliar stress* (maize Common Rust and Northern Leaf Blight) using the 40,771-parameter depthwise-separable CNN in Table II. Restricting imagery to maize (*Zea mays*) avoids inter-species bias.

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

*TinyML Edge Profiling:* Per [11], static INT8 FX quantization (`qnnpack`, 100-sample validation calibration batch, per-channel symmetric weights + per-tensor affine activations) compresses Flash footprint 59.5% (`165.3 KB` $arrow.r$ `67.0 KB`) with `147.5 KB` peak SRAM buffer (within 512 KB on ESP32-S3/STM32H7), `3.23M MACs` (`6.45M FLOPs`), and `1.88 ms` host CPU latency (projected $<180$ ms and $<1.2$ mJ/inference on 240 MHz Xtensa LX7).

#rev[*Overconfidence-Safe Calibration Guard:* Temperature scaling $p_c = upright(s o f t m a x)(z_c / T)$ is constrained to $T >= 1.0$ ($T_("safe") = max(1.0, T_("val"))$) in deployment, preventing validation logit sharpening ($T < 1.0$) from inducing test overconfidence under temporal sequence shifts.]

== E. #rev[False-Alarm-Safe Reliability-Modulated Fusion]
Algorithm 1 fuses moisture telemetry exclusively over dedicated soil-moisture probes $cal(S)_("moist") subset cal(S)_("sensors")$:
$ M_t = (sum_(i in cal(S)_("moist")) w_(i,t) hat(s)_(i,t)) / (sum_(i in cal(S)_("moist")) w_(i,t)) $
simplifying for single-probe deployments to $M_t = upright(c l i p)(hat(s)_t^("moist"), 10%, 55%)$.

#rev[To resolve the false-alarm triggering contradiction identified during review (where static $beta = 0.45 > theta_("on") = 0.18$ allowed uncorroborated visual false alarms to exceed $theta_("on")$ alone), Eq. (8) introduces a *reliability-modulated visual weight* $beta(w_t)$ and a crop-safety-tapered salinity penalty:]
#rev[$ E_t = upright(c l i p)(alpha Delta M_t^("norm") + beta(w_t) P("WaterStress" | bold(x)_t) \
  quad - gamma(M_t) upright(E C)_t^("pen"), 0, 1) $]
where $Delta M_t^("norm") = max(0, 1 - M_t / M_("target"))$ ($M_("target") = 42.0%$ VWC), and:
#rev[$ beta(w_t) = beta_0 + beta_u (1 - w_("moist",t)) $]
#rev[with $alpha = 1.00$, $beta_0 = 0.16$, $beta_u = 0.34$, $gamma_0 = 0.30$, and trigger threshold $theta_("on") = 0.20$ ($t_("cool") = 4.0 upright(h)$). *False-Alarm Immunity Proof:* When the sensor is healthy ($w_("moist",t) = 1.0$) and soil moisture is adequate ($M_t >= M_("target") arrow.r.double Delta M_t^("norm") = 0$), even maximum visual false-positive confidence $P("WaterStress" | bold(x)_t) = 1.0$ yields $E_t = beta_0 dot 1.0 = 0.16 < theta_("on") = 0.20$, mathematically guaranteeing immunity against uncorroborated visual false alarms. Conversely, when a sensor fault degrades reliability ($w_t arrow.r 0.05$), $beta(w_t)$ rises smoothly to $0.483$, enabling immediate visual protection. Salinity deferral $gamma(M_t) = gamma_0 dot upright(c l i p)((M_t - 32.5) / 4.0, 0, 1)$ tapers to zero near stress ($32.5%$ VWC) so high EC never forces wilting.] Pulse duration scales as:
$ d_t = f(E_t) = min(d_("max"), d_("base") + k_d dot max(0, E_t)) $
with $d_("base") = 5.0$ min, $k_d = 18.0$ min, and $d_("max") = 15.0$ min.

#rect(stroke: 0.75pt, inset: 0.45em, width: 100%)[
  #set text(size: 7.7pt)
  *Algorithm 1: #rev[Reliability-Modulated] Multimodal Irrigation Control*
  #line(length: 100%, stroke: 0.45pt)
  *Require:* Telemetry $bold(s)_t$; image $bold(x)_t$; sensor history; $t_("last")$ \
  *Ensure:* Valve command $u_t in {"ON", "OFF"}$; pulse duration $d_t$ (min) \
  1: *for* each channel $i in cal(S)_("sensors")$ *do* \
  2: $quad r_i arrow.l s_t [i] - hat(s)_t^("ref") [i]$; $quad$#rev[$("flag"_i, "bad"_i) arrow.l "Monitor"(r_i, "hist"_i)$] \
  3: #rev[$quad$*if* $"flag"_i$ or $"bad"_i$ *then* freeze estimator history buffer *end if*] \
  4: $quad hat(s)_t [i] arrow.l$ Eq. (5); $quad w_t [i] arrow.l$ Eq. (6) branch on $"flag"_i$ \
  5: *end for* \
  6: Compute $P("WaterStress" | bold(x)_t)$ #rev[with safe temperature guard ($T >= 1.0$)] \
  7: Compute $M_t$, #rev[$beta(w_t)$], and $E_t$ using Eqs. (7)--(9) \
  8: *if* $E_t > theta_("on")$ *and* $(t - t_("last")) >= t_("cool")$ *then* $u_t arrow.l "ON"$; $d_t arrow.l f(E_t)$; $t_("last") arrow.l t$ \
  9: *else* $u_t arrow.l "OFF"$; $d_t arrow.l 0$ *end if* \
  10: *return* $u_t, d_t$
]

= IV. Implementation and Setup
No physical edge hardware was fabricated; all results derive from a reproducible Python/PyTorch codebase (`https://github.com/vijay1270/irrigation_sim`), isolating algorithmic fault accommodation from uncontrolled field confounders.

== A. Sensor Trace Generation and Fault Protocol
Environmental telemetry combines diurnal sinusoids and AR(1) noise ($phi = 0.85, sigma = 0.35$) across $N = 200$ randomized 72-hour trials per fault mode. Metrics use *trial-episode definitions*: True Positive (flagged during active fault after $T_p$), False Negative (window ends undetected), False Positive (flagged pre-fault), and per-step nominal False-Alarm rate. A 96h gradual drift trace ($0.15%$/h at $t=48$ h) evaluates virtual reconstruction.

== B. Vision Dataset, Temporal Split, and #rev[OOD Protocol]
The CNN is trained for 50 epochs (AdamW, lr = $5 times 10^(-4)$, weight decay $10^(-4)$, label smoothing 0.02) on 3,600 maize images: *Water-stressed* (1,200 Zenodo growth-chamber drought timelapse frames [14]), *Healthy* (600 Zenodo well-watered control patches sharing identical chamber optics + 600 PlantVillage *Corn_healthy* [13]), and *Selected biotic stress* (600 Common Rust + 600 Northern Leaf Blight from PlantVillage [13]).

*Train/Test Split and Source Constraint:* Because the Zenodo dataset contains one drought plant and one control plant, a plant-disjoint split is structurally infeasible. We enforce three contiguous temporal blocks (`80%/10%/10%` train/val/test) with zero SHA-1 duplicates across splits, framing CNN accuracy strictly as *controlled benchmark performance under source-dependent evaluation*. #rev[Additionally, we perform zero-shot out-of-distribution (OOD) validation on 513 unseen PlantVillage *Corn Gray Leaf Spot* (*Cercospora zeae-maydis*) images excluded entirely from training, validation, and testing.]

== C. Closed-Loop FAO-56 Hydrology Simulation
Soil moisture $s_t$ (% VWC) evolves at $Delta t = 15$ min via discrete FAO-56 dual crop-coefficient mass balance:
$ s_(t+1) = s_t - upright(E T)_t (s_t) dot Delta t + R_t dot Delta t + I_t - D_t (s_t) $
with recharge $I_t = u_t d_t kappa eta_("irrig")$ ($kappa = 0.42%$/min, $eta_("irrig") = 0.82$, $q = 0.18$ L/m²/min), evapotranspiration $upright(E T)_t = upright(E T)_0(t) K_s(s_t)$ where $upright(E T)_0 = f_("diurnal")(t) f_T(T_t) f_H(H_t)$ ($f_("diurnal") = 0.08 + 0.16 max(0, sin(2 pi (t-6)/24))$, $f_T = 1+0.015(T_t-27)$, $f_H = 1+0.60(1-H_t/100)$), $K_s(s_t) = min(1, max(0, (s_t - s_("wp"))/(s_("stress") - s_("wp"))))$, and drainage $D_t = k_("drain") max(0, s_t - s_("fc"))$ ($s_("fc") = 50%$, $s_("wp") = 18%$, $s_("stress") = 31%$, $M_("target") = 42%$, $k_("drain") = 0.18$). A *water-stress event* is a contiguous excursion $s_t < 31.0%$ VWC lasting $>= 1.0 upright(h)$ ($>= 4$ steps). Reported water savings represent *simulation outcomes under FAO-56 hydrology*.

= V. Results and Discussion

== A. Sensor Fault Diagnosis and Virtual Self-Correction
In the 96h drift trace (Fig. 2, $0.15%$/h at $t=48$ h), fault detection occurs at $t=53$ h (5.0h latency), and virtual reconstruction cuts RMSE from 10.18% to #rev[0.66% VWC (93.5% reduction)]. Across 200 trials/type (Table III, Fig. 3), complete failure (`F1 = 0.97`) and spike (`F1 = 0.84`) are detected most reliably, while drift exhibits a 3.5% false-alarm rate.

#figure(
  image("outputs/fig2_drift_calibration.png", width: 80%),
  caption: [Simulated 96h soil-moisture trace under illustrative gradual drift ($0.15%$/h at $t=48$ h).]
)

#figure(
  caption: [Fault Detection Performance (Mean $plus.minus$ Std, $N=200$ Trials/Type)],
  {
    set text(size: 6.8pt)
    set table(inset: 1.5pt)
    table(
      columns: (0.80fr, 0.94fr, 0.94fr, 0.94fr, 0.94fr, 1.18fr),
      stroke: none,
      table.hline(stroke: 1pt),
      table.header([*Fault type*], [*Prec.*], [*Rec.*], [*F1*], [*Lat. (h)*], [*FA rate*]),
      table.hline(stroke: 0.5pt),
      [Drift], [$0.90 plus.minus 0.12$], [$0.72 plus.minus 0.15$], [$0.79 plus.minus 0.13$], [$7.34 plus.minus 3.01$], [$0.035 plus.minus 0.035$],
      [Stuck-at], [$0.99 plus.minus 0.01$], [$0.70 plus.minus 0.07$], [$0.82 plus.minus 0.05$], [$2.84 plus.minus 0.10$], [$0.001 plus.minus 0.001$],
      [Spike], [$0.79 plus.minus 0.17$], [$0.92 plus.minus 0.16$], [$0.84 plus.minus 0.14$], [$0.12 plus.minus 0.58$], [$0.001 plus.minus 0.001$],
      [Noise], [$0.87 plus.minus 0.09$], [$0.75 plus.minus 0.12$], [$0.80 plus.minus 0.10$], [$2.08 plus.minus 0.53$], [$0.013 plus.minus 0.009$],
      [Failure], [$1.00 plus.minus 0.00$], [$0.94 plus.minus 0.02$], [$0.97 plus.minus 0.01$], [$0.42 plus.minus 0.00$], [$0.000 plus.minus 0.000$],
      table.hline(stroke: 1pt)
    )
  }
)

#figure(
  image("outputs/fig3_fault_detection_scores.png", width: 76%),
  caption: [Precision, recall, and F1 across five fault modes ($N=200$ trials/type).]
)

#rev[*Vision Compensation Under Drift:* Across 20 closed-loop drift runs, pre-flag buffer freezing prevented observer co-drifting so 0.15%/h drift became detectable on all 20 seeds (7.6%--86.6% coverage), with vision initiating 66.7% of pre-detection missed-window pulses (0.0% stress). At 0.05%/h drift, 6/20 seeds had $<5%$ detection and 12.5% of missed-window pulses came from vision (0.0% stress).]

== B. Visual Water-Stress Classification, #rev[Calibration, & OOD Validation]
Across 5 seeds (Table IV, Fig. 4), the CNN attains 82.9% ($plus.minus$0.4%) accuracy, 81.8% ($plus.minus$0.4%) macro-F1, #rev[multiclass Brier score $0.232 plus.minus 0.002$ ($0.077$/class), and seed-0 NLL 0.341]. Static INT8 quantization halves Flash storage (`165.3 -> 67.0 KB`) at zero accuracy loss (Table V).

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
    rev[Brier score (raw / cal.)], rev[$0.232 plus.minus 0.002$ / $0.242 plus.minus 0.004$],
    rev[ECE (raw / safe $T >= 1.0$)], [$0.028 plus.minus 0.012$],
    [ECE (unconstrained $T = 0.623$)], [$0.064 plus.minus 0.008$],
    table.hline(stroke: 1pt)
  )
)

#figure(
  image("outputs/fig4_training_curves.png", width: 78%),
  caption: [Training and validation convergence over 50 epochs (seed-0).]
)

#rev[*Technical Justification of ECE Shift (2.8% $arrow.r$ 6.4%) & Safe Guard:* On the validation block, raw probabilities are slightly underconfident (mean confidence 81.9% vs. 83.9% accuracy; Val ECE = 7.56%). Validation NLL minimization yields $T = 0.623 < 1.0$, raising Val confidence to 87.1% and *reducing Val ECE to 5.42%* (NLL $0.306 arrow.r 0.288$). On the terminal test block, however, raw logits are already well-calibrated (mean confidence 82.3% vs. 83.1% accuracy; seed-0 raw ECE = 2.55%, 5-seed 2.8%). Applying $T = 0.623$ across this temporal shift over-sharpens test confidence to 87.8%, producing a $+4.7%$ overconfidence gap (Fig. 5). Per-class test ECE confirms this asymmetry: `Other-stress` improves ($0.016 arrow.r 0.006$), whereas `Healthy` ($0.015 arrow.r 0.063$) and `Water-stressed` ($0.022 arrow.r 0.062$) degrade on misclassified chamber samples. Enforcing our *overconfidence-safe calibration guard* ($T >= 1.0$) selects $T = 1.000$ across all seeds and preserves `ECE = 2.8%`.]

#figure(
  image("outputs/fig_reliability_diagram.png", width: 84%),
  caption: [#rev[Reliability diagram (seed-0): raw/safe $T=1.0$ (ECE=0.025) vs. unconstrained $T=0.623$ (ECE=0.063).]]
)

#rev[*Root Cause of 50% Healthy Misclassification:* Per-source test breakdown (Fig. 6) isolates the error: `PlantVillage_Corn_healthy` scores *60/60 (100.0%)*, `Corn_rust` *60/60 (100.0%)*, `Corn_blight` *59/60 (98.3%)*, and `Zenodo_DroughtPlant` *120/120 (100.0%)*, whereas `Zenodo_WellWatered` scores *0/60 (0.0%)* (all 60 classified as `Water-stressed`). Both Zenodo plants share near-identical pink LED grow-light spectra (mean RGB `[197, 139, 149]` vs. `[196, 137, 148]`) and a 2:1 drought-to-control training ratio over turgid early frames. Crucially, revised Eq. (8) ($beta_0 = 0.16 < theta_("on") = 0.20$) blocks unwarranted irrigation from this false-positive mode at adequate moisture.]

#rev[*Independent Unseen Disease Validation:* Evaluated zero-shot on 513 unseen PlantVillage *Gray Leaf Spot* images excluded from train/val/test, seed-0 classifies *512/513 (99.8%)* as *Selected biotic stress*, 1/513 (0.2%) as *Healthy*, and *0/513 (0.0%) as Water-stressed*.]

#figure(
  image("outputs/fig5_confusion_matrix.png", width: 70%),
  caption: [Seed-0 test confusion matrix (83.1% acc.; Healthy F1 66.3%, Water-stressed F1 80.0%, Biotic F1 99.6%). #rev[Errors stem exclusively from Zenodo well-watered chamber leaves.]]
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

== C. Closed-Loop Control & #rev[Proposed vs. Sensor + Vision]
Across 20 runs cycling all six fault types (Table VI, Fig. 7), `Proposed` uses the least water (#rev[`11.56 ± 0.23 L/m²/wk`, *20.7% savings* vs. fixed timer `14.58`, Wilcoxon $p = 2 times 10^(-6)$]) with zero stress events. #rev[Paired Wilcoxon tests show significant water reductions over `Single sensor` ($p = 0.00026$), `Redundant sensors` ($p = 0.024$), and `Fault-aware only` ($p = 0.024$), while single and redundant baselines incur positive stress (`0.054` and `0.107/mo`).]

#figure(
  caption: [Simulated Closed-Loop Summary (20 Runs/Strategy, Mean $plus.minus$ Std)],
  table(
    columns: (1.22fr, 1.25fr, 1.05fr, 1.12fr),
    stroke: none,
    table.hline(stroke: 1pt),
    table.header([*Control strategy*], [*Water (L/m²/wk)*], [*Events/mo.*], [*Stress hrs (%)*]),
    table.hline(stroke: 0.5pt),
    [Fixed timer], [$14.58 plus.minus 0.00$], [$0.000 plus.minus 0.000$], [$0.00 plus.minus 0.00$],
    rev[Single sensor], rev[$12.10 plus.minus 0.87$], [$0.054 plus.minus 0.240$], [$0.05 plus.minus 0.23$],
    [Redundant sensors], [$11.66 plus.minus 0.27$], [$0.107 plus.minus 0.330$], rev[$0.12 plus.minus 0.37$],
    rev[Fault-aware only], rev[$11.66 plus.minus 0.27$], rev[$0.000 plus.minus 0.000$], rev[$0.00 plus.minus 0.00$],
    rev[Sensor + vision], rev[$11.88 plus.minus 0.68$], [$0.000 plus.minus 0.000$], [$0.00 plus.minus 0.00$],
    rev[Proposed (full)], rev[$11.56 plus.minus 0.23$], [$0.000 plus.minus 0.000$], [$0.00 plus.minus 0.00$],
    table.hline(stroke: 1pt)
  )
)

#figure(
  image("outputs/fig6_water_comparison.png", width: 80%),
  caption: [Weekly water use and stress-time fraction across evaluated control strategies (20 runs each).]
)

#rev[*Quantitative Advantage Over Simpler `Sensor + vision` Fusion:* Table VII evaluates five operational regimes across 20 paired seeds. Whereas naive `Sensor + vision` handles simple stuck-at-high faults when cameras operate cleanly, it fails severely under four realistic conditions: (1) under the CNN's *50% healthy false-positive rate*, `Sensor + vision` over-irrigates at `71.24 L/m²/wk` vs. `14.50` for revised `Proposed` (*79.6% waste reduction*, $p < 0.001$; legacy $beta=0.45$ wasted `83.51`); (2) under *72h stuck-at-low faults*, trusting the false-low probe wastes `16.65` vs. `11.51 L/m²/wk` (*30.9% savings*, $p < 0.001$); (3) under *camera blackout + stuck-at-high*, `Sensor + vision` suffers `5.02%` stress (`26.7%` min moisture) whereas `Proposed` maintains *0.00% stress* via virtual sensing ($p < 0.001$); and (4) under *high salinity* (`EC ~2.5 dS/m`), `Proposed` modulates irrigation significantly ($p < 0.001$) at `0.00%` stress. Fig. 8 verifies stuck-at-high protection (`25.3%` min moisture / `25.5%` stress naive vs. `34.3%` / `0.0%` proposed).]

#figure(
  caption: [#rev[Proposed vs. Simpler Sensor + Vision (20 Paired Seeds, Wilcoxon $p$)]],
  table(
    columns: (1.72fr, 1.02fr, 1.02fr, 0.72fr),
    stroke: none,
    table.hline(stroke: 1pt),
    table.header([*Scenario (Metric)*], [*Sensor+Vis.*], [*Proposed*], [*$p$-val.*]),
    table.hline(stroke: 0.5pt),
    rev[Mixed 6-fault (Water)], rev[$11.88 plus.minus 0.68$], rev[$11.56 plus.minus 0.23$], rev[0.330],
    rev[50% Visual FP (Water)], rev[$71.24 plus.minus 0.39$], rev[$14.50 plus.minus 1.05$], rev[$< 0.001$],
    rev[Stuck-at-low 72h (Water)], rev[$16.65 plus.minus 0.36$], rev[$11.51 plus.minus 0.20$], rev[$< 0.001$],
    rev[Cam. blackout (Stress %)], rev[$5.02 plus.minus 2.22$], rev[$0.00 plus.minus 0.00$], rev[$< 0.001$],
    rev[High EC $approx$ 2.5 (Water)], rev[$11.54 plus.minus 0.22$], rev[$11.42 plus.minus 0.21$], rev[$< 0.001$],
    table.hline(stroke: 1pt)
  )
)

#figure(
  image("outputs/fig7_faulted_scenario.png", width: 80%),
  caption: [Dynamic response to sustained stuck-at-high fault ($t=40$ h): naive drops to #rev[25.3% VWC (25.5% stress)], proposed holds #rev[34.3% VWC (0.0% stress)].]
)

== D. Component Ablation & #rev[Buffer-Integrity Impact]
Table VIII summarizes the 15-seed ablation across stuck-at-high, drift, noise, and spike faults. #rev[Enforcing immediate `instantaneous_bad` buffer gating eliminates pre-flag estimator contamination, cutting `+ Reliability` stress from `3.99%` down to `0.00%` (while `Moisture only` incurs `0.09 ± 0.27%`). Combined with Table VII, this proves both channels are mutually non-redundant: vision bridges sub-threshold drift (Section V-A), while reliability eliminates visual FP waste, stuck-at-low waste, and camera-blackout starvation.]

#figure(
  caption: [Component Ablation (15 Seeds Cycling 4 Fault Types, Mean $plus.minus$ Std)],
  table(
    columns: (1.32fr, 1.22fr, 0.95fr, 1.05fr),
    stroke: none,
    table.hline(stroke: 1pt),
    table.header([*Variant*], [*Water (L/m²/wk)*], [*Stress (%)*], [*Min moist.*]),
    table.hline(stroke: 0.5pt),
    [Moisture only], [$11.70 plus.minus 0.26$], [$0.09 plus.minus 0.27$], [$33.16 plus.minus 1.38$],
    rev[\+ Reliability], rev[$11.66 plus.minus 0.27$], rev[$0.00 plus.minus 0.00$], rev[$33.89 plus.minus 0.68$],
    [\+ Vision], [$11.55 plus.minus 0.22$], [$0.00 plus.minus 0.00$], [$33.62 plus.minus 0.82$],
    rev[Proposed (Rel.+Vis.)], rev[$11.53 plus.minus 0.24$], [$0.00 plus.minus 0.00$], [$33.44 plus.minus 0.43$],
    table.hline(stroke: 1pt)
  )
)

== E. Multi-Fault Severity Evaluation
Table IX reports closed-loop robustness across all six fault severity sweeps ($0.5 times$--$2.0 times$). #rev[With immediate buffer freezing, gradual drift detection improves to 10.8% (from 0.0% previously) and stuck-at-low reaches 95.5% detection with `10.85 L/m²/wk` water use, maintaining `0.0%` stress across every condition.]

#figure(
  caption: [Closed-Loop Severity Sweep Across Six Fault Conditions],
  table(
    columns: (1.28fr, 0.80fr, 0.80fr, 0.92fr, 1.32fr),
    stroke: none,
    table.hline(stroke: 1pt),
    table.header([*Fault condition*], [*Detect (%)*], [*Stress (%)*], [*Min moist.*], [*Water (L/m²/wk)*]),
    table.hline(stroke: 0.5pt),
    [Complete failure], [100.0], [0.0], rev[33.77], rev[10.80],
    rev[Gradual drift], rev[10.8], [0.0], rev[33.15], rev[10.85],
    rev[Elevated noise], rev[28.1], [0.0], rev[33.84], rev[10.82],
    rev[Spike / outlier], rev[95.5], [0.0], rev[33.80], rev[10.85],
    rev[Stuck-at high], rev[95.5], [0.0], rev[33.77], rev[10.80],
    rev[Stuck-at low], rev[95.5], [0.0], rev[33.81], rev[10.85],
    table.hline(stroke: 1pt)
  )
)

#rev[== F. Sensitivity Analysis & Multi-Soil / Climate FAO-56 Sweep]
#rev[Fig. 9 justifies all key parameters experimentally: (a) Under 50% visual false positives, keeping $beta_0 in [0.10, 0.16] < theta_("on") = 0.20$ holds water at $13.7$--$14.8$ L/m²/wk, whereas crossing $theta_("on")$ ($beta_0 = 0.22 arrow.r 39.3$, legacy $0.45 arrow.r 83.4$ L/m²/wk) triggers severe over-irrigation. Sweeping $theta_("on") in [0.14, 0.28]$ shows a smooth water-vs-margin trade-off ($11.85 arrow.r 11.32$ L/m²/wk; min moisture $35.9% arrow.r 32.2%$), justifying $theta_("on") = 0.20$. (b) Across 50 detector trials, drift F1 peaks at $tau_d = 1.6%$ VWC (0.778, FA 0.035), $T_p = 2.0$ h cuts false alarms 42% vs. $1.0$ h, and Hampel F1 peaks sharply at $z_("thresh") = 6.0$ (0.850 vs. 0.462 at 3.5). (c) Across *Sandy Loam*, *Loam*, and *Clay Loam* under *Temperate* and *Hot/Arid* FAO-56 regimes (10 seeds each), `Proposed` saves 28.6%--49.8% water in Temperate climates and prevents the 37.8% (Loam) and 66.6% (Clay Loam) stress incurred by fixed timers in Hot/Arid simulations while maintaining 0.0% stress and lowest variance.]

#figure(
  placement: top,
  scope: "parent",
  image("outputs/fig_sensitivity_analysis.png", width: 84%),
  caption: [#rev[Sensitivity and multi-soil FAO-56 robustness: (a) $beta_0 < theta_("on")$ false-alarm phase boundary; (b) drift $tau_d$ Precision/Recall/F1; (c) Hot/Arid multi-soil simulation.]]
)

== G. Limitations
Four limitations apply: (1) the 82.9% CNN accuracy is a controlled benchmark under source-dependent temporal evaluation; (2) `Water-stressed`/`Healthy` chamber leaves come from Zenodo while `Selected biotic stress` comes from PlantVillage, coupling disease class with acquisition source; (3) inference latency is host-benchmarked rather than measured on physical ESP32-S3 silicon; and (4) #rev[sensor fault injection and multi-soil FAO-56 hydrology represent simulation outcomes requiring real-time field telemetry and outdoor agronomic trials.]

= VI. Conclusion and Future Work
This paper demonstrated an offline edge-intelligence framework unifying fault diagnosis, #rev[immediate buffer-frozen] virtual self-correction, lightweight CNN stress inference, and #rev[false-alarm-safe reliability-modulated] closed-loop control. Virtual estimation cut drift RMSE by #rev[93.5%] (`10.18%` $arrow.r$ `0.66%` VWC). #rev[Reassessing Eq. (8) ($beta_0 = 0.16 < theta_("on") = 0.20$) and enforcing $T >= 1.0$ safe calibration resolved false-alarm and overconfidence vulnerabilities while cutting simulated water use by 20.7% vs. fixed timers and outperforming `Sensor + vision` across 50% visual false positives, stuck-at-low faults, and camera blackouts ($p < 0.001$).] Future work includes physical ESP32-CAM deployment, real-time field sensor validation, and multi-site outdoor trials.

= Acknowledgment
Maize drought imagery was provided by NC State University via Zenodo (DOI: `10.5281/zenodo.10991581`) [14]; foliar reference imagery was obtained from PlantVillage [13].

#colbreak()

= References
#set text(size: 8pt)
#set par(first-line-indent: 0pt, justify: true, leading: 0.38em, spacing: 0.40em)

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
