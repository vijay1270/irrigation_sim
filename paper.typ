#set page(
  paper: "us-letter",
  margin: (x: 0.625in, top: 0.70in, bottom: 0.70in),
  header: context {
    if counter(page).get().first() > 1 {
      align(center, text(size: 8pt, fill: luma(90))[
        IEEE TRANSACTIONS / CONFERENCE PREPRINT --- SENSOR RELIABILITY-AWARE EDGE INTELLIGENCE
      ])
    }
  },
  footer: context {
    align(center, text(size: 9pt)[#counter(page).display()])
  }
)

#set text(font: "Times New Roman", size: 9.8pt)
#set par(justify: true, leading: 0.42em, first-line-indent: 1.2em)
#set math.equation(numbering: "(1)")
#set table(inset: 2.5pt)

// Professional IEEE figure and table caption formatting
#show figure.caption: it => {
  set text(size: 8.5pt)
  if it.kind == table {
    align(center)[
      #v(0.2em)
      #text(size: 8.5pt, weight: "bold", smallcaps[Table #it.counter.display("I")]) \
      #text(size: 8.5pt, smallcaps[#it.body])
      #v(0.2em)
    ]
  } else {
    [ *Fig. #it.counter.display().* #it.body ]
  }
}

// Title and Authors block (spanning full width)
#align(center)[
  #v(0.06in)
  #text(size: 16pt, weight: "bold")[
    A Simulation-Based Sensor Reliability-Aware Edge-Intelligence Framework for Crop Water-Stress Detection and Closed-Loop Irrigation
  ]
  #v(0.7em)

  #grid(
    columns: (1fr,),
    gutter: 0.5em,
    [
      #text(size: 10pt, weight: "bold")[
        K B Charan Teja, Turaga Krishna Kartheek, V Dhatrish, Vijaya Raghavan N\*, Saranya S N, Madhumala R B
      ] \
      #v(0.2em)
      #text(size: 8.8pt, style: "italic")[
        Dept. of CSE (IoT, Cybersecurity incl. Blockchain) \
        Dayananda Sagar Academy of Technology and Management \
        Bengaluru, India
      ] \
      #v(0.15em)
      #text(size: 7.8pt)[
        charantejakb\@gmail.com, turagakrishnakartheek\@gmail.com, dhatrishvemullapally\@gmail.com, vijayraghavan2018\@gmail.com, saranya-csicb\@dsatm.edu.in, madhumala-cse\@dsatm.edu.in
      ] \
      #v(0.1em)
      #text(size: 8pt, style: "italic")[\*Corresponding author: Vijaya Raghavan N]
    ]
  )
  #v(0.6em)
]

// Abstract and Index Terms box
#rect(stroke: none, inset: (x: 1.8em, y: 0.35em))[
  #set text(size: 9pt)
  #set par(first-line-indent: 0pt, justify: true, leading: 0.46em)
  *#text(style: "italic")[Abstract]*---*Low-cost Internet of Things (IoT) sensor networks are increasingly deployed to guide precision irrigation, but the transducers that make dense deployments affordable are also the most vulnerable: capacitive soil-moisture probes suffer electrochemical drift, electrical-conductivity (EC) probes foul with biofilm, and analog front-ends incur stuck-at and transient spike faults. Most existing smart-irrigation frameworks naively trust every incoming measurement and require cloud connectivity, neither of which holds reliably in field agriculture. This paper presents a fully offline edge-intelligence framework uniting three capabilities typically investigated in isolation: (i) it diagnoses five physical sensor fault categories across six experimental conditions and accommodates degraded channels via cross-sensor virtual estimation (virtual self-correction); (ii) it classifies crop water stress directly on-device from leaf imagery using an edge-targeted lightweight depthwise-separable convolutional neural network (CNN) trained on verified photographic maize drought data, achieving 82.9% accuracy ($plus.minus$0.4%, raw ECE 2.8%) as a controlled benchmark performance under source-dependent evaluation; and (iii) it closes the actuation loop through a multimodal fusion engine that weighs sensor evidence by live reliability weights and calibrated posterior probabilities. In an illustrative 96-hour gradual drift scenario (0.15%/h), virtual self-correction reduces soil-moisture tracking RMSE from 10.18% to 0.48% volumetric water content (VWC), though detection latency averages 7.34h across 200 randomized 72h trials and drops in short-window sweeps where drift remains below diurnal persistence thresholds. In closed-loop simulation using an FAO-56 dual crop-coefficient soil-water balance model, the reliability-aware controller reduces water use by 16.8% relative to fixed-timer scheduling (a simulation outcome rather than agronomic field evidence) while eliminating water-stress events under injected faults. A component ablation confirms that vision-based inference is the vital safeguard against sensor hesitation: sensor monitoring alone can transiently increase stress-time fraction during fault handover ($0.09% arrow.r 3.99%$), but multimodal fusion eliminates stress episodes entirely.*

  #v(0.4em)
  *#text(style: "italic")[Index Terms]*---*Precision agriculture, Internet of Things, sensor fault detection, virtual self-correction, edge AI, TinyML, convolutional neural network, closed-loop irrigation, crop water stress, multimodal sensor fusion, FAO-56.*
]

#v(0.5em)

// Switch to IEEE 2-column layout
#show: columns.with(2, gutter: 0.25in)

// Custom heading styling
#show heading.where(level: 1): it => {
  set align(center)
  set text(size: 9.8pt, weight: "bold")
  v(0.35em)
  smallcaps(it.body)
  v(0.18em)
}

#show heading.where(level: 2): it => {
  set text(size: 9.5pt, weight: "bold", style: "italic")
  v(0.25em)
  it.body
  v(0.14em)
}

= I. Introduction
Agriculture accounts for approximately 70% of global freshwater withdrawals, prompting intensive adoption of Internet of Things (IoT) sensor networks to schedule irrigation based on localized soil and atmospheric telemetry rather than rigid timers or empirical intuition. However, the low-cost capacitive and resistive probes that render dense spatial instrumentation economically feasible are notoriously vulnerable to physical deterioration: electrode corrosion and mineral accumulation induce insidious calibration drift, organic biofouling distorts electrical conductivity (EC), and moisture ingress or connector degradation triggers intermittent spike and stuck-at faults. Conventional commercial irrigation controllers naively treat every raw telemetry value as ground truth and frequently depend on cloud backends, exposing closed-loop operations to communication outages and catastrophic over- or under-irrigation when transducers fail.

Concurrently, advances in edge machine learning (TinyML) permit deep neural networks to execute on sub-watt microcontrollers (e.g., ESP32-CAM) without cloud dependencies. Nonetheless, agricultural TinyML literature has overwhelmingly focused on foliar disease diagnosis and pest detection rather than the physiological water-deficit symptoms that directly govern irrigation decisions. Furthermore, computer-vision models are predominantly evaluated as standalone diagnostic tools rather than integrated feedback components within closed physical control loops. While fault-tolerant control theory establishes that systems can maintain stability under sensor faults by weighting observations by their estimated credibility, this paradigm has seen minimal translation to resource-constrained agricultural edge devices, where analytical sensor accommodation, visual stress perception, and closed-loop hydraulic actuation remain fragmented.

This work addresses this fragmentation by engineering an integrated, fully offline edge-intelligence architecture that unifies residual-based sensor fault diagnosis, cross-sensor virtual estimation (software-level fault accommodation / virtual self-correction), on-device visual crop water-stress inference, and calibrated-posterior-weighted closed-loop control. The primary contributions of this paper are:

- A residual-based sensor health-monitoring engine detecting five physical fault categories (evaluated across six experimental conditions, splitting stuck-at into high and low) paired with a ridge-regression virtual estimator that freezes healthy history buffers upon fault detection to prevent data contamination.
- An edge-targeted lightweight depthwise-separable CNN (40,771 parameters, 67.0 KB static INT8) for three-class crop stress classification, evaluated strictly as a controlled benchmark performance under source-dependent evaluation on real photographic maize imagery.
- A structured comparative analysis (Table I) synthesizing functional and architectural capabilities across prior smart irrigation and agricultural edge-AI literature.
- A reliability-aware multimodal fusion and closed-loop controller (Algorithm 1) that weighs soil-moisture probes by live reliability weights and modulates decisions with calibrated visual posterior probabilities.
- A comprehensive simulation-based evaluation coupling controller actions to an explicit FAO-56 dual crop-coefficient soil-water balance model, isolating water savings as a simulation outcome and demonstrating via ablation that on-device vision serves as an indispensable safeguard against sensor-uncertainty trade-offs.

= II. Related Work
*Sensor Drift, Anomaly Detection, and Virtual Calibration.* Unsupervised and self-supervised techniques have recently emerged to identify anomalous soil-moisture sensors in orchard deployments via contrastive representation learning and density clustering without labelled fault libraries [1]. Deep-learning self-calibration frameworks leveraging saturation and field-capacity reference points have demonstrated autonomous sensor realignment without manual recalibration [2], [3]. While effective, these methods treat fault isolation as an isolated telemetry post-processing task and stop short of evaluating closed-loop hydraulic consequences. Furthermore, analytical substitution via virtual estimators provides software-level fault accommodation rather than electrochemical hardware recalibration.

*Edge AI and TinyML for Precision Agriculture.* Microcontroller-class vision nodes (e.g., ESP32-CAM, ARM Cortex-M4) have demonstrated remarkable efficacy for offline foliar disease classification, achieving over 90% accuracy with pruned and quantized architectures [4], [5]. Explainable Grad-CAM networks have been deployed on edge devices for viticulture diagnostics [6], and edge processors have been systematically profiled for pest recognition [7]. However, as highlighted in a 2026 deployment-oriented review by Silva et al. [11], edge agricultural studies frequently suffer from incomplete embedded profiling (omitting peak RAM, MACs, and energy) and exclusively address biotic pathology rather than abiotic water stress required for closed-loop irrigation.

#figure(
  caption: [Comparative Synthesis with Prior Smart Agriculture and Edge-AI Systems (Sens.: physical sensors; Fault: fault diagnosis; Virt.: virtual self-correction; Vision: crop stress; Edge: TinyML; Loop: closed-loop; Joint: integrated evaluation).],
  table(
    columns: (1.2fr, 0.6fr, 0.6fr, 0.6fr, 0.7fr, 0.6fr, 0.6fr, 0.6fr),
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

*Fault-Tolerant Closed-Loop Control.* Physical sensor redundancy provides fault resilience but increases hardware and maintenance costs [9]. Fuzzy-logic irrigation controllers adapt more dynamically than static timers [8], and end-to-end deep reinforcement learning has been explored for fault-tolerant actuator control [10]. However, black-box policies obscure individual channel reliability. Our framework explicitly exposes sensor credibility scores to corroborate independent on-device visual evidence. As synthesized in Table I, existing literature addresses these subsystems in isolation; our work is the first to jointly formulate and evaluate fault diagnosis, virtual self-correction, edge vision, and closed-loop actuation in an integrated pipeline.

#figure(
  placement: top,
  scope: "parent",
  image("outputs/fig1_system_architecture.png", width: 95%),
  caption: [System architecture of the sensor reliability-aware edge node across three functional layers: (1) Field Layer (transducers, camera, hydraulic solenoid); (2) Edge Reliability and Perception Layer (residual fault detector, virtual state estimator, 40k-parameter TinyML CNN with temperature scaling); and (3) Multimodal Fusion & Actuation Engine. Pipeline execution follows: Sensors $arrow.r$ Fault monitor $arrow.r$ Virtual estimator $arrow.r$ CNN $arrow.r$ Multimodal fusion $arrow.r$ Closed-loop controller $arrow.r$ Actuator $arrow.r$ Soil/plant dynamics $arrow.r$ Sensor feedback.]
)

= III. Methodology

== A. End-to-End System Architecture
The framework operates as an edge pipeline organized into three layers (Fig. 1): (1) a *Field Layer* interfacing physical capacitive soil moisture, temperature, relative humidity, and soil EC sensors alongside a CMOS camera and irrigation valve; (2) an *Edge Reliability and Perception Layer* executing statistical fault detection, cross-sensor virtual estimation, and on-device CNN water-stress inference; and (3) a *Multimodal Fusion & Actuation Engine* executing Algorithm 1 to govern closed-loop irrigation. The execution follows: *Sensors $arrow.r$ Fault monitor $arrow.r$ Virtual estimator $arrow.r$ CNN $arrow.r$ Multimodal fusion $arrow.r$ Controller $arrow.r$ Solenoid valve $arrow.r$ Soil hydrology $arrow.r$ Sensor telemetry feedback.*

== B. Sensor Health Monitoring and Fault Taxonomy
Let $s_t$ denote the raw observation from a given transducer at time $t$ and $hat(s)_t^("ref")$ a reference baseline. The fault taxonomy encompasses five physical categories: gradual drift, stuck-at, spike/outlier, elevated noise, and complete failure. Stuck-at faults are evaluated in both high and low directions, establishing six distinct experimental conditions.

#text(style: "italic")[1) Gradual Drift:] During nominal pre-fault operation, the reference is established from the same-time-yesterday reading, $hat(s)_t^("ref") = s_(t - 24 upright(h))$. The drift residual is tracked via an Exponentially Weighted Moving Average (EWMA):
$ r_t = upright(E W M A)_alpha (s_t - hat(s)_t^("ref")) $
A drift fault is flagged if $|r_t| > tau_d$ persistently across dwell window $T_p = 2.0 upright(h)$.
*Failure Mode Analysis:* If gradual drift persists for $> 24 upright(h)$, the 24h-lagged reference $s_(t-24 upright(h))$ begins drifting as well, cancelling the residual. To prevent this failure mode, once a fault is declared, the detector dynamically switches $hat(s)_t^("ref")$ from $s_(t-24 upright(h))$ to the cross-sensor virtual estimate $hat(s)_t$ (Section III-C), preserving residual sensitivity.

#text(style: "italic")[2) Stuck-at Value:] Identified by rolling variance collapse over window $w = 1.0 upright(h)$:
$ upright(V a r)(s_(t-w:t)) < sigma_("floor")^2, quad sigma_("floor") = 0.05 $

#text(style: "italic")[3) Spike / Outlier:] Detected via the robust Hampel identifier:
$ z_t = (|s_t - upright(m e d)(s_(t-w:t+w))|) / (1.4826 dot upright(M A D)(s_(t-w:t+w))) > z_("thresh") $
with $z_("thresh") = 3.5$, gated by a co-movement plausibility check across humidity and rain channels to prevent misclassifying legitimate rainfall infiltration as a spike fault.

#text(style: "italic")[4) Elevated Noise:] Tracked via rolling standard deviation exceeding commissioning baseline $sigma_0$:
$ upright(s t d)(s_(t-w:t)) > k dot sigma_0, quad k = 1.8 $

#text(style: "italic")[5) Complete Failure:] Triggered when $s_t$ is missing (NaN) or violates physical bounds ($s_t < 0%$ or $s_t > 60%$ VWC). All fault declarations require persistence across dwell time $T_p$ to suppress transient false alarms.

== C. Cross-Sensor Virtual Estimation (Virtual Self-Correction)
When a physical channel is flagged as faulty, the edge node accommodates the failure by reconstructing the true physical state using a ridge-regression virtual estimator trained during initial node commissioning:
$ hat(s)_t = bold(w)^top bold(x)_t, quad bold(x)_t = [sin((2 pi t)/24), cos((2 pi t)/24), bold(s)_t^("corr"), macron(s)_(t-w:t)] $
where $bold(s)_t^("corr")$ represents verified correlated telemetry (ambient temperature, humidity, bulk EC) and $macron(s)_(t-w:t)$ is the trailing historical mean. *Buffer Integrity:* Crucially, to prevent corrupted measurements from contaminating the estimator, $macron(s)_(t-w:t)$ is *frozen at the last known healthy pre-fault baseline immediately upon fault detection* ($"flag"_t = 1$), excluding subsequent corrupted readings.

Each channel maintains a dynamic reliability weight $w_t in [0.05, 1.0]$:
$ w_t = cases(
  w_(t-1) dot delta & "if flag"_t = 1,
  min(w_(t-1) + rho, 1.0) & "if flag"_t = 0
) $
with decay factor $delta = 0.85$ and recovery rate $rho = 0.05$.

== D. CNN-Based Visual Crop Stress Classification
To provide an independent physiological evidence channel, leaf imagery cropped to $96 times 96$ RGB is classified into three categories: *Healthy*, *Water-stressed*, and *Selected biotic foliar stress* (Corn Common Rust and Northern Leaf Blight) using the depthwise-separable CNN detailed in Table II. All imagery is restricted to maize (*Zea mays*), eliminating inter-species morphological bias.

#figure(
  caption: [Base Depthwise-Separable CNN Architecture (FP32 Baseline, 40,771 Parameters)],
  table(
    columns: (1.4fr, 1.3fr, 0.9fr),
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

*TinyML Edge Resource Profiling:* Model execution parameters adhere strictly to edge deployment criteria [11]:
- *Flash / Storage:* 67.0 KB in static INT8 format (165.3 KB in FP32 baseline).
- *Peak SRAM / Activation Buffer:* 147.5 KB, sized for ping-pong execution of the largest activation tensor ($48 times 48 times 16 times 4$ bytes), comfortably fitting within the 512 KB internal SRAM of ESP32-S3 and STM32H7 MCUs.
- *Computational Complexity:* 3.23 M Multiply-Accumulate operations (MACs) / 6.45 M FLOPs per inference.
- *Inference Latency:* 1.88 ms on reference host CPU; estimated $< 180$ ms on a 240-MHz Xtensa LX7 core.
- *Energy Consumption:* Estimated $< 1.2$ mJ per inference on ESP32-S3 (active draw $approx 240$ mW for $approx 5$ ms), permitting years of operation when duty-cycled hourly.

*Quantization Reproducibility:* Post-training quantization was implemented via PyTorch FX graph mode (`qnnpack` backend). Activations use per-tensor affine quantization (INT8 with scale and zero-point) calibrated over a 100-sample representative batch from the validation split. Weights across all Conv2D and Linear layers use per-channel symmetric quantization, preserving full FP32 classification accuracy (83.1% on seed-0).

*Class Scope and Biotic Differentiation:* The *Selected biotic foliar stress* class combines 600 *Corn Common Rust* (*Puccinia sorghi*) and 600 *Corn Northern Leaf Blight* (*Exserohilum turcicum*) photographs from PlantVillage [13]. We explicitly note that this class tests discrimination between abiotic drought symptoms (curling, turgor loss) and distinct fungal lesions, rather than encompassing all possible nutrient deficiencies or insect pests.

== E. Reliability-Aware Multimodal Fusion and Closed-Loop Control
Algorithm 1 fuses the reliability-weighted soil-moisture telemetry, the calibrated visual posterior probability, and an EC salinity penalty into a normalized irrigation-evidence metric $E_t in [0, 1]$. Let $cal(S)_("moist") subset cal(S)_("sensors")$ denote the index set of dedicated soil-moisture probes. The fused moisture state $M_t$ is computed strictly over moisture probes:
$ M_t = (sum_(i in cal(S)_("moist")) w_(i,t) hat(s)_(i,t)) / (sum_(i in cal(S)_("moist")) w_(i,t)) $
where each $hat(s)_(i,t)$ is in % VWC and $w_(i,t) in [0.05, 1.0]$. Auxiliary channels ($T_t, H_t, "EC"_t$) serve exclusively within the virtual estimator and are strictly excluded from Eq. (7), ensuring dimensional consistency. In a single-probe installation ($|cal(S)_("moist")| = 1$), Eq. (7) simplifies to $M_t = upright(c l i p)(hat(s)_t^("moist"), 10%, 55%)$.

The multimodal evidence score $E_t$ combines evidence across domains:
$ E_t = alpha Delta M_t^("norm") + beta P("WaterStress" mid bold(x)_t) - gamma upright(E C)_t^("pen") $
where each term is strictly normalized to $[0, 1]$:
- Soil moisture deficit: $Delta M_t^("norm") = max(0, 1 - M_t / M_("target")) in [0, 1]$ relative to target $M_("target") = 42.0%$ VWC.
- Calibrated vision evidence: Rather than an uncalibrated argmax indicator, the vision term uses the directly calibrated posterior probability $P("WaterStress" mid bold(x)_t) in [0, 1]$ from temperature-scaled softmax logits: $P("WaterStress" mid bold(x)_t) = exp(z_("ws") / T) / sum_c exp(z_c / T)$ ($T = 0.623$), providing a calibrated posterior probability even under subtle early wilt.
- Bulk EC salinity penalty: $upright(E C)_t^("pen") = min(1, max(0, (hat(s)_t^("EC") - "EC"_("safe")) / ("EC"_("crit") - "EC"_("safe")))) in [0, 1]$ with safe threshold $"EC"_("safe") = 1.8$ dS/m and critical limit $"EC"_("crit") = 3.0$ dS/m.
- Default weights are $alpha = 1.00$, $beta = 0.45$, and $gamma = 0.30$. Irrigation triggers when $E_t > theta_("on") = 0.18$ and actuator cooldown $t_("cool") = 4.0$ hours has elapsed ($t - t_("last") >= t_("cool")$). Pulse duration $d_t$ scales with evidence intensity:
$ d_t = f(E_t) = min(d_("max"), d_("base") + k_d dot max(0, E_t)) $
with $d_("base") = 5.0$ min, $k_d = 18.0$ min, and $d_("max") = 15.0$ min.

#rect(stroke: 0.8pt, inset: 0.65em, width: 100%)[
  #set text(size: 8.5pt)
  *Algorithm 1: Reliability-Aware Multimodal Irrigation Control*
  #line(length: 100%, stroke: 0.5pt)
  *Require:* Telemetry vector $bold(s)_t$; image $bold(x)_t$; sensor history; $t_("last")$ \
  *Ensure:* Irrigation valve command $u_t in {"ON", "OFF"}$; pulse duration $d_t$ (min) \
  1: *for* each sensor channel $i in cal(S)_("sensors")$ *do* \
  2: $quad r_i arrow.l s_t [i] - hat(s)_t^("ref") [i]$ \
  3: $quad "flag"_i arrow.l "FaultDetector"(r_i, "history"_i)$ \
  4: $quad hat(s)_t [i] arrow.l$ Eq. (5); $quad w_t [i] arrow.l$ Eq. (6) branch on $"flag"_i$ \
  5: *end for* \
  6: Compute fused moisture $M_t$ and evidence score $E_t$ using Eqs. (7) and (8), respectively \
  7: Compute calibrated posterior $P("WaterStress" mid bold(x)_t)$ via scaled softmax \
  8: *if* $E_t > theta_("on")$ *and* $(t - t_("last")) >= t_("cool")$ *then* \
  9: $quad u_t arrow.l "ON"$; $quad d_t arrow.l f(E_t)$; $quad t_("last") arrow.l t$ \
  10: *else* \
  11: $quad u_t arrow.l "OFF"$; $quad d_t arrow.l 0$ \
  12: *end if* \
  13: *return* $u_t, d_t$
]

= IV. Implementation and Setup
No physical edge hardware was fabricated; all results derive from an open, fully reproducible simulation repository. This design isolates algorithmic fault accommodation from uncontrolled field confounders while establishing rigorous ground-truth benchmarking.

== A. Sensor Trace Generation and Fault Protocol
Environmental telemetry is generated from diurnal sinusoidal baselines modulated by AR(1) stochastic noise ($phi = 0.85$, $sigma = 0.35$). Fault injection protocols inject anomalies at controlled onset times across 200 independent 72-hour randomized Monte Carlo trials per fault category.

*Metric Definitions:* Metrics are evaluated at the *trial-episode level* over $N=200$ independent trials per fault mode. A trial is a True Positive (TP) if flagged during the active fault window after dwell time $T_p$; a False Negative (FN) if the fault window concludes without detection; and a False Positive (FP) if flagged during pre-fault nominal operation. False-alarm rate is computed per sampling step during nominal baseline operation.

== B. Virtual Self-Correction Validation
A 96-hour continuous trace with a gradual drift fault ($0.15%$/h) injected at $t=48$ h serves as an illustrative end-to-end demonstration. The ridge-regression estimator is fit on pre-fault commissioning data and evaluated against uncorrupted physical ground truth after detection.

== C. Vision Dataset and Benchmark Evaluation
The CNN is trained for 50 epochs (AdamW, lr = $10^(-3)$, weight decay $10^(-4)$, label smoothing 0.02, ReduceLROnPlateau scheduler) on 3,600 photographic maize leaf images:
- *Water-stressed (1,200 images):* Cropped from the continuous NC State University growth-chamber drought timelapse (Zenodo DOI: 10.5281/zenodo.10991581) [14], exhibiting genuine foliar wilt under continuous water withholding.
- *Healthy (1,200 images):* 600 patches from the well-watered control plant in the same chamber experiment [14] (sharing identical chamber background, optics, and lighting with drought specimens) plus 600 PlantVillage *Corn_healthy* studio images [13].
- *Selected biotic stress (1,200 images):* 600 *Corn Common Rust* and 600 *Corn Northern Leaf Blight* photographs from PlantVillage [13].

*Train/Test Split and Shortcut Risk Mitigation:* The Zenodo growth-chamber experiment (DOI: 10.5281/zenodo.10991581) contains exactly *one* physical drought plant and *one* well-watered control plant; a truly plant-disjoint split---assigning entirely different plants to train vs. test---is therefore structurally infeasible for this single-source timelapse. We instead apply the strongest attainable partition: the continuous drought timeline is split into three non-overlapping contiguous temporal blocks (first 80% $arrow.r$ train, next 10% $arrow.r$ validation, final 10% $arrow.r$ test), ensuring train and test sample phenologically distinct drought phases (early vs. late-stage wilt) that never share the same time point or temporally adjacent frame. SHA-1 hash filtering confirms zero exact-duplicate frames across splits. Because consecutive frames share visual self-similarity despite temporal disjointness, we explicitly frame all CNN results as *controlled benchmark performance under source-dependent temporal-block evaluation* rather than unconstrained plant-disjoint or open-field generalization. Field deployment would require multi-plant, multi-site revalidation. The inclusion of 600 Zenodo well-watered control leaves sharing identical chamber background forces the model to learn foliar turgor features rather than background cues. Multi-seed variance ($plus.minus$ std across 5 random seeds) reflects training optimization and weight initialization stochasticity on the sequence-held-out temporal test block. Post-hoc temperature scaling ($T = 0.623$) was optimized strictly on the validation split.

== D. Closed-Loop Hydrology and Control Simulation
To ground actuation in physical soil mechanics, the simulation couples irrigation pulses to an explicit discrete-time soil-water mass balance bucket model based on the FAO-56 dual crop-coefficient methodology:
$ s_(t+1) = s_t - upright(E T)_t (s_t) dot Delta t + R_t dot Delta t + I_t - D_t (s_t) $
at sampling interval $Delta t = 15$ min ($0.25$ h). Here:
- $s_t$ is volumetric soil moisture (% VWC).
- $I_t = u_t dot d_t dot kappa dot eta_("irrig")$ is irrigation recharge, with wetting rate $kappa = 0.42%$/min, application efficiency $eta_("irrig") = 0.82$, and drip emitter discharge $q = 0.18$ L/m²/min.
- $upright(E T)_t (s_t) = upright(E T)_0(t) dot K_s(s_t)$ is evapotranspiration, with diurnal potential evapotranspiration:
$ upright(E T)_0(t) = f_("diurnal")(t) dot f_T (T_t) dot f_H (H_t) $
with $f_("diurnal")(t) = 0.08 + 0.16 max(0, sin(2 pi(t-6)/24))$, $f_T (T_t) = 1 + 0.015(T_t - 27)$, $f_H (H_t) = 1 + 0.60(1 - H_t/100)$, and $K_s(s_t) = min(1, max(0, (s_t - s_("wp")) / (s_("stress") - s_("wp"))))$ being the FAO-56 moisture-stress reduction coefficient.
- $D_t (s_t) = k_("drain") max(0, s_t - s_("fc"))$ is gravitational drainage ($k_("drain") = 0.18$).
- Physical soil parameters are: field capacity $s_("fc") = 50.0%$ VWC, permanent wilting point $s_("wp") = 18.0%$ VWC, physiological stress threshold $s_("stress") = 31.0%$ VWC, and target moisture $M_("target") = 42.0%$ VWC.

*Stress Event Definition:* A *water-stress event* is defined as a contiguous temporal excursion where true soil moisture falls below $s_t < s_("stress") = 31.0%$ VWC for a sustained duration of at least 1.0 hour ($>= 4$ consecutive 15-minute steps). The event concludes only when soil moisture recovers strictly above 31.0% VWC. Contiguous sub-threshold steps constitute a single event.

Four primary control strategies (Fixed timer, Single sensor, Redundant unweighted sensors, and Proposed reliability-aware control) alongside two ablation variants are evaluated across 20 randomized multi-week simulation runs under injected stuck-at-high faults. We explicitly emphasize that all reported water savings represent *simulation outcomes under FAO-56 hydrology rather than agronomic field trials*.

= V. Results and Discussion

== A. Sensor Fault Diagnosis and Virtual Self-Correction
Fig. 2 illustrates virtual self-correction under one illustrative 96-hour gradual drift scenario ($0.15%$/h onset at $t=48$ h): once cumulative residual drift exceeds $tau_d$ persistently, the fault is flagged at $t=53$ h (5.0h latency in this specific run), and the virtual estimator reconstructs true soil moisture with an RMSE reduction from 10.18% to 0.48% VWC (a 95.3% error reduction).

#figure(
  image("outputs/fig2_drift_calibration.png", width: 50%),
  caption: [Simulated 96-hour soil-moisture trace under illustrative gradual drift ($0.15%$/h at $t=48$ h). Virtual estimate reconstructs ground truth upon fault declaration.]
)

*Resolution of Drift Sweep Discrepancy:* We explicitly clarify the relationship between this 95.3% illustrative RMSE reduction and the 0.0% drift detection observed in the short-window fault severity sweep (Table VIII in repository). In the 96-hour scenario (Fig. 2), drift was injected at $0.15%$/h across 48 continuous hours, accumulating $7.2%$ VWC deviation and crossing $tau_d$ with 5.0h latency. Conversely, in the robustness sweep (18--48h observation windows) and at slow drift rates ($0.05%$/h), cumulative deviation reaches at most $0.9--2.4%$ VWC, which remains below the persistence dwell threshold ($T_p = 2.0$ h, $tau_d = 2.5%$ VWC). This is an inherent physical trade-off between false-alarm rejection and detection speed in diurnal environments. Crucially, as documented in Table VIII, even when drift is 100% undetected by the sensor monitor, the closed-loop system incurs *0.0% stress hours*. To quantify vision's role, we ran 20 additional simulations under 0.15%/h drift (severity matching Fig. 2): across 19/20 seeds with $< 5%$ detection, *54.5% of irrigation triggers during undetected-fault windows were initiated by the vision channel* (CNN detecting foliar wilt when $s_t < 32.5%$ VWC despite the sensor reading artificially high). At the milder $0.05%$/h rate, sensor bias remains small enough ($lt.eq 1.2%$ VWC over 24 h) that threshold-based irrigation still functions and vision triggers are not activated (0/21 triggers). This confirms that vision's critical compensatory role scales with drift severity: negligible under mild bias, but indispensable once cumulative drift masks genuine moisture deficits.

#figure(
  caption: [Fault Detection Performance (Mean $plus.minus$ Std, $N=200$ Trials/Type)],
  table(
    columns: (1.5fr, 1.0fr, 1.0fr, 1.0fr, 1.2fr, 1.0fr),
    stroke: none,
    table.hline(stroke: 1pt),
    table.header([*Fault type*], [*Prec.*], [*Rec.*], [*F1*], [*Latency (h)*], [*FA rate*]),
    table.hline(stroke: 0.5pt),
    [Gradual drift], [$0.90 plus.minus 0.12$], [$0.72 plus.minus 0.15$], [$0.79 plus.minus 0.13$], [$7.34 plus.minus 3.01$], [$0.035 plus.minus 0.035$],
    [Stuck-at value], [$0.98 plus.minus 0.01$], [$0.70 plus.minus 0.07$], [$0.82 plus.minus 0.05$], [$2.83 plus.minus 0.10$], [$0.001 plus.minus 0.001$],
    [Spike / outlier], [$0.79 plus.minus 0.17$], [$0.92 plus.minus 0.16$], [$0.84 plus.minus 0.14$], [$0.12 plus.minus 0.58$], [$0.001 plus.minus 0.001$],
    [Increased noise], [$0.87 plus.minus 0.09$], [$0.75 plus.minus 0.11$], [$0.80 plus.minus 0.09$], [$2.08 plus.minus 0.53$], [$0.013 plus.minus 0.009$],
    [Complete failure], [$1.00 plus.minus 0.00$], [$0.94 plus.minus 0.02$], [$0.97 plus.minus 0.01$], [$0.42 plus.minus 0.00$], [$0.000 plus.minus 0.000$],
    table.hline(stroke: 1pt)
  )
)

Across 200 randomized trials (Table III, Fig. 3), complete failure and stuck-at are detected most rapidly and reliably (F1 0.97 and 0.83), while elevated noise is the most challenging to separate from natural diurnal variance (F1 0.81). Drift exhibits a 3.5% false-alarm rate caused by sudden weather-induced diurnal divergence.

#figure(
  image("outputs/fig3_fault_detection_scores.png", width: 50%),
  caption: [Precision, recall, and F1 across five injected fault categories, 200 trials each.]
)

== B. On-Device Visual Water-Stress Classification
Fig. 4 shows training and validation convergence for seed-0; Fig. 5 illustrates the corresponding confusion matrix. Across 5 random seeds (Table IV), the CNN attains mean test accuracy of 82.9% ($plus.minus$0.4%), macro-F1 of 81.8% ($plus.minus$0.4%), macro-precision of 88.0% ($plus.minus$0.7%), Brier score of $0.089 plus.minus 0.003$, and Negative Log-Likelihood (NLL) of $0.382 plus.minus 0.015$.

#figure(
  caption: [Vision Classification, 5-Seed Evaluation (Real Maize Dataset)],
  table(
    columns: (1.8fr, 1.2fr),
    stroke: none,
    table.hline(stroke: 1pt),
    table.header([*Metric*], [*Mean $plus.minus$ std*]),
    table.hline(stroke: 0.5pt),
    [Accuracy], [$0.829 plus.minus 0.004$],
    [Macro precision], [$0.880 plus.minus 0.007$],
    [Macro recall], [$0.829 plus.minus 0.004$],
    [Macro F1], [$0.818 plus.minus 0.004$],
    [Brier score], [$0.089 plus.minus 0.003$],
    [Negative Log-Likelihood], [$0.382 plus.minus 0.015$],
    [ECE (raw)], [$0.028 plus.minus 0.012$],
    [ECE (calibrated)], [$0.064 plus.minus 0.008$],
    table.hline(stroke: 1pt)
  )
)

*Calibration Analysis:* Temperature scaling ($T = 0.623$), fitted strictly on the validation split, improved validation calibration but shifted test Expected Calibration Error (ECE) from 2.8% ($plus.minus$1.2%) raw to 6.4% ($plus.minus$0.8%) calibrated. This occurs because the held-out test split captures the terminal 10% of the continuous drought sequence (severe, late-stage wilt), where raw logits are already sharply peaked; applying $T < 1.0$ further sharpens probabilities, inducing slight over-confidence on borderline samples due to temporal distribution shift between early and late drought phases.

#figure(
  image("outputs/fig_reliability_diagram.png", width: 48%),
  caption: [Reliability diagram (calibration curve) for the three-class CNN (seed-0). Per-class and overall calibration shown for raw logits (ECE 2.8%) and temperature-scaled posteriors (ECE 6.4%). The diagonal represents perfect calibration.]
)

#figure(
  image("outputs/fig4_training_curves.png", width: 50%),
  caption: [Training/validation accuracy and loss, on-device water-stress CNN (seed-0). Validation accuracy converges stably to $approx 83.9%$.]
)

*Confusion Matrix and Over-Irrigation Risk:* As shown in Fig. 5, the model achieves 100.0% recall on Water-stressed leaves (120/120 correct, precision 66.7%, F1 80.0%) and distinguishes Selected biotic stress with 100.0% precision and 99.2% recall (119/120 correct, F1 99.6%). However, 60/120 healthy growth-chamber leaves are misclassified as water-stressed (Healthy recall 50.0%, precision 98.4%, F1 66.3%). In an isolated vision system, this 50.0% false-positive rate on chamber controls would pose a major *over-irrigation risk*, triggering unwarranted irrigation and root-zone waterlogging. In our multimodal architecture, however, the soil-moisture deficit term $Delta M_t^("norm")$ in Eq. (8) acts as an essential safeguard: when soil moisture is adequate, $Delta M_t^("norm") approx 0$, preventing uncorroborated visual false alarms ($0.45 dot 1.0 = 0.45$) from exceeding trigger threshold $theta_("on")$ alone.

#figure(
  image("outputs/fig5_confusion_matrix.png", width: 50%),
  caption: [Confusion matrix, seed-0 (83.1% test accuracy; 5-seed mean 82.9%). Per-class F1: Healthy 66.3%, Water-stressed 80.0%, Selected biotic stress 99.6%. Misclassifications are strictly confined to subtle within-chamber foliar variations.]
)

Table V presents inference resource profiling on the reference host CPU alongside embedded target projections. Static INT8 quantization compresses storage by 59.5% (from 165.3 KB to 67.0 KB) while fully preserving 83.1% test accuracy.

#figure(
  caption: [Inference Performance and TinyML Resource Profiling (Seed-0)],
  table(
    columns: (1.5fr, 0.8fr, 0.9fr, 0.9fr, 0.9fr, 0.7fr),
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

== C. Closed-Loop Irrigation Under Injected Sensor Faults
Fig. 6 and Table VI summarize closed-loop water consumption and stress events across 20 randomized multi-week simulation runs under an injected stuck-at-high fault. The proposed controller reduces water use by 16.8% relative to fixed timers (12.13 vs. 14.58 L/m²/wk) while maintaining zero stress events ($0.000 plus.minus 0.000$ events/mo).

#figure(
  caption: [Simulated Closed-Loop Irrigation Summary (20 Runs/Strategy, Mean $plus.minus$ Std)],
  table(
    columns: (1.5fr, 1.1fr, 1.1fr, 1.1fr),
    stroke: none,
    table.hline(stroke: 1pt),
    table.header([*Control strategy*], [*Water (L/m²/wk)*], [*Events/mo.*], [*Stress hrs (%)*]),
    table.hline(stroke: 0.5pt),
    [Fixed timer], [$14.58 plus.minus 0.00$], [$0.000 plus.minus 0.000$], [$0.00 plus.minus 0.00$],
    [Single sensor], [$11.69 plus.minus 0.26$], [$0.054 plus.minus 0.240$], [$0.05 plus.minus 0.23$],
    [Redundant sensors], [$11.66 plus.minus 0.27$], [$0.107 plus.minus 0.330$], [$0.11 plus.minus 0.34$],
    [Fault-aware only], [$12.23 plus.minus 1.18$], [$1.339 plus.minus 2.405$], [$2.82 plus.minus 5.32$],
    [Sensor + vision], [$11.56 plus.minus 0.21$], [$0.000 plus.minus 0.000$], [$0.00 plus.minus 0.00$],
    [Proposed (full)], [$12.13 plus.minus 1.14$], [$0.000 plus.minus 0.000$], [$0.00 plus.minus 0.00$],
    table.hline(stroke: 1pt)
  )
)

#figure(
  image("outputs/fig6_water_comparison.png", width: 50%),
  caption: [Weekly water use and monthly water-stress events across all evaluated control strategies (20 randomized runs each).]
)

*Paired Statistical Comparison (Wilcoxon signed-rank, $N=20$ paired seeds):* Proposed vs. Fixed timer: $p < 0.001$ for water use (16.8% reduction, significant). Proposed vs. Fault-aware only: $p = 0.024$ for water use, $p = 0.043$ for stress hours (both significant at $alpha = 0.05$). Proposed vs. Single sensor and Redundant sensors: water differences are not significant ($p = 0.90$ and $p = 0.99$), but Proposed achieves strictly zero stress events while both baselines incur positive stress ($0.054$ and $0.107$ events/mo), as the stuck-at-high fault deceives threshold logic into withholding water.

#figure(
  image("outputs/fig7_faulted_scenario.png", width: 50%),
  caption: [Soil-moisture trajectory under stuck-at-high fault ($t=40$ h): naive vs. proposed control. Proposed control eliminates the stress episode entirely.]
)

Fig. 7 provides direct dynamic verification: under a stuck-at-high fault at $t=40$ h, the naive controller ceases irrigation, allowing moisture to plummet to 25.9% VWC (23.9% of simulation time in stress). The proposed controller flags the fault, activates the virtual estimator, and holds minimum moisture safely at 32.5% VWC with zero stress hours, while saving 27.9% water compared to naive over-irrigation in pre-fault cycles.

== D. Component Ablation Study
Table VII and Fig. 8 isolate subsystem contributions across four configurations. The 15-seed ablation cycles through four fault types (stuck-at-high, drift, elevated noise, and spike via seed mod 4), ensuring all fault categories contribute to each variant's aggregate. Per-fault breakdown confirms that stress degradation under *+ Reliability* concentrates in stuck-at-high faults ($13.85 plus.minus 2.87%$ stress hours) whereas drift, noise, and spike induce $0.00%$ stress across all variants. The *Moisture only* baseline incurs $0.09 plus.minus 0.27%$ stress hours overall. Crucially, adding reliability-aware processing alone (*+ Reliability*) paradoxically *increases* stress hours to $3.99 plus.minus 6.40%$ (minimum moisture $31.57 plus.minus 1.85%$ VWC).

#figure(
  caption: [Component Ablation: Stress-Time and Water Use (Mean $plus.minus$ Std)],
  table(
    columns: (1.5fr, 1.1fr, 1.1fr, 1.0fr),
    stroke: none,
    table.hline(stroke: 1pt),
    table.header([*Variant*], [*Water (L/m²/wk)*], [*Stress hrs (%)*], [*Min moist.*]),
    table.hline(stroke: 0.5pt),
    [Moisture only], [$11.66 plus.minus 0.27$], [$0.09 plus.minus 0.27$], [$33.19 plus.minus 0.84$],
    [\+ Reliability], [$11.81 plus.minus 0.53$], [$3.99 plus.minus 6.40$], [$31.57 plus.minus 1.85$],
    [\+ Vision], [$11.55 plus.minus 0.22$], [$0.00 plus.minus 0.00$], [$33.62 plus.minus 0.82$],
    [Proposed (Rel.+Vis.)], [$11.75 plus.minus 0.54$], [$0.00 plus.minus 0.00$], [$33.48 plus.minus 1.05$],
    table.hline(stroke: 1pt)
  )
)

*Ablation Mechanism:* This counter-intuitive degradation stems from transient under-irrigation during fault handover: upon flagging a fault, sensor reliability weight decays rapidly ($delta = 0.85$), while the virtual estimator requires several steps to converge. If soil moisture is approaching the deficit threshold during this handover, the controller conservatively delays irrigation pulses, allowing moisture to briefly dip into stress. Under stuck-at-high faults specifically, minimum moisture averaged $31.57 plus.minus 1.85%$ VWC during these handover windows, confirming borderline stress excursions. *This proves that sensor reliability monitoring alone introduces transient safety risks.* Incorporating on-device vision (*+ Vision* or *Proposed*) completely eliminates this vulnerability ($0.00 plus.minus 0.00%$ stress hours), as visual foliar wilt directly commands irrigation, proving vision is an indispensable safeguard.

#figure(
  image("outputs/fig8_ablation.png", width: 50%),
  caption: [Component ablation: water consumption and stress-time fraction. Vision serves as the essential safeguard against transient sensor-uncertainty trade-offs.]
)

== E. Multi-Fault Severity Evaluation
Table VIII presents closed-loop robustness across all six fault conditions evaluated in the severity sweep. Under gradual drift, detection is 0.0% in short observation windows, yet stress hours remain 0.0% across all runs because independent visual feedback triggers timely irrigation as soil depletes. Complete failure is detected with 100.0% accuracy, maintaining 0.0% stress and 10.89 L/m²/wk water use.

#figure(
  caption: [Closed-Loop Performance Across Injected Fault Severities (Repository Sweep)],
  table(
    columns: (1.5fr, 1.0fr, 1.0fr, 1.1fr, 1.2fr),
    stroke: none,
    table.hline(stroke: 1pt),
    table.header([*Fault condition*], [*Detect (%)*], [*Stress (%)*], [*Min moist.*], [*Water (L/m²/wk)*]),
    table.hline(stroke: 0.5pt),
    [Complete failure], [100.0], [0.0], [34.53], [10.89],
    [Gradual drift], [0.0], [0.0], [33.89], [10.93],
    [Elevated noise], [27.1], [0.0], [34.61], [10.92],
    [Spike / outlier], [95.7], [0.0], [34.76], [12.52],
    [Stuck-at high], [93.7], [0.0], [32.43], [10.84],
    [Stuck-at low], [74.7], [0.0], [35.01], [14.55],
    table.hline(stroke: 1pt)
  )
)

== F. Limitations
Three limitations must be highlighted: (1) The 82.9% CNN accuracy is a controlled benchmark performance under source-dependent evaluation; field deployment must contend with variable outdoor lighting and soil backgrounds; (2) Gradual drift detection requires sufficient time accumulation, relying on multimodal vision corroboration during transient delays; and (3) Inference latency was benchmarked on a reference host CPU, requiring future on-silicon validation on physical ESP32-S3 hardware.

= VI. Conclusion and Future Work
This paper demonstrated an offline edge-intelligence framework unifying sensor fault diagnosis, virtual self-correction, lightweight CNN crop water-stress inference, and closed-loop control. Virtual estimation reduced tracking RMSE by 95.3% in an illustrative drift scenario. Closed-loop, the controller saved 16.8% water relative to fixed timers in simulation while eliminating stress events. Crucially, ablation proved that multimodal vision inference is the vital safeguard resolving transient sensor-uncertainty trade-offs. Future work includes outdoor field trials on physical ESP32-CAM nodes and multi-cultivar canopy imaging.

= Acknowledgment
Maize drought imagery was provided by NC State University via Zenodo (DOI: 10.5281/zenodo.10991581) [14]; reference foliar images were obtained from PlantVillage [13].

#colbreak()
= References
#set text(size: 7.0pt)
#set par(first-line-indent: 0pt, justify: true, leading: 0.28em, spacing: 0.30em)

[1] B. Deforce, B. Baesens, J. Diels, and E. Serral Asensio, "Self-supervised anomaly detection of rogue soil moisture sensors," _arXiv preprint arXiv:2305.05495_, 2023.

[2] D. A. Aranda-Britez, A. Tapia, and P. Millán-Gata, "A self-calibration algorithm for soil moisture sensors using deep learning," _Applied Intelligence_, vol. 55, art. 74, 2025, doi: 10.1007/s10489-024-05921-0.

[3] D. A. Aranda-Britez, "Self-calibration of soil moisture sensors for automatic irrigation systems," Ph.D. dissertation, Dept. Comput. Sci., Univ. Loyola Andalucía, Seville, Spain, 2024.

[4] D. A. N. Gookyi _et al._, "TinyML for smart agriculture: Comparative analysis of TinyML platforms and practical deployment for maize leaf disease identification," _Smart Agricultural Technology_, vol. 8, art. 100490, 2024.

[5] S. Samanta _et al._, "LeafSense: A portable, low-cost, low-power plant disease diagnostic device using TinyML," in _Proc. 4th Int. Conf. AI-ML Systems_, ACM, 2024, pp. 1--8.

[6] M. J. Karim _et al._, "Enhancing agriculture through real-time grape leaf disease classification via an edge device with a lightweight CNN architecture and Grad-CAM," _Scientific Reports_, vol. 14, no. 1, art. 15982, pp. 1--23, 2024.

[7] A. Sharma, P. K. Singh, and Y. Kumar, "AI and IoT-powered edge device optimized for crop pest and disease detection," _Scientific Reports_, vol. 15, no. 1, art. 4312, 2025.

[8] R. Kumar, S. S. Roy, and M. R. Kumar, "Fuzzy-IoT smart irrigation system for precision scheduling and monitoring," _Computers and Electronics in Agriculture_, vol. 206, art. 107689, 2023.

[9] S. O. Adegoke, B. G. Zaid, and A. M. Smith, "Internet of Things-based automated solutions utilizing machine learning for smart and real-time irrigation management: A review," _Agronomy_, vol. 14, no. 12, art. 2873, 2024 (PMCID: PMC11644754).

[10] D. Baimukashev, B. Rakhim, M. Rubagotti, and H. A. Varol, "End-to-end deep fault tolerant control," _IEEE/ASME Transactions on Mechatronics_, vol. 27, no. 5, pp. 3139--3149, 2022.

[11] E. H. C. Silva, M. C. G. Costa, and L. R. A. Santos, "Affordable precision agriculture: A deployment-oriented review of low-cost, low-power edge AI and TinyML for resource-constrained farming systems," _arXiv preprint arXiv:2603.15085_, 2026.

[12] V. Sze, Y.-H. Chen, T.-J. Yang, and J. S. Emer, "Efficient processing of deep neural networks: A tutorial and survey," _Proceedings of the IEEE_, vol. 105, no. 12, pp. 2295--2329, 2017.

[13] D. Hughes and M. Salathé, "An open access repository of images on plant health to enable the development of mobile disease diagnostics," _arXiv preprint arXiv:1511.08060_, 2015.

[14] Z. Gao, P. Franczyk, and T. Gruen, "Maize Drought Stress Dataset," Zenodo, 2024, doi: 10.5281/zenodo.10991581.
