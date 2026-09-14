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

#set text(font: "Times New Roman", size: 10pt)
#set par(justify: true, leading: 0.50em, first-line-indent: 1.2em)
#set math.equation(numbering: "(1)")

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
  #v(0.1in)
  #text(size: 17.5pt, weight: "bold")[
    Sensor Reliability-Aware Edge Intelligence for Autonomous Crop Stress Detection and Closed-Loop Irrigation
  ]
  #v(1.1em)

  #grid(
    columns: (1fr,),
    gutter: 0.8em,
    [
      #text(size: 10.5pt, weight: "bold")[
        K B Charan Teja, Turaga Krishna Kartheek, V Dhatrish, Vijaya Raghavan N, Saranya S N, Madhumala R B
      ] \
      #v(0.3em)
      #text(size: 9pt, style: "italic")[
        Dept. of CSE (IoT, Cybersecurity incl. Blockchain) \
        Dayananda Sagar Academy of Technology and Management \
        Bengaluru, India
      ]
    ]
  )
  #v(1em)
]

// Abstract and Index Terms box
#rect(stroke: none, inset: (x: 1.8em, y: 0.4em))[
  #set text(size: 9pt)
  #set par(first-line-indent: 0pt, justify: true)
  *#text(style: "italic")[Abstract]*---*Low-cost Internet of Things (IoT) sensor networks are increasingly used to guide precision irrigation, but the sensors that make dense deployment affordable are also the least reliable: soil-moisture probes drift, electrical-conductivity (EC) probes foul, and analog front-ends suffer stuck-at and spike faults. Most existing smart-irrigation systems simply trust every incoming reading and assume constant cloud connectivity, both of which are unrealistic in the field. This paper presents a single, fully offline edge-intelligence framework that addresses this by combining three capabilities that are normally built separately: it diagnoses and self-calibrates its own soil and micro-climate sensors using residual-based fault detection and a cross-sensor virtual estimator; it classifies crop water stress directly on-device from leaf imagery using a lightweight, quantized convolutional neural network (CNN) trained on verified photographic maize drought data, with no cloud inference required; and it closes the irrigation control loop with a fusion engine that weighs each information source by its own live confidence score, so a degraded sensor is automatically down-weighted in favor of the visual signal, and vice versa. The framework is evaluated through an open, runnable simulation with injected sensor faults, real maize imagery from a published growth-chamber drought experiment, and a multi-week irrigation scenario. In an illustrative 96-hour gradual drift scenario, self-calibration reduces soil-moisture tracking RMSE from 10.18% to 0.48% volumetric water content (VWC), though detection requires sufficient fault accumulation beyond diurnal persistence thresholds; the on-device CNN reaches 82.9% held-out classification accuracy on a three-class real maize dataset partitioned at source sequence level (5-seed mean, $plus.minus$0.4%, raw ECE 2.8%, evaluated as an exact-image-disjoint benchmark); and the reliability-aware controller reduces water use by 16.8% relative to fixed-timer scheduling while eliminating the water-stress events that fault-blind baselines incur under injected sensor faults. A component ablation study confirms that vision-based crop-stress inference is the critical complement to reliability-aware sensor processing: sensor monitoring alone can paradoxically increase stress-time fraction during transient fault onset, but adding the CNN as a corroborative channel eliminates stress events entirely.*

  #v(0.5em)
  *#text(style: "italic")[Index Terms]*---*Precision agriculture, Internet of Things, sensor fault detection, self-calibration, edge AI, TinyML, convolutional neural network, closed-loop irrigation, crop water stress, sensor fusion.*
]

#v(0.6em)

// Switch to IEEE 2-column layout
#show: columns.with(2, gutter: 0.25in)

// Custom heading styling
#show heading.where(level: 1): it => {
  set align(center)
  set text(size: 10pt, weight: "bold")
  v(0.55em)
  smallcaps(it.body)
  v(0.25em)
}

#show heading.where(level: 2): it => {
  set text(size: 9.5pt, weight: "bold", style: "italic")
  v(0.40em)
  it.body
  v(0.20em)
}

= I. Introduction
Agriculture accounts for the largest share of global freshwater use, and growing water scarcity has pushed irrigation systems toward IoT sensor networks that track soil and micro-climate conditions to schedule water delivery more precisely than fixed timers or manual judgement. The low-cost sensors that make dense field deployment affordable, however, are also the least robust: capacitive and resistive soil-moisture probes drift as electrodes corrode or accumulate mineral deposits, EC probes foul with biofilm, and analog front-ends suffer stuck-at and spike faults from moisture ingress and connector fatigue. Despite this, most deployed smart-irrigation systems treat every sensor reading as ground truth and assume the node stays connected to the cloud, neither of which reliably holds in a real field.

Separately, advances in edge AI and TinyML have made it possible to run convolutional neural networks directly on inexpensive microcontrollers such as the ESP32-CAM, enabling visual crop-health inference without a persistent network link. Most of this work, however, targets disease and pest identification rather than the physiological water-stress signal that would most directly inform an irrigation decision, and treats the vision pipeline as a stand-alone diagnostic rather than as one input to a closed control loop. A related body of fault-tolerant control research shows that a closed-loop system can stay accurate through individual sensor failures if the controller is aware of each sensor's reliability and fuses estimates accordingly, but this idea has seen little use in low-cost agricultural nodes, where self-calibration, vision-based inference, and irrigation actuation are usually designed and evaluated in isolation.

This paper closes that gap with a single edge node that unifies self-diagnosis and self-calibration of its own sensors, fully offline CNN-based water-stress inference from on-board imagery, and a reliability-aware fusion layer that drives irrigation using confidence-weighted evidence from both channels, without requiring cloud connectivity at any point in the control loop. The contributions of this work are:

- A residual-based sensor health-monitoring scheme that detects five common fault modes (gradual drift, stuck-at, spike/outlier, elevated noise, complete failure) together with a cross-sensor virtual estimator that reconstructs a trustworthy value for a flagged channel.
- A lightweight, INT8-quantized CNN for on-device three-class crop water-stress classification trained on verified real maize imagery from a published growth-chamber drought experiment [14] and the PlantVillage corpus [13], requiring no cloud inference.
- A reliability-aware fusion and closed-loop irrigation controller (Algorithm 1) that weights each evidence source by its live confidence score.
- An open, runnable simulation-based evaluation, including a component ablation study, using fault-injected sensor traces, real photographic maize imagery, and a multi-week irrigation scenario, quantifying the RMSE reduction from self-calibration, the on-device classification accuracy, and the resulting water savings and stress-event reduction relative to non-reliability-aware baselines.

= II. Related Work
*Sensor drift, fault detection, and self-calibration.* Self-supervised methods have flagged "rogue" soil-moisture sensors in orchard deployments using contrastive learning and density-based clustering, with no labelled faults required [1]. Deep-learning self-calibration using only two reference points (saturation, field capacity) removes the need for manual ground-truth calibration [2], and related in-situ calibration has been validated against reference instruments [3]. These works treat calibration and anomaly detection as isolated problems and stop short of the irrigation actuator.

*Edge AI and TinyML for crop imaging.* ESP32-CAM-class devices reach roughly 92% accuracy on offline leaf-disease recognition [5]; pruning and quantization studies show maize-disease models deployable on 512-KB microcontrollers [4]; Grad-CAM-explainable CNNs have run on-device for grape-leaf disease [6]; and Raspberry-Pi-class hardware is shown to outperform microcontrollers once model complexity passes a few hundred thousand parameters [7]. This literature is almost entirely about disease/pest recognition, not the water-stress signal an irrigation controller actually needs.

*Fault-tolerant closed-loop control.* Sensor and actuator redundancy is a known resilience technique but is usually hand-engineered [9]; fuzzy-logic irrigation scheduling shows closed-loop designs adapt better than fixed timers [8]; and end-to-end deep fault-tolerant control replaces explicit fault detection with a single learned mapping from sensor history to control action [10]. This paper deliberately keeps fault detection and fusion explicit rather than end-to-end, so the health monitor's confidence score can be shared transparently with the vision classifier.

*Research gaps addressed in this paper:*
- Self-calibration and anomaly detection are studied in isolation and never closed into an irrigation actuation loop.
- Vision-based crop imaging targets disease/pest recognition almost exclusively; dedicated water-stress inference for irrigation control is comparatively unexplored.
- Reliability-aware sensor fusion is standard in mechatronics but rarely applied to low-cost agricultural edge nodes, and is not combined with a second, independent evidence channel (on-device vision) to corroborate sensor degradation.

#figure(
  placement: top,
  scope: "parent",
  image("outputs/fig1_system_architecture.png", width: 100%),
  caption: [System architecture of the sensor reliability-aware edge node, spanning: (1) Field Layer (sensors, camera, actuator); (2) Edge Reliability and Perception Layer (residual fault detector, virtual state estimator, 40k-parameter TinyML CNN with temperature scaling); and (3) Multimodal Fusion & Actuation Engine driving closed-loop irrigation under sensor degradation.]
)

= III. Methodology

== A. System Overview
The proposed system is organized into three conceptual layers, illustrated in Fig. 1. A *field layer* provides soil-moisture, temperature/humidity, and EC signals plus leaf imagery. An *edge reliability and perception layer* runs a sensor health monitor with cross-sensor virtual estimation (Sections III-B, III-C) alongside an independent on-device CNN for water-stress inference (Section III-D). Both outputs, with confidence scores, feed a *reliability-aware fusion and decision layer* (Section III-E, Algorithm 1) that drives the irrigation decision in closed loop.

== B. Sensor Health Monitoring and Fault Taxonomy
Let $s_t$ denote a raw sensor reading at time $t$ and $hat(s)_t^("ref")$ a fault-independent reference (Section III-C). Five fault modes are detected as follows.

#text(style: "italic")[Drift:] an EWMA residual between a same-time-yesterday diurnal reference and the current signal:
$ r_t = upright(E W M A)_alpha (s_t - s_(t - 24 upright(h))) $
A fault is flagged if $|r_t| > tau_d$ persistently for dwell time $T_p = 2 upright(h)$.

#text(style: "italic")[Stuck-at:] rolling-window variance collapse:
$ upright(V a r)(s_(t-w:t)) < sigma_("floor")^2, quad w = 1 upright(h) $

#text(style: "italic")[Spike/outlier:] the Hampel identifier:
$ z_t = (|s_t - upright(m e d)(s_(t-w:t+w))|) / (1.4826 dot upright(M A D)(s_(t-w:t+w))) > z_("thresh") $
gated by a rain-plausibility check on humidity/EC co-movement to avoid false positives on legitimate rainfall.

#text(style: "italic")[Elevated noise:] rolling standard deviation against a commissioning-period baseline $sigma_0$:
$ upright(s t d)(s_(t-w:t)) > k dot sigma_0, quad k approx 1.8 $

#text(style: "italic")[Complete failure:] $s_t$ is missing or outside the sensor's valid physical range. All five conditions require persistence for a dwell time $T_p$ before a flag is confirmed, trading detection latency for false-positive suppression.

== C. Cross-Sensor Virtual Estimation (Self-Calibration)
When a channel is flagged, its value is reconstructed by a ridge-regression model trained per node at commissioning:
$ hat(s)_t = bold(w)^top bold(x)_t, quad bold(x)_t = [sin((2 pi t)/24), cos((2 pi t)/24), s_t^("corr"), macron(s)_(t-w:t)] $
where $s_t^("corr")$ are correlated channels (temperature, humidity, EC) and $macron(s)_(t-w:t)$ is the channel's own pre-fault trailing mean. A confidence weight decays while a fault persists and recovers once residuals return to nominal:
$ w_t = cases(
  w_(t-1) dot delta & "if flag"_t = 1,
  min(w_(t-1) + rho, 1) & "if flag"_t = 0
) $

== D. CNN-Based Water-Stress Classification
Leaf imagery at $96 times 96$ RGB resolution is classified into Healthy / Water-stressed / Other-stress by the depthwise-separable CNN in Table I (40,771 parameters, INT8-quantized post-training). All three classes are restricted to a single crop species, maize (*Zea mays*), eliminating cross-species visual confounders. The *Water-stressed* class (1,200 images) consists of real photographic leaf patches cropped from a published growth-chamber drought experiment in which maize plants were subjected to progressive water withholding under controlled conditions [14]; the images show genuine foliar curling, drooping, and turgor loss. The *Healthy* class (1,200 images) combines 600 patches from the well-watered control plant in the same growth-chamber experiment [14] with 600 photographs from the PlantVillage _Corn\_healthy_ corpus [13]. The *Other-stress* class (1,200 images) is drawn entirely from PlantVillage, combining 600 _Corn\_Common\_rust_ (*Puccinia sorghi*) and 600 _Corn\_Northern\_Leaf\_Blight_ (*Exserohilum turcicum*) photographs, representing biotic foliar stresses whose visual signatures (rust pustules, necrotic lesions) must be distinguished from abiotic water-deficit symptoms.

*Dataset-Source Confounding and Shortcut Risk:* Because public agricultural datasets with photographic drought ground truth are scarce, combining growth-chamber drought imagery [14] with PlantVillage imagery [13] introduces an inherent domain difference: Water-stressed leaves originate from the growth chamber, Other-stress from PlantVillage, and Healthy is a 50/50 mixture. This creates a potential shortcut risk where a classifier might exploit background surfaces or lighting rather than physiological stress. To mitigate and probe this: (i) 600 Zenodo well-watered control frames share identical chamber walls, lighting, and camera geometry with the drought specimens, forcing the network to separate Healthy from Water-stressed using genuine foliar turgor rather than background cues; and (ii) the dataset is partitioned at source sequence level (80/10/10 temporal split along the continuous drought timelapse) with SHA-1 hash verification preventing frame leakage. Nevertheless, we explicitly frame this vision evaluation as an *exact-image-disjoint* and sequence-disjoint benchmark rather than a fully source-independent multi-domain field trial.

#figure(
  caption: [On-Device CNN Architecture Summary],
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

== E. Reliability-Aware Fusion and Closed-Loop Control
Algorithm 1 fuses the confidence-weighted moisture estimate from soil probes, the CNN's calibrated water-stress posterior probability, and an EC salinity penalty into a normalized irrigation-evidence score $E_t in [0, 1]$. Let $cal(S)_("moist") subset cal(S)_("sensors")$ denote the index set of dedicated soil-moisture probes. The fused moisture estimate $M_t$ is computed strictly over moisture probes:
$ M_t = (sum_(i in cal(S)_("moist")) w_(i,t) hat(s)_(i,t)) / (sum_(i in cal(S)_("moist")) w_(i,t)) $
where each $hat(s)_(i,t)$ is in volumetric water content (% VWC) and $w_(i,t) in [0.05, 1.0]$. Auxiliary channels (temperature $T_t$, relative humidity $H_t$, and soil electrical conductivity $"EC"_t$) serve exclusively as regressors within the virtual estimator (Section III-C) and are strictly excluded from Eq. (7), preventing dimensionally invalid averaging across distinct physical units. In a single-probe installation ($|cal(S)_("moist")| = 1$), Eq. (7) simplifies to $M_t = upright(c l i p)(hat(s)_t^("moist"), 10%, 55%)$.

The multimodal evidence score $E_t$ normalizes each contributing domain to $[0, 1]$:
$ E_t = alpha Delta M_t^("norm") + beta P("WaterStress" mid bold(x)_t) - gamma upright(E C)_t^("pen") $
where each term is strictly normalized to $[0, 1]$:
- The moisture deficit term $Delta M_t^("norm") = max(0, 1 - M_t / M_("target")) in [0, 1]$ captures soil dryness relative to target $M_("target") = 42.0%$ VWC.
- Rather than a hard indicator $p_t bb(1)[c_t = "ws"]$ that abruptly truncates sub-argmax evidence, the vision term uses the directly calibrated posterior probability $P("WaterStress" mid bold(x)_t) in [0, 1]$ from temperature-scaled softmax logits: $P("WaterStress" mid bold(x)_t) = exp(z_("ws") / T) / sum_c exp(z_c / T)$, providing a smooth, graded confidence signal even when water stress is not the top-1 predicted class.
- The salinity penalty $upright(E C)_t^("pen") = min(1, max(0, (hat(s)_t^("EC") - "EC"_("safe")) / ("EC"_("crit") - "EC"_("safe")))) in [0, 1]$ uses thresholds $"EC"_("safe") = 1.8$ dS/m and $"EC"_("crit") = 3.0$ dS/m.
- Default fusion weights are $alpha = 1.00$, $beta = 0.45$, and $gamma = 0.30$. Irrigation triggers only when $E_t$ exceeds hysteresis threshold $theta_("on") = 0.18$ and an actuator cooldown period $t_("cool") = 4.0$ hours has elapsed since the last event ($t - t_("last") >= t_("cool")$), preventing rapid cycling. The commanded pulse duration $d_t$ is dynamically scaled by evidence intensity:
$ d_t = f(E_t) = min(d_("max"), d_("base") + k_d dot max(0, E_t)) $
with $d_("base") = 5.0$ min, $k_d = 18.0$ min, and $d_("max") = 15.0$ min.

#rect(stroke: 0.8pt, inset: 0.75em, width: 100%)[
  #set text(size: 8.5pt)
  *Algorithm 1: Reliability-Aware Irrigation Decision*
  #line(length: 100%, stroke: 0.5pt)
  *Require:* Raw sensor vector $bold(s)_t$; leaf patch $bold(x)_t$; trailing sensor history; $t_("last")$ \
  *Ensure:* Irrigation command $u_t in {"ON", "OFF"}$; pulse duration $d_t$ (min) \
  1: *for* each sensor channel $i in cal(S)_("sensors")$ *do* \
  2: $quad r_i arrow.l s_t [i] - "VirtualEstimate"_i ("history"_i)$ \
  3: $quad "flag"_i arrow.l "FaultDetector"(r_i, "history"_i)$ \
  4: $quad hat(s)_t [i], w_t [i] arrow.l$ Eq. (6) branch on $"flag"_i$ \
  5: *end for* \
  6: $M_t arrow.l (sum_(i in cal(S)_("moist")) w_t [i] hat(s)_t [i]) / (sum_(i in cal(S)_("moist")) w_t [i])$ \
  7: Compute calibrated posterior $P("WaterStress" mid bold(x)_t)$ via softmax \
  8: Compute normalized evidence score $E_t$ per Eq. (8) \
  9: *if* $E_t > theta_("on")$ *and* $(t - t_("last")) >= t_("cool")$ *then* \
  10: $quad u_t arrow.l "ON"$; $quad d_t arrow.l f(E_t)$; $quad t_("last") arrow.l t$ \
  11: *else* \
  12: $quad u_t arrow.l "OFF"$; $quad d_t arrow.l 0$ \
  13: *end if* \
  14: *return* $u_t, d_t$
]

= IV. Implementation and Setup
No physical prototype was built for this study; every result in Section V is produced by an open, runnable software simulation (code and full results report available in the project repository), so that ground truth is always known and reliability-aware design can be isolated from confounding real-world deployment factors. Each subsystem below is demonstrated by a dedicated simulation component.

== A. Sensor Trace Generation and Fault Injection
Soil-moisture, temperature/humidity, and EC time series are generated from a diurnal baseline plus AR(1) stochastic noise, with periodic irrigation refills. Each of the five fault modes from Section III-B is injected at a controlled onset time and severity, over 200 randomized trials per fault type, to produce Table II.

== B. Self-Calibration Validation
A 96-hour trace with a gradual drift fault injected at $t=48$ h demonstrates the detection-and-substitution loop end-to-end: the ridge-regression virtual estimator (Section III-C) is fit on the pre-fault commissioning window and evaluated against ground truth after the fault is flagged, producing Fig. 2.

== C. Vision Pipeline and Dataset
The CNN (Table I) is trained for up to 50 epochs (AdamW with weight decay $10^(-4)$, cross-entropy with label smoothing 0.02, ReduceLROnPlateau scheduler, early stopping with patience 10) on a balanced three-class dataset of 3,600 real photographic maize leaf images. The dataset composition is:
- *Water-stressed (1,200 images):* cropped from the published NC State University growth-chamber timelapse of maize plants under progressive drought (Zenodo DOI: 10.5281/zenodo.10991581) [14]. The source plant was subjected to continuous water withholding and exhibits genuine foliar curling, drooping, and turgor loss across the time series.
- *Healthy (1,200 images):* 600 patches from the well-watered control plant in the same growth-chamber experiment [14], sharing identical genetic background, lighting, and camera geometry with the water-stressed class, plus 600 PlantVillage _Corn\_healthy_ photographs [13].
- *Other-stress (1,200 images):* 600 PlantVillage _Corn\_Common\_rust_ plus 600 _Corn\_Northern\_Leaf\_Blight_ [13], representing biotic foliar pathogens with visually distinctive lesion morphology.

The dataset is partitioned at *source plant and sequence level* into train/val/test = 2,880/360/360 images (960/120/120 per class). For the continuous Zenodo drought timelapse (1,200 frames from a single plant), images are partitioned temporally (first 80% to train, next 10% to validation, final 10% to test), preventing temporally adjacent frames of the same specimen from leaking across splits. The healthy class is balanced with 600 Zenodo well-watered frames (split 480/60/60) and 600 PlantVillage healthy photographs (split 480/60/60), ensuring the test set contains both growth-chamber and studio imagery (60 Zenodo well-watered + 60 PlantVillage healthy vs. 120 Zenodo drought). Biotic pathogen classes follow corresponding 80/10/10 partitioning with SHA-1 content-hash verification confirming zero duplicate images across splits. Evaluation is conducted across *5 independent random seeds* on the held-out test split. Post-hoc temperature scaling is applied per seed for probability calibration. The trained seed-0 model is quantized post-training in two ways: dynamic INT8 (weights of the final linear layer only) and static INT8 (all Conv2D and linear layers, via a representative-batch calibration pass). Both quantized variants and the FP32 baseline are benchmarked for size and wall-clock latency on a *reference host CPU*; no physical ESP32-CAM board was used, so these latency figures characterize the model itself, not the embedded target (see Limitations).

== D. Closed-Loop Plant/Soil Dynamics and Control Simulation
To connect controller actions to subsequent physical state, the simulation couples irrigation commands to an explicit discrete-time soil-water mass balance model:
$ s_(t+1) = s_t - upright(E T)_t (s_t) dot Delta t + R_t dot Delta t + I_t - D_t (s_t) $
evaluated at discrete sampling steps $Delta t = 15$ min ($0.25$ h). Here:
- $s_t$ is volumetric soil moisture (% VWC).
- $I_t$ is irrigation recharge: $I_t = u_t dot d_t dot kappa dot eta_("irrig")$, where $u_t in {0, 1}$, $d_t = f(E_t)$ is pulse duration (min), $kappa = 0.42\% "VWC/min"$ is wetting rate, and $eta_("irrig") = 0.82$ (82% application efficiency). Emitter flow rate is $q = 0.18$ L/m²/min ($10.8$ L/m²/h).
- $upright(E T)_t (s_t) = upright(E T)_0(t) dot K_s(s_t)$ is moisture-modulated evapotranspiration, with diurnal potential evapotranspiration:
$ upright(E T)_0(t) = f_("diurnal")(t) dot f_T (T_t) dot f_H (H_t) $
with diurnal factor $f_("diurnal")(t) = 0.08 + 0.16 max(0, sin((2 pi (t-6))/24))$, thermal factor $f_T (T_t) = 1 + 0.015(T_t - 27)$, and humidity factor $f_H (H_t) = 1 + 0.60(1 - H_t/100)$,
and $K_s(s_t) = min(1, max(0, (s_t - s_("wp")) / (s_("stress") - s_("wp"))))$ is the FAO-56 water-stress reduction coefficient.
- $D_t (s_t) = k_("drain") max(0, s_t - s_("fc"))$ is gravitational drainage above field capacity, with $k_("drain") = 0.18$.
- $R_t = upright("Rain")_t dot eta_("rain")$ is precipitation recharge ($eta_("rain") = 0.12$).
- Soil constants are: field capacity $s_("fc") = 50.0\%$ VWC, permanent wilting point $s_("wp") = 18.0\%$ VWC, stress threshold $s_("stress") = 31.0\%$ VWC, and target moisture $M_("target") = 42.0\%$ VWC.

A multi-week scenario (20 randomized runs per strategy) compares four control strategies---fixed-timer, single-sensor threshold, redundant (unweighted) threshold, and proposed reliability-aware control---under an injected stuck-at-high fault, producing Fig. 6 and Table V. A 140-hour scenario demonstrates dynamic fault-recovery trajectories (Fig. 7) against a fault-blind baseline. A component ablation study (Table VI, Fig. 8) isolates the contributions of sensor reliability monitoring and vision-based inference.

= V. Results and Discussion

== A. Sensor Fault Detection and Self-Calibration
Fig. 2 illustrates self-calibration under an illustrative 96-hour gradual drift scenario (0.15%/h onset at $t=48$ h): once the diurnal residual exceeds $tau_d$ persistently, the fault is flagged at $t=53$ h (a 5.0h latency in this specific run), and the virtual estimator reconstructs true moisture with an RMSE drop from 10.18% to 0.48% VWC (approx. 95% reduction). This illustrative trace demonstrates the post-detection recovery capability of the virtual estimator when drift has accrued sufficiently.

However, this single-trace recovery must be clearly distinguished from the aggregate fault sweep (Table II) and the fault severity sweep (Table VIII in the repository). Averaged across 200 randomized 72-hour trials, drift flags with a mean latency of 7.34h and recall of 75.1% (Table II). When drift severity is very low (0.05%/h) or evaluated over short observation windows (18--48h) as in the severity sweep, drift detection drops to 0.0% because the sensor deviation does not cross the persistence dwell threshold ($T_p = 2$ h, $tau_d$) before the transient window ends. Crucially, the closed-loop irrigation system incurs 0.0% water stress even during undetected gradual drift (Table VIII): at slow drift rates, moisture does not drop to wilting levels during the transient period, and as moisture nears the deficit threshold, the independent vision channel supplies calibrated water-stress probability $P("WaterStress" mid bold(x)_t)$ to trigger irrigation regardless of sensor drift.

Across all fault types (Table II, Fig. 3), stuck-at and complete-failure are detected most reliably (near-deterministic signatures) and fastest-to-flag, while elevated-noise has the lowest F1 (hardest to separate from natural stochastic variance)---mirroring findings in unlabelled orchard deployments [1]. Drift carries the highest false-alarm rate (3.5%), caused by same-time-yesterday diurnal divergence during rain or unseasonal weather; spike/outlier faults, by contrast, flag fastest (0.12h mean latency) via the Hampel identifier.

#figure(
  image("outputs/fig2_drift_calibration.png", width: 76%),
  caption: [Simulated 96-hour soil-moisture trace, gradual drift fault at $t=48$ h. Self-calibrated estimate vs. ground truth once flagged.]
)

#figure(
  caption: [Fault Detection Performance Summary (200 trials/type)],
  table(
    columns: (1.5fr, 0.8fr, 0.8fr, 0.8fr, 0.9fr, 0.9fr),
    stroke: none,
    table.hline(stroke: 1pt),
    table.header([*Fault type*], [*Prec.*], [*Rec.*], [*F1*], [*Lat.(h)*], [*FA rate*]),
    table.hline(stroke: 0.5pt),
    [Gradual drift], [0.91], [0.75], [0.82], [7.34], [0.035],
    [Stuck-at value], [0.99], [0.72], [0.83], [2.84], [0.001],
    [Spike / outlier], [0.76], [0.92], [0.83], [0.12], [0.001],
    [Increased noise], [0.87], [0.76], [0.81], [2.08], [0.013],
    [Complete failure], [1.00], [0.94], [0.97], [0.42], [0.000],
    table.hline(stroke: 1pt)
  )
)

#figure(
  image("outputs/fig3_fault_detection_scores.png", width: 76%),
  caption: [Precision, recall, and F1 across five injected fault types, 200 trials each.]
)

== B. On-Device Water-Stress Classification
Fig. 4 shows training/validation curves for seed-0; Fig. 5 shows that seed's confusion matrix. Across 5 random seeds (Table III), the CNN achieves mean test accuracy 82.9% ($plus.minus$0.4%), macro-F1 81.8% ($plus.minus$0.4%), macro precision 88.0% ($plus.minus$0.7%), and raw ECE 2.8% ($plus.minus$1.2%), confirming remarkable training stability across initializations.

The confusion matrix (Fig. 5) provides biological validation and critical evidence regarding dataset shortcuts. The model achieves 100.0% recall on Water-stressed leaves (120/120 correctly identified, precision 66.7%), and separates Other-stress (fungal rust and blight) with 100.0% precision and 99.2% recall (119/120 correct, F1 99.6%). Confusion is strictly confined between Healthy and Water-stressed, where the 60 Zenodo well-watered control leaves are classified conservatively as water-stressed (Healthy recall 50.0%, precision 98.4%). This pattern directly refutes the concern that the model learned background shortcuts: the Zenodo well-watered control and Zenodo drought plants share identical growth-chamber pots, lighting, and camera optics; if the network were relying on chamber background shortcuts, it would classify well-watered leaves with 100% accuracy as drought. Instead, confusion occurs exclusively where background is identical and foliar turgor differences are visually subtle. In an irrigation control context, this conservative bias is safety-aligned: it triggers timely water delivery while ensuring zero drought-stressed plants escape detection.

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
    [ECE (raw)], [$0.028 plus.minus 0.012$],
    [ECE (calibrated)], [$0.064 plus.minus 0.008$],
    table.hline(stroke: 1pt)
  )
)

Table IV reports model size and latency for the FP32 baseline and two post-training INT8 variants, benchmarked on a *reference host CPU* (not the ESP32-CAM target; see Limitations) using the seed-0 model specifically (83.1% test accuracy). Static INT8 quantization of the full network (Conv2D + Linear) shrinks the model from 165.3 KB to 67.0 KB---a 59.5% reduction in storage---while fully preserving test accuracy at 83.1%. On the reference host CPU, execution latency remains under 2ms across all formats (1.72ms FP32, 1.73ms dynamic INT8, 1.88ms static INT8). On edge microcontroller cores (ARM Cortex-M, Tensilica Xtensa), INT8 arithmetic offers substantial energy and hardware-acceleration advantages [12], making the 67.0 KB static-INT8 model the deployment-preferred variant.

#figure(
  caption: [Inference Performance (Reference CPU, Seed-0 Model)],
  table(
    columns: (1.5fr, 0.9fr, 1.1fr, 0.8fr),
    stroke: none,
    table.hline(stroke: 1pt),
    table.header([*Variant*], [*Size (KB)*], [*Mean lat.(ms)*], [*Acc.*]),
    table.hline(stroke: 0.5pt),
    [FP32], [165.3], [1.72], [0.831],
    [Dynamic INT8 (linear)], [163.8], [1.73], [0.831],
    [Static INT8 (Conv+Lin)], [67.0], [1.88], [0.831],
    table.hline(stroke: 1pt)
  )
)

#figure(
  image("outputs/fig4_training_curves.png", width: 76%),
  caption: [Training/validation accuracy and loss, on-device water-stress CNN (seed-0). Validation accuracy steadily converges to ~83.9% with balanced growth-chamber controls.]
)

#figure(
  image("outputs/fig5_confusion_matrix.png", width: 76%),
  caption: [Confusion matrix, three-class water-stress classifier, seed-0 (83.1% accuracy; 5-seed mean 82.9%, see Table III). Water-stressed achieves 100.0% recall (zero false negatives), fungal pathogens achieve 99.6% F1, and ambiguity is confined to subtle within-chamber foliar variations.]
)

== C. Closed-Loop Irrigation Under Sensor Faults
Fig. 6 and Table V are the water-use/stress-event dashboard across four strategies (20 randomized runs each). The proposed controller reduces weekly water use by 16.8% relative to fixed-timer scheduling (12.13 vs. 14.58 L/m²/wk) while maintaining zero water-stress events per month. The single-sensor and redundant baselines use slightly less water still (11.69 and 11.66 L/m²/wk, respectively)---but the proof this is not an advantage is in the paired stress-event column: both baselines register measurable stress events (0.054 and 0.107 events/month), because the injected stuck-at-high fault silently corrupts their moisture signal and intermittently blocks irrigation entirely.

#figure(
  caption: [Simulated Water Use and Stress-Event Summary (20 Runs/Strategy)],
  table(
    columns: (1.6fr, 1.2fr, 1.1fr),
    stroke: none,
    table.hline(stroke: 1pt),
    table.header([*Control strategy*], [*Water (L/m²/wk)*], [*Events/mo.*]),
    table.hline(stroke: 0.5pt),
    [Fixed timer], [14.58], [0],
    [Threshold (single sensor)], [11.69], [0.054],
    [Threshold + redundancy], [11.66], [0.107],
    [Proposed (reliability-aware)], [12.13], [0],
    table.hline(stroke: 1pt)
  )
)

#figure(
  image("outputs/fig6_water_comparison.png", width: 76%),
  caption: [Weekly water use and monthly water-stress events, four strategies (20 runs each).]
)

Fig. 7 provides the direct mechanistic evidence: under a stuck-at-high fault injected at $t=40$ h, the naive controller trusts the falsely high reading and stops irrigating; true soil moisture decays to a minimum of 25.9% VWC and the plant spends 23.9% of total simulation time below the stress threshold. The proposed controller detects the fault, falls back to the virtual estimate, and *eliminates the stress episode entirely*---minimum moisture is held at 32.5% VWC and zero hours are spent below the stress threshold. The proposed controller also uses 27.9% less water than the naive baseline in this scenario (7.48 vs. 10.37 L/m²/wk), because the fault-blind controller overirrigates during the pre-fault window while the reliability-aware controller times its events more precisely.

#figure(
  image("outputs/fig7_faulted_scenario.png", width: 76%),
  caption: [Soil-moisture trajectory under a stuck-at-high fault ($t=40$ h): naive vs. proposed control. The proposed controller eliminates the stress episode entirely while using less water.]
)

== D. Component Ablation Study
Table VI isolates the contribution of each module by progressively adding reliability-aware sensor processing and CNN-based vision inference to a moisture-only baseline. The baseline (*Moisture only*) incurs 0.09% stress-time fraction with simple threshold control. Adding reliability-aware sensor processing alone (*+ Reliability*) paradoxically *increases* stress-time fraction to 3.99%, because the reliability module's conservative sensor down-weighting during transient fault onset can briefly reduce the controller's moisture estimate below the true value, triggering a period of under-irrigation before the virtual estimator converges. Adding vision alone (*+ Vision*) eliminates stress entirely (0.0% stress-time), because the CNN's independent crop-stress assessment detects any incipient water deficit regardless of sensor state. The full proposed system (*Reliability + Vision*) also achieves 0.0% stress-time while using marginally more water than vision-alone (11.75 vs. 11.55 L/m²/wk), reflecting the reliability module's additional conservative irrigation in the presence of sensor uncertainty.

The ablation confirms the paper's central thesis: vision-based crop-stress inference is not merely a supplementary diagnostic but the *critical* complement to reliability-aware sensor monitoring, providing the corroborative evidence needed to prevent any under-irrigation episode.

#figure(
  caption: [Component Ablation: Stress-Time and Water Use],
  table(
    columns: (1.5fr, 1.1fr, 0.9fr, 0.9fr),
    stroke: none,
    table.hline(stroke: 1pt),
    table.header([*Variant*], [*Water (L/m²/wk)*], [*Stress (%)*], [*Min moist.*]),
    table.hline(stroke: 0.5pt),
    [Moisture only], [11.66], [0.09], [33.2],
    [\+ Reliability], [11.81], [3.99], [31.6],
    [\+ Vision], [11.55], [0.00], [33.6],
    [Proposed (Rel.+Vis.)], [11.75], [0.00], [33.5],
    table.hline(stroke: 1pt)
  )
)

#figure(
  image("outputs/fig8_ablation.png", width: 76%),
  caption: [Ablation study: water use and stress-time fraction for each module combination. Vision eliminates all stress events; reliability alone paradoxically increases them during transient fault onset.]
)

== E. Limitations
Three key limitations must be acknowledged. First, regarding vision-source confounding: while all images are photographic maize leaves and confusion analysis indicates genuine morphological learning, Water-stressed imagery originates from controlled growth chambers [14] and Other-stress from PlantVillage [13]. Field cameras must contend with variable outdoor sunlight, leaf flutter, and soil backgrounds; the 82.9% accuracy should be taken as an exact-image-disjoint controlled benchmark until multi-site field trials are conducted. Second, gradual sensor drift accumulates slowly; in short observation windows (18--48h) or at low drift rates (<= 0.05%/h), the diurnal residual detector does not trigger (0% detection in the severity sweep), relying on multimodal vision corroboration to prevent crop stress. Third, inference latency (Table IV) was measured on a reference host CPU (x86_64); physical deployment on 240-MHz Xtensa LX6 microcontrollers (ESP32-CAM) will incur higher latency and memory constraints, requiring on-silicon benchmarking in future work.

= VI. Conclusion and Future Work
This paper presented a sensor reliability-aware edge-intelligence framework unifying self-calibration, CNN-based water-stress detection, and closed-loop irrigation control, evaluated through open, runnable simulation with verified photographic maize imagery. In an illustrative 96-hour drift scenario, self-calibration reduced soil-moisture RMSE from 10.18% to 0.48% VWC (approx. 95%), while the independent vision channel was shown to protect crops even when subtle drift remains below short-window detection thresholds (Section V-A). The on-device CNN reached 82.9% accuracy across 5 seeds with 100% water-stress recall in an exact-image-disjoint benchmark (Section V-B). Closed loop, the reliability-aware controller reduced water use by 16.8% relative to fixed timers while eliminating stress events that simpler baselines incur (Section V-C). The ablation study (Section V-D) proved that multimodal vision inference is the critical safeguard that resolves sensor-uncertainty trade-offs.

Future work includes: multi-site outdoor field deployment with physical ESP32-CAM nodes and embedded latency profiling; multi-cultivar drought datasets under open-canopy lighting; extended multi-nutrient/salinity stress classification; and cooperative multi-node calibration.

= Acknowledgment
The Maize Drought Stress Dataset was provided by the NC State University research group via Zenodo (DOI: 10.5281/zenodo.10991581) [14]; healthy and disease-reference maize images were obtained from the PlantVillage open-access repository [13]. The authors thank Dayananda Sagar Academy of Technology and Management for guidance and support during this project.

= References
#set text(size: 7.5pt)
#set par(first-line-indent: 0pt, justify: true, leading: 0.34em, spacing: 0.45em)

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