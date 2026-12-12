"""Generate high-resolution Fig. 1 System Architecture Diagram for IEEE paper."""
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from pathlib import Path

fig = plt.figure(figsize=(11, 6.2), dpi=300)
ax = fig.add_subplot(111)
ax.set_xlim(0, 11)
ax.set_ylim(0, 6.2)
ax.axis('off')

# Color palette (IEEE clean corporate/academic)
c_field_bg = '#F0F4F8'
c_edge_bg = '#E8EEF5'
c_ctrl_bg = '#EAF7ED'

c_sensor_box = '#D9E2EC'
c_sensor_border = '#486581'

c_diag_box = '#DCEEFB'
c_diag_border = '#0F609B'

c_vision_box = '#FFF3C4'
c_vision_border = '#B44D12'

c_fusion_box = '#C3F0CA'
c_fusion_border = '#198038'

c_actuator_box = '#FFDCE5'
c_actuator_border = '#A2191F'

font_title = {'weight': 'bold', 'size': 11, 'family': 'sans-serif'}
font_sub = {'weight': 'bold', 'size': 9.5, 'family': 'sans-serif'}
font_body = {'size': 8.2, 'family': 'sans-serif'}
font_anno = {'size': 7.5, 'family': 'sans-serif', 'style': 'italic'}

# 1. FIELD LAYER CONTAINER
r1 = patches.FancyBboxPatch((0.3, 0.4), 2.2, 5.4, boxstyle="round,pad=0.15",
                            facecolor=c_field_bg, edgecolor='#9FB3C8', linewidth=1.5, linestyle='--')
ax.add_patch(r1)
ax.text(1.4, 5.5, "LAYER 1: FIELD LAYER\n(Physical Transducers)", ha='center', va='center', **font_title, color='#102A43')

# Field sensors
sensors = [
    ("Soil Moisture (VWC)\n[Capacitive / Resistive]", 4.5),
    ("Bulk EC / Salinity\n[4-Electrode Probe]", 3.4),
    ("Microclimate\n[Air Temp / Rel. Humidity]", 2.3),
    ("Leaf RGB Imagery\n[ESP32-CAM 96x96]", 1.1)
]
for title, y in sensors:
    box = patches.FancyBboxPatch((0.5, y - 0.35), 1.8, 0.7, boxstyle="round,pad=0.08",
                                 facecolor=c_sensor_box, edgecolor=c_sensor_border, linewidth=1.2)
    ax.add_patch(box)
    ax.text(1.4, y, title, ha='center', va='center', **font_body, color='#102A43')

# 2. EDGE RELIABILITY & PERCEPTION LAYER
r2 = patches.FancyBboxPatch((2.9, 0.4), 4.7, 5.4, boxstyle="round,pad=0.15",
                            facecolor=c_edge_bg, edgecolor='#627D98', linewidth=1.5)
ax.add_patch(r2)
ax.text(5.25, 5.5, "LAYER 2: EDGE RELIABILITY & PERCEPTION LAYER\n(TinyML On-Device Execution - Fully Offline)", ha='center', va='center', **font_title, color='#102A43')

# Branch A: Sensor Health Diagnostics
b_diag = patches.FancyBboxPatch((3.1, 3.15), 4.3, 1.95, boxstyle="round,pad=0.08",
                                facecolor=c_diag_box, edgecolor=c_diag_border, linewidth=1.2)
ax.add_patch(b_diag)
ax.text(5.25, 4.85, "A. Sensor Health Monitoring & Virtual Estimator", ha='center', va='center', **font_sub, color='#0B4068')

# Inner modules of Branch A
m1 = patches.FancyBboxPatch((3.25, 3.35), 1.95, 1.25, boxstyle="round,pad=0.06",
                            facecolor='#FFFFFF', edgecolor=c_diag_border, linewidth=0.9)
ax.add_patch(m1)
ax.text(4.22, 4.35, "Residual Fault Detector", ha='center', va='center', weight='bold', size=8, color='#0B4068')
ax.text(4.22, 3.85, "- EWMA Drift: |r_t| > tau_d\n- Variance Collapse (Stuck)\n- Hampel Filter (Spikes)\n- Std. Tracking (Noise)\n- Range & Outlier Guard", ha='center', va='center', size=7, color='#243B53')

m2 = patches.FancyBboxPatch((5.35, 3.35), 1.9, 1.25, boxstyle="round,pad=0.06",
                            facecolor='#FFFFFF', edgecolor=c_diag_border, linewidth=0.9)
ax.add_patch(m2)
ax.text(6.3, 4.35, "Virtual State Estimator", ha='center', va='center', weight='bold', size=8, color='#0B4068')
ax.text(6.3, 3.85, "- Ridge Regression Model\n- Diurnal Basis [sin/cos]\n- Correlated Signal Inputs\n- Replaces Failed Channels\n- Dynamic Trust Decay w_t", ha='center', va='center', size=7, color='#243B53')

# Branch B: TinyML Vision Classifier
b_vis = patches.FancyBboxPatch((3.1, 0.65), 4.3, 2.2, boxstyle="round,pad=0.08",
                               facecolor=c_vision_box, edgecolor=c_vision_border, linewidth=1.2)
ax.add_patch(b_vis)
ax.text(5.25, 2.6, "B. TinyML Crop Water-Stress Vision Classifier", ha='center', va='center', **font_sub, color='#7B341E')

v1 = patches.FancyBboxPatch((3.25, 0.8), 2.1, 1.55, boxstyle="round,pad=0.06",
                            facecolor='#FFFFFF', edgecolor=c_vision_border, linewidth=0.9)
ax.add_patch(v1)
ax.text(4.3, 2.15, "Depthwise-Separable CNN", ha='center', va='center', weight='bold', size=8, color='#7B341E')
ax.text(4.3, 1.5, "Input: 96x96x3 (Zea mays)\nParams: 40,771 | MACs: 3.2M\nQuantization: Static INT8 (67 KB)\nArchitecture: 4-layer DW-Conv\nZero-leakage SHA-1 split", ha='center', va='center', size=7, color='#4A2010')

v2 = patches.FancyBboxPatch((5.45, 0.8), 1.8, 1.55, boxstyle="round,pad=0.06",
                            facecolor='#FFFFFF', edgecolor=c_vision_border, linewidth=0.9)
ax.add_patch(v2)
ax.text(6.35, 2.15, "Calibration Guard", ha='center', va='center', weight='bold', size=8, color='#7B341E')
ax.text(6.35, 1.5, "Logit Temperature Scaling:\np_t = softmax(z_t / T)\nSafe T >= 1.0 Guard (T=1.0)\nTest ECE: 0.028 | Brier: 0.232\nOutputs: Class c_t\n& Calibrated Posterior p_t", ha='center', va='center', size=6.8, color='#4A2010')

# 3. RELIABILITY-AWARE FUSION & CLOSED LOOP LAYER
r3 = patches.FancyBboxPatch((8.0, 0.4), 2.7, 5.4, boxstyle="round,pad=0.15",
                            facecolor=c_ctrl_bg, edgecolor='#42BE65', linewidth=1.5)
ax.add_patch(r3)
ax.text(9.35, 5.5, "LAYER 3: FUSION & CONTROL\n(Closed-Loop Actuation)", ha='center', va='center', **font_title, color='#044317')

f_engine = patches.FancyBboxPatch((8.15, 2.6), 2.4, 2.5, boxstyle="round,pad=0.08",
                                 facecolor='#FFFFFF', edgecolor=c_fusion_border, linewidth=1.2)
ax.add_patch(f_engine)
ax.text(9.35, 4.85, "Multimodal Fusion Engine", ha='center', va='center', **font_sub, color='#044317')
ax.text(9.35, 3.8, "1. Reliability-Weighted Moisture:\nM_t = sum(w_i * s_hat_i) / sum(w_i)\n\n2. Reliability-Modulated Evidence:\nE_t = clip(alpha*(1 - M_t/M_tgt)\n     + beta(w_t)*P(WS|x_t)\n     - gamma*EC_pen_scaled, 0, 1)\n\n3. False-Alarm Safe Logic:\nbeta_0 (0.16) < theta_on (0.20)\nCooldown Timer Guard (4.0h)", ha='center', va='center', size=6.9, color='#134B24')

# Actuator box
act_box = patches.FancyBboxPatch((8.25, 0.7), 2.2, 1.4, boxstyle="round,pad=0.08",
                                 facecolor=c_actuator_box, edgecolor=c_actuator_border, linewidth=1.2)
ax.add_patch(act_box)
ax.text(9.35, 1.8, "Irrigation Actuation", ha='center', va='center', weight='bold', size=8.5, color='#7A121D')
ax.text(9.35, 1.25, "Pulse Duration: d_t = f(E_t)\nSolenoid Valve (u_t in {ON, OFF})\nDrip Line Flow Delivery", ha='center', va='center', size=7.2, color='#5C0F16')

# Connecting arrows
style_arrow = dict(arrowstyle="->", lw=1.3, color='#243B53')
style_arrow_v = dict(arrowstyle="->", lw=1.3, color='#B44D12')
style_arrow_f = dict(arrowstyle="->", lw=1.4, color='#198038')
style_feedback = dict(arrowstyle="->", lw=1.4, color='#A2191F', linestyle='--')

# Sensors -> Diagnostics
ax.annotate("", xy=(3.1, 4.1), xytext=(2.3, 4.1), arrowprops=style_arrow)
ax.annotate("", xy=(3.1, 3.6), xytext=(2.3, 3.6), arrowprops=style_arrow)
ax.annotate("", xy=(3.1, 3.3), xytext=(2.3, 2.5), arrowprops=style_arrow)

# Camera -> Vision
ax.annotate("", xy=(3.1, 1.3), xytext=(2.3, 1.1), arrowprops=style_arrow_v)

# Inside Edge: Detector -> Estimator
ax.annotate("", xy=(5.35, 3.9), xytext=(5.2, 3.9), arrowprops=style_arrow)
# Inside Edge: CNN -> Temp scaling
ax.annotate("", xy=(5.45, 1.5), xytext=(5.35, 1.5), arrowprops=style_arrow_v)

# Edge Layer -> Fusion Layer
# Diagnosed moisture + weights
ax.annotate("", xy=(8.15, 4.3), xytext=(7.4, 4.0), arrowprops=style_arrow)
ax.text(7.75, 4.4, "s_hat_t, w_t", ha='center', va='bottom', **font_anno, color='#0F609B')

# Vision class + confidence
ax.annotate("", xy=(8.15, 3.3), xytext=(7.4, 1.6), arrowprops=style_arrow_v)
ax.text(7.75, 2.3, "c_t, p_t", ha='center', va='bottom', **font_anno, color='#B44D12')

# Fusion -> Actuator
ax.annotate("", xy=(9.35, 2.1), xytext=(9.35, 2.6), arrowprops=style_arrow_f)
ax.text(9.75, 2.35, "u_t, d_t", ha='center', va='center', **font_anno, color='#198038')

# Actuator -> Feedback to field (routed around bottom with clean clearance)
ax.plot([8.25, 8.0, 1.4, 1.4], [1.1, 0.3, 0.3, 0.7], color='#A2191F', lw=1.3, linestyle=':')
ax.annotate("", xy=(1.4, 0.75), xytext=(1.4, 0.3),
            arrowprops=dict(arrowstyle="->", lw=1.3, color='#A2191F', linestyle=':'))
ax.text(4.8, 0.15, "Closed-Loop Hydraulic Infiltration: Restores True Soil Moisture (VWC)", ha='center', va='center', weight='bold', size=7.8, color='#7A121D')

plt.tight_layout()
out_path = Path("c:/ieee_paper/irrigation_sim/outputs/fig1_system_architecture.png")
plt.savefig(out_path, dpi=300, bbox_inches='tight')
plt.close()
print(f"Generated architecture diagram at: {out_path}")
