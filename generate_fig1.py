"""Render the simulation and independent image benchmark for Figure 1."""
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from pathlib import Path

def draw(out,marked=False):
    fig=plt.figure(figsize=(7,3.06),facecolor="white")
    ax=fig.add_axes([0,0,1,1],xlim=(0,700),ylim=(0,306))
    ax.axis("off")
    ink="#13374F"; green="#00665C"; red="#AF1010" if marked else green
    def label(x,y,t,size=8,b=False,col=ink):
        ax.text(x,y,t,fontsize=size,weight="bold" if b else "normal",color=col,
                ha="center",va="center",linespacing=1.23)
    def box(x,y,w,h,title,txt,col=ink):
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0,rounding_size=5',
                      linewidth=.8,edgecolor=col,facecolor='#F1F6FB' if col==ink else '#F2F8F5'))
        label(x+w/2,y+h-15,title,8.2,True,col)
        label(x+w/2,y+(h-17)/2,txt,7.6,False,col)
    def arrow(x,y,u,v,col=ink):
        ax.annotate('',(u,v),(x,y),arrowprops=dict(arrowstyle='-|>',lw=1.1,color=col,shrinkA=0,shrinkB=0,mutation_scale=9))
    label(350,290,"A. Closed-loop simulation   /   15-minute steps",9,True,red)
    box(10,197,184,71,'Soil and weather','Rain, drying and drainage\nTrue moisture state')
    box(231,197,208,71,'Probe and observer','Noisy reading and injected fault\nFlag selects reading or estimate',red)
    box(490,197,200,71,'Fusion and trigger','Signed deficit + visual evidence\n− salinity penalty',red)
    box(231,102,208,66,'Simulated visual signal','Drawn from true moisture\nNo image input',red)
    box(490,102,200,66,'Valve command','Score > 0.18 after 4 h cooldown\nPulse capped at 15 min')
    arrow(194,232,231,232);arrow(439,232,490,232);arrow(590,197,590,168)
    ax.plot([102,102],[197,135],lw=1,color=red);arrow(102,135,231,135,red)
    ax.plot([439,466,466],[135,135,210],lw=1,color=red);arrow(466,210,490,210,red)
    ax.plot([660,660,50],[102,81,81],lw=1,color=ink);arrow(50,81,50,197)
    label(350,91,"Irrigation feedback",7.3,True)
    ax.axhline(67,xmin=.014,xmax=.986,lw=.7,color="#8295A2")
    label(350,53,"B. Separate image benchmark   /   No actuation",8.7,True,red)
    label(350,30,"96 × 96 maize patches    →    Depthwise-separable CNN    →    Class scores and calibration",8,False,red)
    label(350,12,"The camera-to-valve connection remains untested.",7.6,False,red)
    fig.savefig(out,dpi=650);plt.close(fig)
if __name__=='__main__':
    draw(Path(__file__).parent/'outputs'/'fig1_system_architecture.png')
