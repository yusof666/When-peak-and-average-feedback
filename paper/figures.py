"""Rebuild the vector artwork using Python 3.12 and Matplotlib 3.9.2.
Run with --refresh in the project checkout to re-extract stored plot data.
A standalone copy can run with just the supplied figure_data.json.
"""
import json, csv, math, sys
from pathlib import Path
from fractions import Fraction as F
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent/'redesign'/'ins'
OUT=HERE/'source'
P=HERE/'figure_data.json'
def read(f):
    with (ROOT/f).open(encoding='utf-8-sig',newline='') as h:
        return list(csv.DictReader(h))
def extract():
    d={}
    d['peak']=[[int(x['m']).bit_length()-1]+[max(float(x[k+'_minus_full_lo'])*int(x['m']),0) for k in ('zero','one','two')] for x in read('next/results/scaling.csv') if x['h']=='1' and x['r']=='1/2']
    d['joint']=[[int(x['b'])-14,float(F(x['c'])),float(x['scaled_lo']),float(x['scaled_hi'])] for x in read('next/joint/frontier.csv') if x['n']=='14']
    d['amplitude']=[[float(F(x['r'])),float(x['gap'])*1000,1000*(float(x['fixed'])-float(x['one']))] for x in read('results/boundary.csv') if float(F(x['r']))<=.31]
    d['delay']=[[int(x['lag'])]+[1000*(float(x[k])-float(x['immediate'])) for k in ('delayed','one')] for x in read('next/results/delay.csv') if x['m']=='16' and x['d']=='12' and x['r']=='1/8' and x['B']=='15']
    d['replay']=[[x['src'],x['reference']]+[float(x[k]) for k in ('relative','ci_lo','ci_hi')] for x in read('next/test/comparisons.csv') if x['method']=='book1' and x['reference'] in ('zero','greedy') and x['cost']=='1' and int(x['span'])==(3 if x['src']=='374' else 7)]
    assert [len(d[k]) for k in ['peak','joint','delay','replay']]==[9,12,15,8]
    P.write_text(json.dumps(d,indent=2)+'\n',encoding='utf8')
if '--refresh' in sys.argv:extract()
d=json.loads(P.read_text(encoding='utf8'))
mpl.rcParams.update({'font.family':'serif','font.serif':['STIXGeneral'],'mathtext.fontset':'stix','font.size':9.6,'axes.linewidth':.68,'axes.titlesize':10.1,'xtick.labelsize':8.8,'ytick.labelsize':8.8,'axes.labelsize':9.25,'legend.fontsize':8.8,'pdf.fonttype':42,'axes.spines.right':False,'axes.spines.top':False,'xtick.major.width':.65,'ytick.major.width':.65,'xtick.major.size':3,'ytick.major.size':3,'lines.solid_capstyle':'round','axes.titlepad':7})
blue='#006EB5'; red='#BB3E28'; green='#078253'; grey='#66717b'
cols=[blue,red,green]
markers=['o','s','^']
styles=['-','--','-.']
def publish(f,i):
    f.savefig(OUT/('Fig%d.pdf'%i),metadata={'Creator':'Matplotlib','CreationDate':None},bbox_inches='tight',pad_inches=.035)
    plt.close(f)
def pair(wspace=.36):
    f,axs=plt.subplots(1,2,figsize=(6.68,2.82))
    f.subplots_adjust(left=.084,right=.985,wspace=wspace,bottom=.285,top=.855)
    return f,axs
def label(f,handles,labels,y=.006):
    f.legend(handles,labels,ncol=len(labels),bbox_to_anchor=(.512,y),loc='lower center',frameon=False,borderpad=0,handlelength=2.3,columnspacing=1.7,handletextpad=.55)
def first():
    f,axs=plt.subplots(1,2,figsize=(6.6,2.18))
    f.subplots_adjust(wspace=.04,left=.015,right=.995,top=.9,bottom=.03)
    for i,ax in enumerate(axs):
        ax.axis('off');ax.set(xlim=(0,1),ylim=(0,1))
        ax.set_title(['(a) One bit on every read','(b) Occasional full identification'][i])
        def line(a,b,c=grey,w=1.08):
            ax.plot([a[0],b[0]],[a[1],b[1]],color=c,lw=w,zorder=0)
        def dot(a,c='black',sz=13):
            ax.scatter([a[0]],[a[1]],fc=c,ec='white',lw=.35,s=sz,zorder=2)
        def txt(x,y,s,c='black',size=9,align='center'):
            ax.text(x,y,s,color=c,fontsize=size,ha=align,va='center')
        if not i:
            root=(.245,.54)
            for j,y in enumerate([.76,.32]):
                a=(.62,y);line(root,a,blue,1.35);dot(a,blue,21)
                txt(.45,[.74,.34][j],str(j),blue,9.5)
                txt(.665,y,'omit '+str(j+1),align='left')
            dot(root);txt(.194,.54,'root',align='right')
            txt(.5,.003,r'Peak $=1$ bit,   mean $=1$ bit')
        else:
            start=(.136,.53);top=(.521,.909);low=(.328,.414)
            line(start,top,grey);line(start,low,grey)
            txt(.218,.76,r'$6/7$',grey);txt(.186,.396,r'$1/7$',grey)
            dot(start);dot(top,green,20);txt(.562,.91,'omit 1 (empty code)',align='left',size=8.6)
            txt(.13,.59,'draw',size=8,align='right')
            stack=[low]
            for level in range(3):
                nxt=[]
                for x,y in stack:
                    for j in [1,-1]:
                        b=(x+.142,y+j*.188/2**level);line((x,y),b,red,.9)
                        dot(b,red,9 if level<2 else 12);nxt.append(b)
                    dot((x,y),red,10)
                stack=nxt
            for k,(x,y) in enumerate(stack):txt(x+.032,y,str(k+1),size=8.2,align='left')
            txt(.914,.429,'omit',size=8.7)
            txt(.5,.003,r'Peak $=3$ bits,   mean $=3/7$ bit')
    publish(f,1)
def second():
    f,(a,b)=pair(.40)
    a.set_title('(a) Fixed peak length')
    a.set(xlabel=r'Log dimension, $\log_2 m$',ylabel=r'$m\,(U_b-U_\infty)$',xlim=(4.9,35.6),ylim=(-.003,.091),xticks=[6,10,16,20,24,28,32],yticks=[0,.02,.04,.06,.08])
    for j,col in enumerate(cols):
        a.plot([u[0] for u in d['peak']],[u[j+1] for u in d['peak']],marker=markers[j],lw=1.3,ms=3.4,color=col,ls=styles[j],label=r'$b=%d$'%j)
        a.hlines(.125/(2**j+.5),33.2,35.45,color=col,lw=1.6)
    b.set_title('(b) Joint limits')
    b.set(xlabel=r'Mean budget $c$ (bits)',ylabel=r'$m^{4/3}(U_{b,c}-U_\infty)$',xlim=(.194,2.06),ylim=(-.029,.68),xticks=[.25,.5,1,1.5,2],yticks=[0,.2,.4,.6])
    b.set_xticklabels(['0.25','0.5','1','1.5','2'])
    for j,col in enumerate(cols):
        def val(c):
            t=c*2;k=int(t);phi=1-2**(-k)+(t-k)*2**(-k-1)
            x=min(.5,2**(j-1)*phi)
            return .5*(x*x+.25/x)-.375
        X=[i/400 for i in range(100,801)]
        b.plot(X,[val(c) for c in X],lw=1.35,ls=styles[j],color=col)
        for off,c,z,_ in d['joint']:
            if off==j-1:b.plot(c,z,marker=markers[j],color=col,ms=5-j,mfc='white',mew=1.05)
    for ax,values in ((a,['0','1','2']),(b,['n-1','n','n+1'])):
        handles=[Line2D([0],[0],color=co,ls=st,marker=ma,ms=3.4,mfc='white' if ax is b else co,lw=1.3) for co,st,ma in zip(cols,styles,markers)]
        ax.legend(handles,['$b='+v+'$' for v in values],loc='upper center',bbox_to_anchor=(.49,-.29),ncol=3,columnspacing=.98,handlelength=1.65,handletextpad=.4,frameon=False,borderpad=.05,fontsize=8.15)
    publish(f,2)
def third():
    f,(a,b)=pair(.39)
    a.set_title('(a) Changing the special amplitude')
    a.set(xlabel=r'Amplitude $r$',ylabel=r'Risk reduction $\;(\times 10^{-3})$',xlim=(0,.305),xticks=[0,.05,.10,.15,.20,.25,.30])
    a.axvspan(.157822,.229935,color='#e7eaec',zorder=0)
    b.set_title('(b) Committing queries early')
    b.set(xlabel=r'Early commitments $L$',ylabel=r'Excess risk $\;(\times 10^{-3})$',xlim=(-.3,14.3),xticks=[0,2,4,6,8,10,12,14],ylim=(-.06,1.44))
    b.axvline(10.5,color=grey,ls=':',lw=1)
    for j,col in enumerate(cols[:2]):
        a.plot([x[0] for x in d['amplitude']],[x[j+1] for x in d['amplitude']],color=col,lw=1.45,ls=styles[j])
        b.plot([x[0] for x in d['delay']],[x[j+1] for x in d['delay']],color=col,lw=1.3,marker=markers[j],ms=3.1,ls=styles[j])
    label(f,b.lines[1:],['Full message','One bit'],.022)
    publish(f,3)
def fourth():
    f,axs=plt.subplots(1,2,figsize=(6.68,2.43))
    f.subplots_adjust(left=.106,right=.983,bottom=.25,top=.824,wspace=.42)
    for j,a in enumerate(axs):
        a.set_title(['(a) Relative to the fixed rule','(b) Relative to one-bit greedy'][j])
        a.axvline(0,color=grey,lw=.8,ls='--')
        a.set(xlabel='Error reduction (%)',yticks=[3,2,1,0],ylim=(-.52,3.52),xlim=[(-133,55),(-39,14)][j],xticks=[[-120,-80,-40,0,40],[-35,-25,-15,-5,0,10]][j])
        a.set_yticklabels(['Beijing','Belgium','Italy','France'])
        for i,src in enumerate(['501','374','360','235']):
            _,_,v,lo,hi=next(x for x in d['replay'] if x[0]==src and x[1]==['zero','greedy'][j])
            a.errorbar([v],[3-i],xerr=[[v-lo],[hi-v]],fmt=['o','s'][j],ms=4.4,capsize=2.9,color=cols[j],lw=1.3,mew=1.1)
            a.text(v,3.17-i,('%+.1f'%v) if v else '0',color=cols[j],size=8.5,ha='center',bbox=dict(fc='white',ec='none',pad=.1))
    publish(f,4)
first();second();third();fourth()
