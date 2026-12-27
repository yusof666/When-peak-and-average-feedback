"""Optional internal figure, rendered separately from the CPU solvers."""
from pathlib import Path
import csv
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter
ROOT=Path(__file__).resolve().parent


def read(name):
    with (ROOT/name).open(encoding='utf8',newline='') as f:
        return list(csv.DictReader(f))


def chart():
    plt.rcParams.update({'font.family':['Microsoft YaHei','DejaVu Sans'],
                         'axes.unicode_minus':False,'axes.labelcolor':'#425467',
                         'xtick.color':'#455868','ytick.color':'#455868','font.size':11})
    navy='#193346'
    teal='#06766c'
    brick='#b34b2c'
    grey='#607689'
    fig,axs=plt.subplots(1,2,figsize=(13,5.2),gridspec_kw={'width_ratios':[1,1.13]})
    fig.subplots_adjust(left=.077,right=.968,top=.716,bottom=.217,wspace=.34)
    fig.text(.045,.91,'一位反馈的理论代价与实测收益',weight='bold',size=19,color=navy)
    fig.text(.045,.841,'CAVE   /   Information Sciences 研究检查     ·     左图是无偏风险的解析比较，右图是时间外数据回放。',color=grey)
    for ax in axs:
        for k in ('top','left','right'):ax.spines[k].set_visible(False)
        ax.spines['bottom'].set_color('#c5d2d6')
        ax.tick_params(length=0,pad=7)
    ax=axs[0]
    ax.set_title('A    按规模放大的风险差趋近常数',fontweight='bold',loc='left',pad=16,color=navy)
    rows=[r for r in read('results/scaling.csv') if r['r']=='1/2' and r['h']=='1']
    x=[int(r['m']).bit_length()-1 for r in rows]
    y=[2**a*float(r['one_minus_full_lo']) for a,r in zip(x,rows)]
    ax.set_xlim(4.5,33.5)
    ax.set_ylim(-.002,.056)
    ax.set_yticks([0,.01,.02,.03,.04,.05])
    ax.grid(axis='y',color='#e4eaec',linewidth=.8)
    ax.set_xticks([6,10,16,20,24,28,32])
    ax.axhline(.05,color=brick,lw=1.3,ls='--')
    ax.plot(x,y,color=teal,lw=2.3,marker='o',markersize=6)
    ax.set_xlabel('普通坐标数 m 的对数   log₂ m',labelpad=9)
    ax.set_ylabel('坐标数 × 一位与完整反馈的风险差',labelpad=8)
    ax.text(5.5,.0455,'理论极限 0.05',color=brick)
    ax.text(21,.022,'h = 1，r = 0.5',color=grey)
    ax=axs[1]
    ax.set_title('B    一位相对固定查询的误差降幅',fontweight='bold',loc='left',pad=16,color=navy)
    tab=read('test/comparisons.csv')
    ax.set_xlim(-137,61)
    ax.set_ylim(-.64,3.7)
    ax.set_xticks([-120,-80,-40,0,40])
    ax.xaxis.set_major_formatter(PercentFormatter(100,decimals=0))
    ax.grid(axis='x',color='#e4eaec',linewidth=.8)
    ax.axvline(0,color='#7b8d98',lw=1.25)
    pairs=[('360','意大利空气'),('235','法国电表'),('501','北京空气'),('374','比利时住宅')]
    ax.set_yticks([3,2,1,0],labels=[p[1] for p in pairs])
    for i,(src,_) in enumerate(pairs):
        row=next(r for r in tab if r['src']==src and r['cost']=='1' and r['method']=='book1' and r['reference']=='zero')
        val,lo,hi=map(float,[row['relative'],row['ci_lo'],row['ci_hi']])
        c=teal if lo>0 else brick if hi<0 else grey
        ax.errorbar([val],[3-i],xerr=[[val-lo],[hi-val]],color=c,capsize=4,fmt='o',lw=2,ms=7)
        ax.text(val,3.21-i,f'{val:+.1f}%',ha='center',color=c,weight='bold')
    ax.set_xlabel('负值表示误差上升，线段为逐项 95% 区间',labelpad=9)
    fig.text(.045,.041,'两项有稳健正证据的结果均与同位贪心打平。区间按时间块重抽样，未将各窗口视为独立样本。',color=grey,size=10)
    fig.savefig(ROOT/'evidence.png',dpi=150,facecolor='white')
    plt.close(fig)


if __name__=='__main__':chart()
