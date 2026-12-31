"""Build the five numbered, publication-size figures. See README for inputs."""
import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib.lines import Line2D
from scipy.io import wavfile
from scipy import signal
from matplotlib.colors import LinearSegmentedColormap

root=Path(__file__).resolve().parents[1]
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('fonts',type=Path)
parser.add_argument('--output',type=Path,default=root/'figures')
parser.add_argument('--preview',type=Path)
parser.add_argument('--only',default='12345')
args=parser.parse_args()
args.output.mkdir(exist_ok=True,parents=True)
if args.preview:args.preview.mkdir(exist_ok=True,parents=True)
def read(name):return json.loads((root/'data'/(name+'.json')).read_text())
ink='#212D37'
muted='#526271'
line='#CFD7DA'
raw='#475669'
old='#326892'
film='#815285'
ours='#B44922'
track='#087A71'
colors={'raw':raw,'a':old,'b':film,'f':ours,'h':track}
names={'raw':'仅 ASR','a':'原系统','b':'声纹引导','f':'按需复核','h':'先分离'}
markers=dict(zip(colors,['o','s','X','D','^']))
styles=dict(zip(colors,[(0,(2,1.75)),(0,(6,2)),':','-',(0,(4,1.4,1,1.4))]))
mpl.rcParams.update({'pdf.fonttype':42,'svg.fonttype':'path','svg.hashsalt':'speaker',
    'font.family':'DejaVu Sans','font.size':8.5,'axes.unicode_minus':False,
    'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.65,
    'axes.edgecolor':ink,'axes.labelcolor':ink,'axes.axisbelow':True,
    'xtick.color':ink,'ytick.color':ink,'xtick.major.size':3,'ytick.major.size':3,
    'xtick.major.width':.65,'ytick.major.width':.65,'text.color':ink,
    'lines.solid_capstyle':'round','savefig.dpi':380,'figure.facecolor':'white'})
def fp(size=9,b=False):
    return FontProperties(fname=str(args.fonts/('cn-650.ttf' if b else 'cn-440.ttf')),size=size)
def fig(height):
    return plt.figure(figsize=(176/25.4,height/25.4))
def title(f,x,y,t):f.text(x,y,t,fontproperties=fp(9.7,True),va='center')
def save(f,stem):
    for ext in ['pdf','svg']:
        meta={'CreationDate':None} if ext=='pdf' else {'Date':None}
        path=args.output/(stem+'.'+ext)
        f.savefig(path,metadata=meta,dpi=380)
        if ext=='svg':
            path.write_text('\n'.join(line.rstrip() for line in path.read_text().splitlines())+'\n')
    if args.preview:f.savefig(args.preview/(stem+'.png'),dpi=152)
    plt.close(f)
def label(a,x,y,t,size=9,b=False,c=ink,ha='center',**kw):
    return a.text(x,y,t,ha=ha,va='center',color=c,fontproperties=fp(size,b),**kw)
def system_diagram():
    f=fig(111)
    ax=f.add_axes([0,0,1,1],xlim=(0,500),ylim=(0,316))
    ax.set_axis_off()
    for x,t in [(5,'方法'),(121,'输入'),(280,'处理流程'),(443,'输出条件')]:
        label(ax,x,300,t,9,True,ha='left' if x==5 else 'center')
    ax.plot([5,495],[286,286],color=ink,lw=.8)
    for y in [232,176,120,64,8]:ax.plot([5,495],[y,y],color=line if y>8 else ink,lw=.55 if y>8 else .8)
    def arrow(x1,x2,y):
        ax.add_patch(FancyArrowPatch((x1,y),(x2,y),arrowstyle='-|>',mutation_scale=8,
                                     lw=.85,color=muted,shrinkA=0,shrinkB=0))
    def box(x,w,y,main,sub,c):
        ax.add_patch(FancyBboxPatch((x,y-18),w,36,boxstyle='round,pad=0,rounding_size=3',
                        fc=c+'0D',ec=c,lw=.75))
        label(ax,x+w/2,y+6.8,main,8.5,True,c)
        label(ax,x+w/2,y-7,sub,8.1,False,ink)
    rows=[
        ('raw','混音','无注册信息','SenseVoiceSmall','转写整段混音',None,None,'直接输出','不核对身份'),
        ('a','混音 + 声纹','注册人模板','CAM++ 验证','整段相似度 ≥ 0.30','SenseVoiceSmall','仍转写整段混音','通过才转写','否则返回空串'),
        ('b','混音 + 声纹','注册人模板','目标说话人 ASR','用注册声纹引导转写',None,None,'直接输出','不另做验证'),
        ('f','混音 + 声纹','注册人模板','目标说话人 ASR','先生成候选文本','判断本人是否发声','存疑时分离复核','保留候选文本','或返回空串'),
        ('h','混音 + 声纹','注册人模板','分离为两轨','CAM++ 选择一轨','SenseVoiceSmall','只转写选中的声轨','相似度 ≥ 0.58','否则返回空串')]
    for i,(key,t1,t2,m1,d1,m2,d2,r1,r2) in enumerate(rows):
        y=260-56*i
        c=colors[key]
        ax.plot(10,y,marker=markers[key],markersize=5.4,color=c)
        label(ax,20,y,names[key],9,True,c,'left')
        label(ax,116,y+6.5,t1,8.8)
        label(ax,116,y-7,t2,8,c=muted)
        arrow(154,171,y)
        if m2:
            box(175,95,y,m1,d1,c)
            arrow(274,288,y)
            box(292,95,y,m2,d2,c)
        else:box(175,212,y,m1,d1,c)
        arrow(391,406,y)
        label(ax,451,y+6,r1,8.6,True)
        label(ax,451,y-7,r2,8,c=muted)
    save(f,'01-methods')

def identity():
    s=read('switch-summary')
    strong=s['six_db']
    f=fig(91)
    title(f,.01,.934,'(a)  转写更接近谁的原文')
    title(f,.537,.934,'(b)  目标句完全正确的次数')
    ax=f.add_axes([.218,.219,.264,.555])
    rows=[strong['sense']['enroll_l'],strong['film']['enroll_l'],strong['film']['enroll_r']]
    matrix=np.array([[r['closer_l'],r['closer_r']] for r in rows])
    assert all(matrix.sum(1)==200)
    ax.imshow(matrix,vmin=0,vmax=200,aspect='auto',cmap=LinearSegmentedColormap.from_list('blue',['#EDF3F4','#285775']))
    for j in range(3):
        for i in range(2):
            val=int(matrix[j,i])
            label(ax,i,j,str(val),12,True,'white' if val>110 else ink)
    ax.set_xticks([0,1],['较响者','较轻者'],fontproperties=fp(8.8,True))
    ax.xaxis.tick_top()
    ax.set_yticks([0,1,2],['仅 ASR\n无指定对象','声纹引导\n指定较响者','声纹引导\n指定较轻者'],fontproperties=fp(8.5))
    ax.tick_params(length=0,pad=6)
    for spine in ax.spines.values():spine.set_visible(False)
    ax.axvline(.5,c='white',lw=1.5)
    for y in [.5,1.5]:ax.axhline(y,c='white',lw=1.5)
    f.text(.235,.10,'音量相差 6 dB，每行 200 次',ha='center',fontproperties=fp(8.2),color=muted)
    ax=f.add_axes([.616,.219,.359,.555])
    ax.set_xlim(-8.2,8.2);ax.set_ylim(0,200)
    ax.set_yticks([0,50,100,150,200])
    ax.set_xticks([-6,0,6],['−6','0','+6'])
    ax.set_ylabel('整句正确数 / 句',fontproperties=fp(8.5))
    ax.set_xlabel('目标与旁人的能量比 / dB',fontproperties=fp(8.5))
    ax.grid(axis='y',c=line,lw=.55)
    for k,method in [('raw','sense'),('b','film')]:
        x=[-6,0,6]
        a=s['equal'][method]
        y=[strong[method]['enroll_r']['exact'],a['one_exact']+2*a['both_exact'],strong[method]['enroll_l']['exact']]
        ax.plot(x,y,lw=1.45,color=colors[k],marker=markers[k],ms=5,ls='--' if k=='raw' else '-',label=names[k],clip_on=False)
        for xx,yy in zip(x,y):label(ax,xx,yy+18,str(yy),9,True,colors[k])
    ax.legend(ncol=2,frameon=False,loc='lower center',bbox_to_anchor=(.5,1.01),prop=fp(8.4),borderaxespad=0,handlelength=1.9,columnspacing=1.2)
    save(f,'02-identity')

def spectrum():
    f=fig(101)
    mats=[]
    for name in ['mix','track-a','track-b']:
        rate,y=wavfile.read(root/'assets'/(name+'.wav'))
        assert rate==16000
        x=y.astype(float)/32768
        hz,t,z=signal.stft(x,fs=rate,window='hann',nperseg=400,noverlap=320,nfft=512,boundary=None,padded=False)
        mats.append(np.abs(z))
    maximum=max(m.max() for m in mats)
    end=len(x)/rate
    for i,(name,m) in enumerate(zip(['原始混音','分离出的甲','分离出的乙'],mats)):
        ax=f.add_axes([.181,.681-.26*i,.688,.218])
        im=ax.imshow(20*np.log10(np.maximum(1e-5,m/maximum)),aspect='auto',origin='lower',cmap='magma',
                    vmin=-75,vmax=0,extent=[t[0]-.0025,t[-1]+.0025,0,8],interpolation='bilinear')
        ax.set_ylim(0,8);ax.set_yticks([0,4,8]);ax.set_xticks(np.arange(5));ax.set_xlim(0,end)
        ax.tick_params(labelsize=8,pad=2,length=2.5)
        label(ax,-.097,.5,name,8.8,True,ha='right',transform=ax.transAxes)
        if i<2:ax.tick_params(labelbottom=False)
        else:ax.set_xlabel('时间 / s',fontproperties=fp(9),labelpad=2)
    f.text(.18,.952,'频率 / kHz',fontproperties=fp(8.5),ha='left',va='center')
    cax=f.add_axes([.893,.161,.019,.738])
    cb=f.colorbar(im,cax=cax,ticks=[-75,-60,-45,-30,-15,0])
    cb.ax.tick_params(labelsize=8,length=2)
    f.text(.905,.952,'相对幅度 / dB',ha='center',va='center',fontproperties=fp(8.3))
    save(f,'05-spectra')

def accuracy():
    scenes=read('interference-summary')['scenes']
    f=fig(98)
    keys=['raw','a','f']
    handles=[Line2D([],[],color=colors[k],marker=markers[k],ls=styles[k],lw=1.4,
                    ms=5,label=names[k]) for k in keys]
    f.legend(handles=handles,ncol=3,loc='upper center',frameon=False,prop=fp(9),
             bbox_to_anchor=(.5,1.01),columnspacing=2.6)
    for j,(prefix,caption) in enumerate([('noise_','(a)  合成噪声'),('','(b)  另一人说话')]):
        left=.09+.477*j
        title(f,left,.838,caption)
        ax=f.add_axes([left,.197,.407,.573])
        ax.set_xlim(-9,9)
        ax.set_ylim(0,120)
        ax.set_yticks(range(0,121,20))
        if not j:ax.set_ylabel('目标字错率 / %',fontproperties=fp(9))
        ax.set_xticks([-6,0,6],['−6','0','+6'])
        ax.set_xlabel('目标与干扰的能量比 / dB',fontproperties=fp(8.8))
        ax.grid(axis='y',color=line,lw=.55)
        for i,k in enumerate(keys):
            data=[scenes[prefix+c][k] for c in ['minus6','equal','plus6']]
            pts=np.array([r['cer'] for r in data])
            interval=np.array([r['ci95'] for r in data])
            assert interval.max()<=120
            xs=np.array([-6,0,6])+.62*(i-1)
            ax.errorbar(xs,pts,yerr=[pts-interval[:,0],interval[:,1]-pts],
                        marker=markers[k],color=colors[k],ls=styles[k],ms=4.4,lw=1.35,
                        elinewidth=.85,capsize=2.1,capthick=.85,mec='white',mew=.45)
    save(f,'03-interference')


def cost():
    scenes=read('interference-summary')['scenes']
    f=fig(91)
    keys=['raw','a','b','f','h']
    title(f,.015,.935,'(a)  注册人未说话时的误输出')
    title(f,.55,.935,'(b)  两人等强时的推理耗时')
    for i in [0,1]:
        left=[.133,.555][i]
        ax=f.add_axes([left,.212,.225 if not i else .245,.543])
        ax.set_ylim(-.5,4.5)
        ax.spines['left'].set_visible(False)
        ax.set_yticks([])
        for y in np.arange(.5,4.5,1):ax.axhline(y,c=line,lw=.55)
        if i==0:
            ax.set_xlim(-3,103)
            ax.set_xticks([0,25,50,75,100])
            ax.set_xlabel('误输出率 / %',fontproperties=fp(8.8))
            legend=['一名旁人','两名旁人']
            columns=['一人','两人']
        else:
            ax.set_xscale('log')
            ax.set_xlim(3,310)
            ax.set_xticks([5,10,20,50,100,200],['5','10','20','50','100','200'])
            ax.minorticks_off()
            ax.set_xlabel('耗时 / ms（对数刻度）',fontproperties=fp(8.8))
            legend=['中位数','第 95 百分位']
            columns=['P50','P95']
        cols=[[.428,.505],[.885,.989]][i]
        for j in [0,1]:
            f.text(cols[j],.792,columns[j],fontproperties=fp(8.4,True),ha='right',va='center')
        handles=[Line2D([],[],color=ink,marker=m,markerfacecolor=fc,ms=4.8,lw=0,
                    label=name) for m,fc,name in zip(['o','s'],[ink,'white'],legend)]
        ax.legend(handles=handles,ncol=2,loc='lower center',frameon=False,
                  bbox_to_anchor=(.48,1.01),prop=fp(8.1),handlelength=1,
                  borderaxespad=0,handletextpad=.32,columnspacing=.75)
        for j,k in enumerate(keys):
            y=4-j
            if not i:
                label(ax,-.09,(y+.5)/5,names[k],9,True,colors[k],'right',transform=ax.transAxes)
                values=[scenes[c][k]['emitted']*.5 for c in ['absent','double']]
            else:values=[scenes['equal'][k][p+'_ms'] for p in ['p50','p95']]
            a,b=values
            ax.plot(values,[y,y],lw=1.5,c=colors[k])
            ax.plot(b,y,ms=6.8,mfc='white',mec=colors[k],mew=1.05,marker='s')
            ax.plot(a,y,ms=4.45,mfc=colors[k],mec='white',mew=.5,marker='o')
            for pos,v in zip(cols,values):
                f.text(pos,.212+.543*(y+.5)/5,f'{v:.1f}' if not i else f'{v:.2f}',
                       fontsize=8.1,ha='right',va='center')
    save(f,'04-cost')


if '1' in args.only: system_diagram()
if '2' in args.only: identity()
if '3' in args.only: accuracy()
if '4' in args.only: cost()
if '5' in args.only: spectrum()
