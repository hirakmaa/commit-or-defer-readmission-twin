"""Figures 1 to 9. Usage: 09_figures.py [cohort flow projection ladder calib policy stages shift bench]; no name draws all.
Reads the results of the other scripts and the saved tables in tables_v6/ and tables_v7/. Needs seaborn and, for the
published look, the font Liberation Sans."""
import json, re, os, sys
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.patches import FancyBboxPatch, Rectangle, Circle, Polygon, Ellipse, Wedge, Arc, FancyArrow
from common import REPO, OUT, HERE
R=OUT+'/'; T6=REPO+'/tables_v6/'; T7=REPO+'/tables_v7/'; F=os.environ.get('FIGDIR',HERE+'/figures')+'/'; os.makedirs(F,exist_ok=True)
TE,LT,CR,INK='#2c7282','#8cc5cc','#efecdf','#1f2a2e'
BL,OR,GR,YE,PK,BR='#0072b2','#d55e00','#009e73','#de8f05','#cc78bc','#ca9161'
GY='#8c8c8c'; GL='#d9d9d9'
sns.set_theme(context='paper',style='whitegrid',palette='colorblind')
plt.rcParams.update({'axes.grid':False,'axes.labelsize':7.8,'xtick.labelsize':7.3,'ytick.labelsize':7.3,'xtick.major.pad':2.5,'ytick.major.pad':2.5,'font.family':['Liberation Sans','Arial','DejaVu Sans'],'font.size':7.5,'axes.edgecolor':'#b5b5b5','axes.linewidth':.7,'axes.axisbelow':True,
 'grid.color':'#e3e3e3','grid.linewidth':.6,'xtick.color':'#333','ytick.color':'#333','xtick.major.size':0,'ytick.major.size':0,
 'axes.labelcolor':INK,'text.color':INK,'pdf.fonttype':42,'mathtext.fontset':'custom','mathtext.it':'Liberation Sans:italic','mathtext.rm':'Liberation Sans','lines.linewidth':1.4})
def save(f,n):
    f.savefig(F+n+'.pdf',bbox_inches='tight',pad_inches=.03); f.savefig(F+n+'.png',dpi=300,bbox_inches='tight',pad_inches=.03); plt.close(f)
def head(a,s,h=0):
    """plain panel title, no bar and no frame"""
    a.set_title(s,loc='left',fontsize=8.2,weight='bold',color=INK,pad=6); sns.despine(ax=a,left=True,bottom=True)
ci=lambda s:[float(x) for x in re.findall(r'[-+]?\d*\.\d+',s)]

# ---------- infographic parts ----------
def canvas(w,h):
    f=plt.figure(figsize=(w/100,h/100)); a=f.add_axes([0,0,1,1]); a.set_xlim(0,w); a.set_ylim(0,h); a.axis('off'); return f,a
def db(a,x,y,s,c=CR,bg=TE):
    w,h,e=s*.52,s*.15,s*.11
    for i in range(3):
        y0=y-s*.30+i*(h+s*.055)
        a.add_patch(Rectangle((x-w,y0),2*w,h,fc=c,ec='none')); a.add_patch(Ellipse((x,y0),2*w,2*e,fc=c,ec='none'))
        a.add_patch(Ellipse((x,y0+h),2*w,2*e,fc=c,ec=bg,lw=.9))
def person(a,x,y,s,c=CR):
    a.add_patch(Circle((x,y+s*.28),s*.2,fc=c,ec='none')); a.add_patch(Wedge((x,y-s*.38),s*.42,0,180,fc=c,ec='none'))
def people(a,x,y,s,c=CR,bg=TE):
    person(a,x-s*.42,y+s*.08,s*.72,c); person(a,x+s*.42,y+s*.08,s*.72,c)
    a.add_patch(Circle((x,y+s*.24),s*.255,fc=bg,ec='none')); a.add_patch(Wedge((x,y-s*.45),s*.49,0,180,fc=bg,ec='none')); person(a,x,y-s*.04,s,c)
def clip(a,x,y,s,c=CR,bg=TE):
    a.add_patch(FancyBboxPatch((x-s*.36,y-s*.48),s*.72,s*.9,boxstyle=f'round,pad=0,rounding_size={s*.07}',fc=c,ec='none'))
    a.add_patch(FancyBboxPatch((x-s*.17,y+s*.33),s*.34,s*.17,boxstyle=f'round,pad=0,rounding_size={s*.05}',fc=c,ec=bg,lw=1))
    for i in range(3): a.plot([x-s*.2,x+s*.2],[y+s*(.16-.19*i)]*2,color=bg,lw=1.5,solid_capstyle='round')
def bed(a,x,y,s,c=CR,bg=TE):
    a.plot([x-s*.52]*2,[y-s*.34,y+s*.3],color=c,lw=2.6,solid_capstyle='round'); a.plot([x+s*.52]*2,[y-s*.34,y-s*.02],color=c,lw=2.6,solid_capstyle='round')
    a.add_patch(Rectangle((x-s*.52,y-s*.2),s*1.04,s*.13,fc=c,ec='none')); a.add_patch(Circle((x-s*.31,y+s*.07),s*.11,fc=c,ec='none'))
    a.add_patch(FancyBboxPatch((x-s*.14,y-s*.03),s*.62,s*.19,boxstyle=f'round,pad=0,rounding_size={s*.08}',fc=c,ec='none'))
    t=np.array([-.14,.02,.08,.16,.24,.3,.5]); v=np.array([0,0,.16,-.12,.12,0,0]); a.plot(x+s*t,y+s*(.42+v),color=c,lw=1.2)
def house(a,x,y,s,c=CR,bg=TE):
    a.add_patch(Polygon([(x-s*.52,y+s*.02),(x,y+s*.48),(x+s*.52,y+s*.02)],fc=c,ec='none')); a.add_patch(Rectangle((x-s*.36,y-s*.42),s*.72,s*.46,fc=c,ec='none'))
    a.add_patch(Rectangle((x-s*.1,y-s*.42),s*.2,s*.32,fc=bg,ec='none'))
def scale(a,x,y,s,c=CR,bg=TE):
    for i,(dy,p) in enumerate(((.26,.15),(0,-.2),(-.26,.05))):
        a.plot([x-s*.46,x+s*.46],[y+s*dy]*2,color=c,lw=1.6,solid_capstyle='round'); a.add_patch(Circle((x+s*p,y+s*dy),s*.1,fc=c,ec=bg,lw=.9))
def disc(a,x,y,r,icon,k=1.05): a.add_patch(Circle((x,y),r,fc=TE,ec='none')); icon(a,x,y,r*k)
def arrow(a,x0,x1,y,h,t,fs=6.6,c=LT,hd=None):
    hd=hd or h*.75; w=h*1.0
    a.add_patch(Polygon([(x0,y-h/2),(x1-hd,y-h/2),(x1-hd,y-w*.85),(x1,y),(x1-hd,y+w*.85),(x1-hd,y+h/2),(x0,y+h/2)],fc=c,ec='none'))
    a.text((x0+x1-hd*.6)/2,y-.6,t,ha='center',va='center',weight='bold',fontsize=fs,color='#17444f',linespacing=1.0)
def table(a,x,y,w,secs,fs=6.4,lh=10.5,hh=10):
    """y = top; secs = [(header, [(left,right) or text])]"""
    top=y
    for h,rows in secs:
        a.add_patch(Rectangle((x,y-hh),w,hh,fc=TE,ec='none')); a.text(x+w/2,y-hh/2-.6,h.upper(),color='w',weight='bold',fontsize=fs-.3,ha='center',va='center'); y-=hh
        H=lh*len(rows)+3; a.add_patch(Rectangle((x,y-H),w,H,fc=CR,ec='none'))
        for i,r in enumerate(rows):
            yy=y-1.5-lh*(i+.5)
            if isinstance(r,tuple): a.text(x+6,yy,r[0],va='center',fontsize=fs); a.text(x+w-6,yy,r[1],va='center',ha='right',fontsize=fs,weight='bold')
            else: a.text(x+6,yy,r,va='center',fontsize=fs)
        y-=H
    return y
def elbow(a,pts,c=TE,lw=4,hd=7):
    p=np.array(pts,float); d=p[-1]-p[-2]; d/=np.hypot(*d); e=p[-1]-d*hd; q=p.copy(); q[-1]=e
    a.plot(q[:,0],q[:,1],color=c,lw=lw,solid_joinstyle='miter',solid_capstyle='butt'); n=np.array([-d[1],d[0]])
    a.add_patch(Polygon([p[-1],e+n*hd*.75,e-n*hd*.75],fc=c,ec='none'))
def pill(a,x,y,w,h,t,fs=7.6,c=TE,tc='w'):
    a.add_patch(FancyBboxPatch((x-w/2,y-h/2),w,h,boxstyle=f'round,pad=0,rounding_size={h*.3}',fc=c,ec='none')); a.text(x,y-.6,t,color=tc,weight='bold',fontsize=fs,ha='center',va='center')

def fig_cohort():
    f,a=canvas(716,178); y=112
    pill(a,70,164,118,17,'UCI DIABETES 130-US')
    disc(a,70,y,30,db); a.text(70,y-36,'101,766 encounters',ha='center',va='top',weight='bold',color=TE,fontsize=7.4); a.text(70,y-47,'71,518 patients',ha='center',va='top',fontsize=6.8)
    arrow(a,108,204,y,20,'KEEP FIRST STAY')
    disc(a,242,y,30,clip,1.0); a.text(242,y-36,'71,515 first encounters',ha='center',va='top',weight='bold',color=TE,fontsize=7.4)
    arrow(a,280,376,y,20,'ALIVE, NO HOSPICE',6.1)
    disc(a,414,y,30,people,.8); a.text(414,y-36,'69,970 index patients',ha='center',va='top',weight='bold',color=TE,fontsize=7.4); a.text(414,y-47,'6,277 readmitted (8.97%)',ha='center',va='top',fontsize=6.8)
    arrow(a,452,536,y,20,'RANDOM SPLIT')
    for x,t in ((152,'Repeat visits: 30,248\nUnknown gender: 3'),(324,'First stay ended in death\nor hospice: 1,545')):
        elbow(a,[(x,y-12),(x,42)],lw=3,hd=6); a.add_patch(Rectangle((x-50,14),100,26,fc=LT,ec='none')); a.text(x,26.5,t,ha='center',va='center',fontsize=6.3,color='#17444f')
    table(a,545,164,166,[('Proper training',[('Patients','44,780'),'fits the stage models']),('Calibration',[('Patients','11,196'),'sets the early-decision limits']),('Test',[('Patients','13,994'),'held out for testing'])],lh=12,hh=12.5)
    save(f,'cohort')

def fig_flow():
    f,a=canvas(716,330); cx=(92,352,612); yc=262
    for x,t in zip(cx,('T$_0$  REGISTRATION','T$_2$  IN-STAY','T$_3$  DISCHARGE')): pill(a,x,318,124,18,t)
    for x,i,k in zip(cx,(clip,bed,house),(1,1.05,1.1)): disc(a,x,yc+5,32,i,k)
    for s,e in ((132,312),(392,572)): arrow(a,s,e,yc+5,20,'DEFER: WAIT FOR MORE DATA',6.5)
    w=176
    b0=table(a,cx[0]-w/2,218,w,[('New information',['age, sex, race, admission type, source','visits in the prior year']),('Risk',['registration risk  $\\hat p_0$'])],lh=10.5,hh=11)
    b2=table(a,cx[1]-w/2,218,w,[('New information',['diagnoses, medications, first labs']),('Forward projection',['forecast destination  $\\pi_d$','average the discharge risk over it:','$\\tilde p\\ =\\ \\Sigma_d\\ \\pi_d\\,g(x_2,d)$'])],lh=10.5,hh=11)
    b3=table(a,cx[2]-w/2,218,w,[('New information',['actual destination, length of stay','procedure and laboratory counts']),('Risk',['discharge risk  $\\hat p_3$'])],lh=10.5,hh=11)
    yb=112
    def act(x,l,r,t1,t2):
        for dx,c,t,u in ((-45,OR,t1,l),(45,GR,t2,r)):
            a.add_patch(Rectangle((x+dx-43,yb-15),86,30,fc=c,ec='none')); a.text(x+dx,yb+5,t,color='w',weight='bold',fontsize=7,ha='center',va='center'); a.text(x+dx,yb-7,u,color='w',fontsize=7,ha='center',va='center')
    for x,b in zip(cx,(b0,b2,b3)):
        for dx in (-45,45): elbow(a,[(x+dx,b-1),(x+dx,yb+16)],lw=2.2,hd=5)
    act(cx[0],'if $\\hat p_0\\geq\\mu_0$','if $\\hat p_0\\leq\\lambda_0$','ALERT EARLY','CLEAR EARLY'); act(cx[1],'if $\\tilde p\\geq\\mu_2$','if $\\tilde p\\leq\\lambda_2$','ALERT EARLY','CLEAR EARLY'); act(cx[2],'if $\\hat p_3>t$','if $\\hat p_3\\leq t$','ALERT','NO ALERT')
    xm=222; disc(a,xm,50,25,people,.8); a.add_patch(Rectangle((xm-62,4),124,20,fc=LT,ec='none')); a.text(xm,13.5,'CALIBRATION PATIENTS',ha='center',va='center',weight='bold',fontsize=6.9,color='#17444f')
    elbow(a,[(xm-30,46),(cx[0],46),(cx[0],yb-17)]); elbow(a,[(xm+30,46),(cx[1],46),(cx[1],yb-17)])
    a.text(cx[1]+14,46,'set the thresholds $\\lambda_k,\\mu_k$ once, so that on average\nlost recall stays below $\\alpha$ and extra alerts below $\\beta$',va='center',fontsize=7.2)
    save(f,'flow')

def fig_projection():
    B=pd.read_pickle(R+'b_strat.pkl'); J=json.load(open(R+'b_strat.json')); z=np.load(R+'b_strat_proj.npz'); S=pd.read_pickle(R+'e_strat_primary.pkl')
    N={-1:'Other',1:'Home',2:'Short-term hosp.',3:'Skilled nursing',4:'Intermediate care',5:'Other inpatient',6:'Home health',7:'Left AMA',18:'Not mapped',22:'Rehabilitation',23:'Long-term care',25:'Not mapped'}
    te=np.flatnonzero((B.part=='test').values); al,st,sd,pj=S.al.values,S.stage.values,B.sd.values[te],B['proj'].values[te]; thr=J['th']['p3@30']*100; P=[]
    # one patient per action, nearest to the median projected risk of the group
    for t,m in (('Cleared before discharge',(st==1)&~al&(sd>.012)),('Deferred to discharge',(st==3)&(sd>.03)),('Alerted before discharge',(st==1)&al&(sd>.03))):
        c=np.flatnonzero(m); k=c[np.argmin(abs(pj[c]-np.median(pj[c])))]; p,g=z['P'][te[k]],z['G'][te[k]]; o=np.argsort(-p)[:5]
        P.append((t,[N[J['labels'][q]] for q in o],[f'{p[q]*100:.0f}' for q in o],g[o]*100,pj[k]*100))
    f,ax=plt.subplots(1,3,figsize=(7.16,2.35),sharey=True,gridspec_kw={'wspace':.06})
    for a,(t,n,p,tops,pr) in zip(ax,P):
        v=tops; c=[TE]+[LT]*4
        a.bar(range(5),v,.62,color=c)
        a.axhline(thr,color=GY,lw=1,ls=(0,(4,2))); a.axhline(pr,color=OR,lw=1.5); a.set_xlim(-.6,4.6)
        a.set_xticks(range(5),[f'{u} ({w}%)' for u,w in zip(n,p)],rotation=32,ha='right',rotation_mode='anchor'); a.grid(axis='y'); head(a,t)
    ax[0].set_ylim(0,42); ax[0].set_ylabel('Discharge risk (%)')
    a=ax[0]; kw=dict(fontsize=7,va='center')
    a.annotate('Projected risk',(1.5,P[0][4]),(1.15,21),color=OR,weight='bold',arrowprops=dict(arrowstyle='-|>',color=OR,lw=1),**kw)
    a.annotate('Alert threshold (30% capacity)',(-.42,thr),(-.5,31),color='#666',weight='bold',arrowprops=dict(arrowstyle='-|>',color=GY,lw=1),**kw)
    save(f,'projection')

def dots(a,i,m,lo,hi,c,mk='o',ms=5):
    a.plot([lo,hi],[i,i],color=c,lw=1.6,solid_capstyle='round'); a.plot(m,i,mk,color=c,ms=ms)

def fig_ladder():
    d=pd.read_csv(T7+'v7_baselines_and_disposition_ablations.csv').set_index('Model')
    o=[('LACE (3 diagnoses)',None,GY),('Destination only','DischDisp-Only (LR OHE)',YE),('T$_0$ registration','T0 Registration LightGBM',BL),('T$_2$ in-stay','T2 In-Stay LightGBM',BL),('T$_3$ without destination','T3 minus DischDisp (LOS/Procs/Lab)',BL),
       ('T$_2$ + destination','T2 + DischDisp Only',OR),('T$_3$ logistic regression','T3 Discharge LR (Nom-OHE, Iso)',OR),('T$_3$ LightGBM','T3 Discharge LightGBM (OOF-Platt)',OR)]
    f,ax=plt.subplots(1,2,figsize=(7.16,2.3),gridspec_kw={'wspace':.24,'width_ratios':[1.1,1]}); a=ax[0]
    a.axhspan(-.6,2.5,color=OR,alpha=.10,lw=0)
    for i,(l,k,c) in enumerate(o[::-1]):
        m,(lo,hi)=(.1008,(.0941,.1092)) if k is None else (d.loc[k,'Test_PR'],ci(d.loc[k,'PR_CI']))
        dots(a,i,m,lo,hi,c); a.text(hi+.002,i,f'{m+1e-9:.3f}',va='center',fontsize=7,color=c,weight='bold')
    a.text(.0925,1,'models that\nsee the\ndestination',color=OR,fontsize=7,va='center',weight='bold')
    a.set_yticks(range(8),[x[0] for x in o[::-1]]); a.axvline(.0897,color=GY,lw=1,ls=(0,(4,2))); a.text(.0907,7.45,'event rate',color='#666',fontsize=6.6,va='center')
    a.set_xlim(.085,.222); a.set_ylim(-.6,7.8); a.grid(axis='x'); a.set_xlabel('Held-out PR-AUC (95% CI)'); head(a,'(a) Information ladder and ablations')
    s=pd.read_csv(T6+'phase2_cms_disposition_sensitivity.csv'); a=ax[1]; x=np.arange(4)
    a.fill_between(x,s.T2_PR,s.T3_PR,color=OR,alpha=.15,lw=0); a.plot(x,s.T3_PR,'o-',color=OR,ms=5); a.plot(x,s.T2_PR,'s-',color=BL,ms=4.6)
    for i in range(4):
        u=s.T3_PR[i]>s.T2_PR[i]; a.text(i,s.T3_PR[i]+(.005 if u else -.011),f'{s.T3_PR[i]:.3f}',ha='center' if i!=2 else 'left',color=OR,fontsize=7,va='bottom' if u else 'center'); a.text(i,s.T2_PR[i]+(-.008 if u else .007),f'{s.T2_PR[i]+1e-9:.3f}',ha='center',va='center' if u else 'bottom',color=BL,fontsize=7)
    a.text(1.35,.187,'T$_3$ discharge',color=OR,weight='bold'); a.text(-.25,.122,'T$_2$ in-stay',color=BL,weight='bold')
    a.set_xticks(x,['All','No AMA or\nacute transfer','No facility\ntransfer','Home\nonly']); a.set_xlim(-.35,3.35); a.set_ylim(.1,.205); a.set_ylabel('Held-out PR-AUC'); a.grid(axis='y'); head(a,'(b) Discharge gain by subcohort')
    save(f,'ladder')

def fig_calib():
    C=json.load(open(T6+'phase2_smoothed_cal_curves.json')); d=pd.read_csv(T7+'v7_calibration_debiased_CIs.csv').set_index('Model')
    f,ax=plt.subplots(1,2,figsize=(7.16,2.35),gridspec_kw={'wspace':.5}); a=ax[0]
    a.plot([0,35],[0,35],color=GY,lw=1,ls=(0,(4,2)))
    for k,c,mk in (('T3 LightGBM (OOF-Platt)',BL,'o'),('T3 LightGBM (InFold_SMOTE)',OR,'s'),('T3 LR (OHE, Calibrated)',GR,'^')):
        x=np.array(C[k]['pred']); y=np.array(C[k]['obs_smooth']); s=100 if max(x)<=1 else 1; m=x*s<=35; x,y=x[m]*s,y[m]*s
        q=np.unique([np.argmin(abs(x-g)) for g in np.linspace(x.min(),x.max(),13)]); a.plot(x,y,color=c); a.plot(x[q],y[q],mk,color=c,ms=3.4)
        if c==OR: a.fill_between(x,y,x,color=OR,alpha=.13,lw=0)
    a.text(3,29.5,'No resampling + Platt',color=BL,weight='bold'); a.text(3,25.8,'Logistic regression',color=GR,weight='bold'); a.text(20.5,7.3,'SMOTE, raw:\nrisk overstated',color=OR,weight='bold',va='center'); a.text(30.6,29.4,'ideal',color='#666',rotation=36,fontsize=7,ha='center',va='center')
    a.set_xlim(0,35); a.set_ylim(0,35); a.set_xlabel('Predicted risk (%)'); a.set_ylabel('Observed rate (%)'); a.grid(); head(a,'(a) Smoothed calibration at discharge'); a=ax[1]
    o=[('T0 LightGBM (OOF-Platt)','T$_0$',BL),('T2 LightGBM (OOF-Platt)','T$_2$',BL),('T3 LightGBM (Raw)','T$_3$, raw',BR),('T3 LightGBM (OOF-Platt)','T$_3$, Platt',BL),('T3 LR (Nom-OHE, Calib.)','T$_3$, logistic',GR),('T3 LightGBM (InFold SMOTE Raw)','T$_3$, SMOTE raw',OR),('T3 LightGBM (InFold SMOTE+Platt)','T$_3$, SMOTE + Platt',YE)]
    a.axvline(1,color=GY,lw=1,ls=(0,(4,2)))
    for i,(k,l,c) in enumerate(o[::-1]):
        m,lo,hi=ci(d.loc[k,'Slope_95CI']); dots(a,i,m,lo,hi,c); a.text(hi+.015,i,f'{m:.2f}',va='center',fontsize=7,color=c,weight='bold')
    a.set_yticks(range(7),[x[1] for x in o[::-1]]); a.set_xlim(.5,1.35); a.set_ylim(-.6,6.6); a.set_xlabel('Calibration slope (95% CI; ideal = 1)'); a.grid(axis='x'); head(a,'(b) Calibration slope')
    save(f,'calib')

def fig_policy():
    P=pd.read_csv(R+'f_policy.csv'); M=pd.read_csv(R+'g_mondrian.csv')
    f,ax=plt.subplots(1,3,figsize=(7.16,2.45),gridspec_kw={'width_ratios':[1.1,1,1.1],'wspace':.45}); a=ax[0]; L={}
    for nm,c,mk in (('staged, forward',BL,'o'),('staged, point',OR,'s')):
        L[nm]=m=P[P.rule==nm].groupby('alpha')[['early','regret']].mean()*100; a.plot(m.regret,m.early,color=c,marker=mk,ms=4.6)
    g=np.linspace(.9,8.1,80); a.fill_between(g,*[np.interp(g,L[n].regret,L[n].early) for n in L],color=BL,alpha=.14,lw=0)
    a.text(3.1,64,'Forward\nprojection',color=BL,weight='bold',ha='center',va='center'); a.text(6.3,52.5,'Same-stage\nrisk score',color=OR,weight='bold',ha='center',va='center')
    a.set_xlabel('Recall lost by early clearing (pp)'); a.set_ylabel('Resolved before discharge (%)'); a.set_ylim(28,76); a.grid(); head(a,'(a) Decisions and cost'); a=ax[1]
    q=pd.read_pickle(R+'c_strat_valid.pkl'); q=q[q.rule=='T0+T2 forward mean']
    V=[(x*100,*np.percentile(v*100,[97.5,2.5]),v.mean()*100) for x,v in q.groupby('alpha').regret]
    a.fill_between([0,11.5],[0,11.5],[12.5,12.5],color=OR,alpha=.10,lw=0); a.plot([0,11.5],[0,11.5],color=GY,lw=1,ls=(0,(4,2)))
    for x,h,l,m in V: a.plot([x,x],[l,h],color=BL,lw=1.8,solid_capstyle='round'); a.plot(x,m,'o',color=BL,ms=5)
    a.text(3.1,9.6,'above\nthe limit',color=OR,weight='bold',ha='center',va='center'); a.text(7.4,2.3,'mean and\n95% range',color=BL,weight='bold',ha='center',va='center')
    a.set_xlim(0,11.5); a.set_ylim(0,12); a.set_xlabel('Chosen limit $\\alpha$ (pp)'); a.set_ylabel('Realized recall loss (pp)'); a.grid(); head(a,'(b) Guarantee check'); a=ax[2]
    o=[('ageg','<60','Age <60'),('ageg','60-69','Age 60–69'),('ageg','>=70','Age ≥70'),('raceg','Caucasian','Caucasian'),('raceg','AfricanAmerican','African\nAmerican'),('raceg','Other/missing','Other or\nmissing')]
    a.axvspan(5,9,color=OR,alpha=.10,lw=0); a.axvline(5,color=GY,lw=1,ls=(0,(4,2)))
    for i,(u,g,l) in enumerate(o[::-1]):
        r=M[(M.attr==u)&(M.group==g)].iloc[0]; p,q=r.regret_pooled*100,r.regret_group*100
        a.annotate('',(q,i),(p,i),arrowprops=dict(arrowstyle='-|>',color=GY,lw=.9,shrinkA=2,shrinkB=3.5,mutation_scale=7)); a.plot(p,i,'s',color=OR,ms=4.8); a.plot(q,i,'o',color=BL,ms=5)
    a.text(7.5,5.42,'pooled',color=OR,weight='bold',ha='center',va='center'); a.text(3.2,5.42,'per group',color=BL,weight='bold',ha='center',va='center')
    a.set_yticks(range(6),[x[2] for x in o[::-1]]); a.set_xlim(0,9); a.set_ylim(-.6,5.8); a.set_xlabel('Realized recall loss (pp), $\\alpha$ = 5'); a.grid(axis='x'); head(a,'(c) Calibration by group')
    save(f,'policy')

def fig_stages():
    S=json.load(open(R+'e_strat.json')); f,a=plt.subplots(figsize=(3.45,2.05)); cap=[(c,al) for c in (10,20,30) for al in (.02,.05)]
    for i,(c,al) in enumerate(cap[::-1]):
        r=[x for x in S if x['cap']==c and x['alpha']==al][0]; l=0
        for v,co,tc in ((r['s0'],TE,'w'),(r['s2'],LT,'#17444f'),(1-r['early'],CR,INK)):
            a.barh(i,v*100,left=l,color=co,height=.7,edgecolor='w',lw=1); a.text(l+v*50,i-.03,f'{v*100:.0f}',ha='center',va='center',fontsize=7,color=tc,weight='bold'); l+=v*100
    for x,t,c,h in ((.8,'T$_0$ registration',TE,'left'),(46,'T$_2$ in-stay','#4c98a3','center'),(79,'T$_3$ discharge','#8a8365','center')): a.text(x,5.68,t,color=c,weight='bold',ha=h,va='center',fontsize=6.8)
    a.set_yticks(range(6),[f'{c}% cap., $\\alpha$ = {int(al*100)}%' for c,al in cap[::-1]]); a.set_xlim(0,100); a.set_ylim(-.5,6.05); a.set_xlabel('Share of patients (%)'); head(a,'When patients are resolved'); save(f,'stages')

def fig_shift():
    d=pd.read_csv(T6+'phase3_idorder_and_shift_validation.csv')
    o=[('ID-Ordered 80/20 (Earliest->Latest)','Latest 20% by ID'),('LOSGO Held-Out: InternalMedicine','Internal medicine'),('LOSGO Held-Out: Emergency/Trauma','Emergency/trauma'),('LOSGO Held-Out: Family/GeneralPractice','Family/general practice'),('LOSGO Held-Out: Cardiology','Cardiology'),('LOSGO Held-Out: Surgery-General','General surgery')]
    f,a=plt.subplots(figsize=(3.45,2.3))
    for i,(k,l) in enumerate(o[::-1]):
        if i%2==0: a.axhspan(i-.5,i+.5,color=CR,alpha=.55,lw=0)
        for m,c,mk,dy in (('T3 LightGBM (OOF-Platt)',OR,'o',.16),('T0 LightGBM (OOF-Platt)',BL,'s',-.16)):
            r=d[(d.Validation_Design==k)&(d.Model==m)].iloc[0]; lo,hi=ci(r.ROC_CI); dots(a,i+dy,r.ROC_AUC,lo,hi,c,mk,4.6)
    a.text(.566,5.72,'T$_0$ registration',color=BL,weight='bold',ha='center',va='center',fontsize=7); a.text(.668,5.72,'T$_3$ discharge',color=OR,weight='bold',ha='center',va='center',fontsize=7)
    a.set_yticks(range(6),[x[1] for x in o[::-1]]); a.set_ylim(-.5,6); a.set_xlabel('ROC-AUC on the held-out group (95% CI)'); a.grid(axis='x'); head(a,'Held-out groups'); save(f,'shift')

def fig_bench():
    d=pd.read_csv(R+'d_bench.csv').set_index('name'); g=lambda n:[d.loc[n,k] for k in ('roc','roc_lo','roc_hi','pr','pr_lo','pr_hi')]
    o=[('Emi-Johnson & Nkrumah 2025',.667,None),('Moghadam & Jabin 2026 †',.659,.213),('Salim & Ibrahim 2026',.664,.215),('This work, T$_3$ †',*g('all enc, T3, grouped')),('This work, T$_3$ + memory †',*g('all enc, T3+memory, grouped'))]
    f,ax=plt.subplots(1,2,figsize=(7.16,1.75),sharey=True,gridspec_kw={'wspace':.05})
    for a in ax: a.axhspan(-.5,1.5,color=CR,alpha=.6,lw=0)
    for i,r in enumerate(o[::-1]):
        c=(OR,BL)[i] if i<2 else GY
        for j,a in enumerate(ax):
            if len(r)>3: m,lo,hi=r[1+3*j:4+3*j]; dots(a,i,m,lo,hi,c)
            else:
                m=r[1+j]; 
                if m is None: a.text(.2115,i,'PR-AUC not reported',va='center',fontsize=7,color='#666'); continue
                a.plot(m,i,'s',color=c,ms=5)
            a.annotate(f'{m:.3f}',(m,i),xytext=(0,4.5),textcoords='offset points',ha='center',fontsize=7,color=c if i<2 else '#555',weight='bold')
    ax[0].set_yticks(range(5),[r[0] for r in o[::-1]]); ax[0].set_ylim(-.5,4.75); ax[0].set_xlim(.654,.6975); ax[1].set_xlim(.209,.259)
    for a,t in zip(ax,('ROC-AUC','PR-AUC')): a.grid(axis='x'); a.set_xlabel(t)
    head(ax[0],'(a) ROC-AUC'); head(ax[1],'(b) PR-AUC'); save(f,'bench')
for k,v in list(globals().items()):
    if k.startswith('fig_') and (len(sys.argv)<2 or k[4:] in sys.argv[1:]): v()
