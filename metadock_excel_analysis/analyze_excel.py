import sys
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
p=Path(sys.argv[1]); out=Path(sys.argv[2]) if len(sys.argv)>2 else Path('results'); out.mkdir(parents=True,exist_ok=True)
d=pd.read_excel(p,sheet_name='PARA PAPER').melt(id_vars=['servidor','entorno','receptor','atomos_receptor','atomos_ligando'],var_name='configuration',value_name='time_s')
keys=['servidor','receptor','configuration']; assert len(d)==384 and not d.duplicated(keys+['entorno']).any() and d.time_s.gt(0).all()
b=d[d.entorno=='Without container'][keys+['time_s']].rename(columns={'time_s':'native_time_s'}); o=d[d.entorno!='Without container'].merge(b,on=keys,validate='many_to_one'); assert len(o)==288
o['overhead_pct']=100*(o.time_s-o.native_time_s)/o.native_time_s; o['absolute_overhead_pct']=o.overhead_pct.abs()
def summarize(g):
 x=g.overhead_pct; a=x.abs(); return pd.Series(dict(n=len(x),mean_signed_pct=x.mean(),mean_absolute_pct=a.mean(),median_absolute_pct=a.median(),q1_pct=x.quantile(.25),q3_pct=x.quantile(.75),iqr_pct=x.quantile(.75)-x.quantile(.25),min_pct=x.min(),max_pct=x.max(),within_1_pct=100*(a<=1).mean(),within_05_pct=100*(a<=.5).mean()))
d.to_csv(out/'aggregate_times.csv',index=False); o.to_csv(out/'individual_overheads.csv',index=False)
s=pd.DataFrame([dict(runtime=k,**summarize(g).to_dict()) for k,g in o.groupby('entorno')]+[dict(runtime='Overall',**summarize(o).to_dict())]); s.to_csv(out/'runtime_summary.csv',index=False)
a=pd.DataFrame([dict(platform=k[0],runtime=k[1],**summarize(g).to_dict()) for k,g in o.groupby(['servidor','entorno'])]); a.to_csv(out/'platform_summary.csv',index=False)
fig,ax=plt.subplots(figsize=(7,3.8)); ax.axhspan(-1,1,color='0.94'); ax.axhline(0,color='0.5',lw=.8); platforms=['Cajal','Torrevieja','Venus','Jupiter'];
for j,(runtime,marker) in enumerate(zip(['Singularity','Docker','Apptainer'],['o','s','^'])):
 z=a[a.runtime==runtime].set_index('platform').loc[platforms]; ax.scatter(np.arange(4)+(j-1)*.12,z.mean_signed_pct,marker=marker,label=runtime)
ax.set_xticks(range(4),platforms); ax.set_ylabel('Mean signed overhead (%)'); ax.legend(frameon=False); fig.tight_layout(); fig.savefig(out/'figure5_descriptive.pdf'); fig.savefig(out/'figure5_descriptive.png',dpi=200); plt.close(fig)
from openpyxl import load_workbook
w=load_workbook(p,data_only=True); v=w['VENUS']; records=[]
for r in range(20,28):
 for m in range(3):
  n=np.array([v.cell(r,11+2*m+i).value for i in range(2)]); t=np.array([v.cell(r,17+2*m+i).value for i in range(2)]); records.append(dict(receptor=v.cell(r,10).value,configuration=f'M{m+1}',native_h2d_ms=n[0],native_d2h_ms=n[1],docker_h2d_ms=t[0],docker_d2h_ms=t[1],combined_overhead_pct=100*(t.sum()-n.sum())/n.sum()))
pd.DataFrame(records).to_csv(out/'transfer_times.csv',index=False)
