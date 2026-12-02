"""Embed the generated experiment, findings and v1-comparison matrices into docs/matrices.md (sections 3-5)."""
import os
os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import pandas as pd
T='results/analysis/tables/'
def md(df):
    df=df.astype(object).where(df.notna(), "").astype(str).apply(lambda c: c.str.replace("|","/",regex=False).str.replace("\n"," ",regex=False))
    return "| "+" | ".join(df.columns)+" |\n|"+"---|"*len(df.columns)+"\n"+"\n".join("| "+" | ".join(r)+" |" for r in df.values)+"\n"
em=pd.read_csv(T+'experiment_matrix.csv', dtype={"rows/runs":"Int64"})
F=pd.read_csv(T+'findings.csv'); F=F[F.rq!="-"][["rq","hypothesis","experiment","scenario","result","statistic","conclusion"]]
F.columns=["Research question","Hypothesis","Experiment","Condition","Experimental result","Statistical evidence","Interpretation"]
cv=pd.read_csv(T+'comparison_v1.csv')
p='docs/matrices.md'; s=open(p).read().split("\n## 3.")[0].rstrip()+"\n"
s+="\n## 3. Experimental evidence (generated: `results/analysis/tables/experiment_matrix.csv`)\n\n"+md(em)
s+="\n## 4. Scientific findings (generated: `results/analysis/tables/findings.csv`)\n\nLimitations per finding: single-host L2 testbed, synthetic UC3 workload, replayed UC1 traces (see `docs/limitations.md`).\n\n"+md(F)
s+="\n## 5. Comparison with the previous implementation (generated: `results/analysis/tables/comparison_v1.csv`)\n\n"+md(cv)
open(p,'w').write(s)
