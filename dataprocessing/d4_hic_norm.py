"""Chromosome-wise Hi-C SVD with explicit provenance (P0 audit; P1 public-space refactor pending)."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import MinMaxScaler


def load(path): return json.loads(Path(path).read_text(encoding="utf-8-sig"))

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--config",default="split.local.json")
    parser.add_argument("--input-root",required=True,help="Root containing cell-line/chromosome_cCRE_matrix.npz")
    parser.add_argument("--output-root",required=True)
    parser.add_argument("--cell-lines",default=None)
    parser.add_argument("--chromosomes",default=None)
    parser.add_argument("--reduce-dims",default="32,64")
    parser.add_argument("--overwrite",action="store_true")
    args=parser.parse_args(); config=load(args.config)
    cells=(args.cell_lines.split(",") if args.cell_lines else config["training_cell_lines"])
    chroms=(args.chromosomes.split(",") if args.chromosomes else config["train_chromosomes"])
    dims=[int(x) for x in args.reduce_dims.split(",")]
    inroot=Path(args.input_root); outroot=Path(args.output_root); outroot.mkdir(parents=True,exist_ok=True); rows=[]
    for cell in cells:
        for chrom in chroms:
            candidates=[inroot/cell/f"{chrom}_cCRE_matrix.npz",inroot/cell/f"{chrom.replace('chr','')}_cCRE_matrix.npz",inroot/f"{cell}/{chrom}_cCRE_matrix.npz"]
            source=next((p for p in candidates if p.exists()),None)
            if source is None:
                rows.append({"cell_line":cell,"chromosome":chrom,"status":"missing","source_path":"","fit_scope":"none"}); continue
            payload=np.load(source,allow_pickle=True); matrix=np.asarray(payload["new_matrix"],dtype=np.float32); matrix=np.log1p(np.clip(matrix,0,None)); cellout=outroot/cell; cellout.mkdir(parents=True,exist_ok=True)
            for dim in dims:
                actual=min(dim,max(1,matrix.shape[0]-1),max(1,matrix.shape[1]-1))
                reducer=TruncatedSVD(n_components=actual,algorithm="randomized",random_state=0); reduced=reducer.fit_transform(matrix); reduced=MinMaxScaler().fit_transform(reduced); target=cellout/f"{chrom}_cCRE_matrix_{actual}d.csv"
                if target.exists() and not args.overwrite: raise FileExistsError(f"Refusing overwrite: {target}")
                pd.DataFrame(reduced).to_csv(target,index=False)
                ev=getattr(reducer,"explained_variance_ratio_",np.array([],dtype=float)); rows.append({"cell_line":cell,"chromosome":chrom,"requested_k":dim,"actual_k":actual,"source_path":str(source),"output_path":str(target),"matrix_rows":int(matrix.shape[0]),"matrix_columns":int(matrix.shape[1]),"explained_variance_sum":float(ev.sum()),"explained_variance_ratio":json.dumps(ev.tolist()),"fit_scope":"unsupervised_chromosome_wise","uses_expression_label":False,"space_status":"chromosome_specific; components_not_claimed_cross_chromosome_comparable","status":"ok"})
    prov=outroot.parent/"results"/"svd_provenance.csv"; prov.parent.mkdir(parents=True,exist_ok=True); pd.DataFrame(rows).to_csv(prov,index=False); print(json.dumps({"records":len(rows),"provenance":str(prov),"note":"P1 required for a shared train-fit/projected SVD space"},ensure_ascii=False,indent=2))

if __name__=="__main__": main()
