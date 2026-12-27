from __future__ import annotations
import csv
from pathlib import Path
import numpy as np
class Moments:
 def __init__(self,width=6):
  self.n=0;self.abs=np.zeros(width);self.sq=np.zeros(width);self.maximum=np.zeros(width)
 def update(self,values):
  x=np.asarray(values,dtype=float).reshape(-1,len(self.abs))
  if not np.isfinite(x).all():raise ValueError('Nonfinite values')
  self.n+=len(x);self.abs+=np.abs(x).sum(0);self.sq+=(x*x).sum(0);self.maximum=np.maximum(self.maximum,np.abs(x).max(0))
 def result(self):
  if not self.n:raise ValueError('Empty statistics')
  return dict(mae=(self.abs/self.n).tolist(),rmse=np.sqrt(self.sq/self.n).tolist(),maximum=self.maximum.tolist(),count=self.n)
class CSVWriter:
 def __init__(self,path):
  p=Path(path);p.parent.mkdir(parents=True,exist_ok=True);self.file=p.open('w',newline='',encoding='utf-8');self.writer=None
 def append(self,row):
  if self.writer is None:self.writer=csv.DictWriter(self.file,fieldnames=list(row));self.writer.writeheader()
  self.writer.writerow(row)
 def close(self):self.file.close()
