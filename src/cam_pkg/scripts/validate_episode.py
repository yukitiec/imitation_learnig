#!/usr/bin/env python3
import argparse,csv,json
from pathlib import Path

p=argparse.ArgumentParser(); 
p.add_argument("episode"); 
a=p.parse_args(); 
d=Path(a.episode); 
rows=list(csv.DictReader((d/"data.csv").open()));
assert rows,"empty episode"

for r in rows: 
	assert (d/r["image1_path"]).exists() and (d/r["image2_path"]).exists()

print(
	json.dumps(
		{"episode":str(d),"frames":len(rows),"source":rows[0]["camera_source"],"valid":True},
		indent=2
	)
)
