import re,sys,numpy as np
rows=[]
for l in open(sys.argv[1]):
    m=re.match(r'\s*(F\d\d)\s+(barcode\d\d)\s+([\d,]+)\s+([\d,]+)\s+(\d+)\s+(\d+)\s+([\d.]+)%\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)',l)
    if m:
        g=m.groups()
        rows.append([g[0],g[1],int(g[2].replace(',','')),int(g[3].replace(',','')),int(g[4]),int(g[5]),float(g[6]),float(g[7]),float(g[8]),float(g[9]),float(g[10])])
print(len(rows))
import json; json.dump(rows,open(sys.argv[2],'w'))
