import csv, os
root = "data1"
out = "data1/manifest.csv"
classes = {"real":0,"ai":1}
with open(out,"w",newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["filepath","label","source"])
    for cls,lab in classes.items():
        folder = os.path.join(root,cls)
        if not os.path.exists(folder):
            continue
        for fn in os.listdir(folder):
            if fn.lower().endswith((".jpg",".jpeg",".png")):
                path = os.path.join(folder,fn)
                writer.writerow([path,lab,cls])
print("Manifest saved to", out)
