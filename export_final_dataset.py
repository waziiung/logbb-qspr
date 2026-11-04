# -*- coding: utf-8 -*-
"""
导出论文 Data and Code Availability 一节所承诺的 570 化合物最终数据集。

输入 : output/{train,val,test}_combined.csv  (由 top10_pipeline.py 生成的划分)
输出 : data/logbb_570_final.csv               compound, SMILES, logBB, split, source_index

用法:  python export_final_dataset.py
"""
import csv
import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(ROOT, "output")
DATA_DIR = os.path.join(ROOT, "data")
os.makedirs(DATA_DIR, exist_ok=True)

SPLITS = [
    ("train", os.path.join(OUT_DIR, "train_combined.csv")),
    ("val", os.path.join(OUT_DIR, "val_combined.csv")),
    ("test", os.path.join(OUT_DIR, "test_combined.csv")),
]

rows = []
for split, path in SPLITS:
    if not os.path.exists(path):
        sys.exit("缺少输入文件: %s" % path)
    with open(path, newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for i, row in enumerate(reader):
            rows.append({
                "compound": row["compound"],
                "SMILES": row["SMILES"],
                "logBB": row["logBB"],
                "split": split,
                "source_index": i,
            })

dest = os.path.join(DATA_DIR, "logbb_570_final.csv")
with open(dest, "w", newline="", encoding="utf-8") as fh:
    writer = csv.DictWriter(fh, fieldnames=["compound", "SMILES", "logBB", "split", "source_index"])
    writer.writeheader()
    writer.writerows(rows)

# 一致性自检
from collections import Counter
cnt = Counter(r["split"] for r in rows)
missing = sum(1 for r in rows if r["logBB"] in ("", None))
print("写出: %s" % dest)
print("总行数: %d  (train=%d, val=%d, test=%d)" % (len(rows), cnt["train"], cnt["val"], cnt["test"]))
print("logBB 缺失: %d" % missing)
if len(rows) != 570:
    print("!! 警告: 行数不是 570，请核对")
if missing:
    print("!! 警告: 存在 logBB 缺失")
