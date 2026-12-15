import pandas as pd
from intervaltree import Interval, IntervalTree

def load_bed_to_tree(bed_file, label):
    tree_dict = {}
    with open(bed_file) as f:
        for line in f:
            if line.startswith("chr"):
                parts = line.strip().split("\t")
                chrom = parts[0]
                start = int(parts[1])
                end = int(parts[2])
                desc = f"{label}:{chrom}:{start}-{end}"
                if chrom not in tree_dict:
                    tree_dict[chrom] = IntervalTree()
                tree_dict[chrom].add(Interval(start, end, desc))
    return tree_dict

def find_annotation(tree_dicts, chrom, start, end):
    hits_all = []
    for tree in tree_dicts:
        if chrom in tree:
            hits = tree[chrom].overlap(start, end)
            hits_all.extend([iv.data for iv in hits])
    return ';'.join(sorted(hits_all)) if hits_all else '.'

loop_file = './tracks/output/cell/GM12878/analyze/loop/ENCFF041XLP.bedpe'
enhancer_file = './tracks/output/f5/enhancer_result/GM12878_active_enhancers.bed'
promoter_file = './tracks/output/f5/promoter_result/GM12878_promoters.bed'

# 构建enhancer和promoter的IntervalTree
enhancer_tree = load_bed_to_tree(enhancer_file, "enhancer")
promoter_tree = load_bed_to_tree(promoter_file, "promoter")
all_trees = [enhancer_tree, promoter_tree]

output_lines = []
header_lines = []
with open(loop_file) as f:
    for line in f:
        if line.startswith("#"):
            header_lines.append(line.strip())
            continue

        parts = line.strip().split('\t')
        chr1, x1, x2 = parts[0], int(parts[1]), int(parts[2])
        chr2, y1, y2 = parts[3], int(parts[4]), int(parts[5])
        rest = parts[6:]

        anno1 = find_annotation(all_trees, chr1, x1, x2)
        anno2 = find_annotation(all_trees, chr2, y1, y2)

        new_parts = [chr1, x1, x2, anno1, chr2, y1, y2, anno2] + rest

        output_lines.append('\t'.join(map(str, new_parts)))

raw_header = header_lines[0].lstrip("#").strip().split("\t")
new_header = (
    raw_header[:3] + ['anno1'] +
    raw_header[3:6] + ['anno2'] +
    raw_header[6:]
)

with open("./tracks/output/cell/GM12878/analyze/loop/loop_with_enhancer_promoter_annot.bedpe", "w") as out:
    out.write(header_lines[0] + '\n')
    out.write(header_lines[1] + '\n')
    out.write('\t'.join(new_header) + '\n')
    for line in output_lines:
        out.write(line + '\n')
