#!/bin/bash

BLACKLIST='../DerivedData/encode_blacklist_ensembl_hg19.bed.gz'

# === PCAWG ===
INPUT_DIR_2='../DerivedData/PCAWG'
OUTPUT_DIR_2='../DerivedData/PCAWG_filtered'
mkdir -p "$OUTPUT_DIR_2"

for file in $INPUT_DIR_2/*.vcf.gz; do
	if [[ -f "$file" ]]; then
		base_name=$(basename "$file" .vcf.gz)
		bedtools intersect -v -header -a "$file" -b "$BLACKLIST" | gzip > "$OUTPUT_DIR_2/${base_name}.vcf.gz" 
	fi
done
