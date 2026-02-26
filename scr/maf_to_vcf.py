import gzip, sys, subprocess, py2bit
from pathlib import Path

from tqdm import tqdm

import pandas as pd

def normalise_maf_indel(chrom, pos, ref, alt, variant_type, twobit): 
    chrom_fmt = chrom if chrom.startswith('chr') else f"chr{chrom}"
    
    # Insertions
    if variant_type == 'INS': 
        anchor_pos = pos 
        anchor_base = twobit.sequence(chrom_fmt, anchor_pos-1, anchor_pos)
        if not anchor_base: 
            raise ValueError(f"Missing anchor base at {chrom}:{anchor_pos}")
        new_ref = anchor_base
        new_alt = anchor_base + alt
        assert len(new_alt) == len(alt) + 1
        return anchor_pos, new_ref, new_alt
    
    # Deletions
    if variant_type == 'DEL': 
        deleted = ref
        k = len(deleted)

        ref_deletion = twobit.sequence(chrom_fmt, pos-1, pos+k-1)
        assert deleted == ref_deletion, f"ERROR: Deletion doesn't match reference genome. Reference: {ref_deletion}. MAF: {deleted}"

        anchor_pos = pos - 1
        anchor_base = twobit.sequence(chrom_fmt, anchor_pos-1, anchor_pos)
        
        new_ref = anchor_base + ref
        new_alt = anchor_base
        assert len(new_ref) == len(ref) + 1
        assert twobit.sequence(chrom_fmt, anchor_pos-1, anchor_pos+k) == new_ref
        return anchor_pos, new_ref, new_alt


if __name__ == '__main__':
    assert len(sys.argv) == 4, "Usage: python maf_to_vcf.py <maf_file> <output_directory> <referende.2bit>"

    maf_file = sys.argv[1]
    output_dir = Path(sys.argv[2])
    output_dir.mkdir(exist_ok=True, parents=True)
    reference = py2bit.open(sys.argv[3])

    print('------------ START CONVERSION ------------')
    output = subprocess.check_output(['wc', '-l', maf_file])
    num_lines = int(output.decode().split()[0])

    print(num_lines, "lines in MAF file")

    vcf_header = ["##fileformat=VCFv4.1",
                  "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT"]
    
    sample_entries = {}

    progress = tqdm(total=num_lines, desc='Processing MAF file', unit='line')
    
    with open(maf_file, 'r') as f:
        header = next(f).strip().split('\t')
        for line in f: 
            fields = line.strip().split('\t')  
            record = dict(zip(header, fields))

            sample = record['Donor_ID']

            if sample not in sample_entries:
                sample_entries[sample] = []
            
            chrom = record['Chromosome']
            pos = int(record['Start_position'])
            variant_type = record['Variant_Type']
            ref = record['Reference_Allele']
            alt = record['Tumor_Seq_Allele2']

            if variant_type in ['INS', 'DEL']:
                pos, ref, alt = normalise_maf_indel(chrom, pos, ref, alt, variant_type, reference)
            
            t_alt = int(record['t_alt_count']) if record['t_alt_count'] != 'NA' else 0
            t_ref = int(record['t_ref_count']) if record['t_ref_count'] != 'NA' else 0
            vaf = t_alt / (t_alt + t_ref) if (t_alt + t_ref) > 0 else 0
            
            vcf_entry = f"{chrom}\t{pos}\t.\t{ref}\t{alt}\t.\t.\tVAF={vaf:.4f};T_ALT={t_alt};T_REF={t_ref}\tGT"
            
            sample_entries[sample].append((chrom, pos, vcf_entry))

            progress.update(1)
    
    progress.close()
    
    lengths = [len(entries) for entries in sample_entries.values()]
    print(f"Number of samples: {len(sample_entries)}")
    print(f"Average number of mutations pr sample: {sum(lengths) / len(lengths)}")
    print(f"Max number of mutations pr sample: {max(lengths)}")
    print(f"Min number of mutations pr sample: {min(lengths)}")
    print()

    progress = tqdm(total=len(sample_entries.items()), desc='Writing VCF files', unit='sample')


    def chromosome_sort_key(entry):
        chrom, pos = entry[0], entry[1]

        try:
            n = int(chrom)
        except ValueError:
            n = {'X': 23, 'Y': 24}.get(chrom, 25)
        
        return (n, chrom, pos)
            
    
    for sample, entries in sample_entries.items():

        #Sort entries by chromosome and position
        sorted_entries = sorted(entries, key=chromosome_sort_key)
        sorted_vcf_entries = [entry[2] for entry in sorted_entries]

        output_file = output_dir / f"{sample}.vcf.gz"

        with gzip.open(output_file, 'wt') as f:
            f.write('\n'.join(vcf_header + sorted_vcf_entries))
        
        progress.update(1)
    
    progress.close()

    print('------------ CONVERSION COMPLETE ------------')