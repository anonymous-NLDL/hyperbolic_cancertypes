import os, py2bit, sys

from tqdm import tqdm

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

from utils.data import vcfReader
from utils.plot import cancertype_colormap

def set_axis_style(ax, labels, ylabel, xlabel):
    adjusted_positions = np.arange(1, len(labels) + 1) + 0.25 #Shift upward slightly
    ax.set_yticks(adjusted_positions, labels=labels, fontsize=12)
    ax.tick_params(axis='x', labelsize=11)
    ax.set_ylabel(ylabel, fontsize=10, fontweight='bold')
    ax.set_xlabel(xlabel, fontsize=10, fontweight='bold')
    ax.set_ylim(0.5, len(labels) + 1.5)
    ax.tick_params(axis='both', which='both', bottom=False, left=False)
    ax.grid(axis='x', linestyle='--', alpha=0.6, zorder = 0) 
    ax.set_axisbelow(True)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

def plot_multiple_distributions(data, labels, max_mutations=None, xlabel = None, outputfile = None): 

    fig, ax = plt.subplots(figsize=(8, len(labels) * 0.6))
    parts = ax.violinplot(data, showmeans=False, showmedians=False, showextrema=False, vert=False, side='high', widths=2.2)

    
    order = len(parts['bodies'])
    for pc, label in zip(parts['bodies'], labels):
        pc.set_facecolor(cancertype_colormap[label])
        pc.set_edgecolor('black')
        pc.set_linewidth(0.5)
        pc.set_alpha(1)
        pc.set_zorder(order)
        order -= 1

    set_axis_style(ax, labels, None, xlabel)

    if max_mutations:
        ax.vlines(x=max_mutations, ymin=0.5, ymax=len(labels) + 2, color='black', linestyle='--', linewidth=0.8, zorder = len(labels) + 1)

    if outputfile:
        plt.savefig(outputfile, bbox_inches='tight', dpi=300)

    plt.close()

def plot_cancertype_distribution(cancer_types, outputfile, min_samples=20): 
    
    fig, ax = plt.subplots(figsize=(10, 10))
    ax.bar(cancer_types.index, cancer_types.values, color='skyblue', edgecolor='black', zorder = 2)
    
    ax.tick_params(axis='x', rotation=90)
    ax.vlines(x=np.argmax(cancer_types.to_numpy() < min_samples)-0.5, ymin=0, ymax=max(cancer_types.values)+10, color='black', linestyle='--', linewidth=0.8) 
    ax.set_ylim(0, max(cancer_types.values)+10)
    ax.set_ylabel('Number of samples', fontweight='bold')
    ax.grid(axis='y', linestyle='--', alpha=0.6, zorder = 0)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    
    plt.savefig(outputfile, bbox_inches='tight', dpi=300)
    plt.close()


if __name__ == '__main__':
    #ANALYSE DISTRIBUTOIN OF CANCER TYPES
    assert len(sys.argv) == 4, "Usage: python analyze_dataset.py <file_list> <metadata_file> <reference_genome>"
    file_list, metadata, ref = sys.argv[1], sys.argv[2], sys.argv[3]

    min_pr_class = 20

    ref = py2bit.open(ref)

    with open(file_list, 'r') as f:
        files = [line.strip() for line in f.readlines()]

    metadata = pd.read_csv(metadata, sep='\t')

    progress = tqdm(total=len(files), desc='Reading VCF files', unit='file')

    data = []

    for file in files: 
        sample = os.path.basename(file).replace('.vcf.gz', '')

        if sample not in metadata['sample'].values:
            print(f'Sample {sample} not in metadata, skipping')
            progress.update(1)
            continue

        vcf = vcfReader(file, ref, only_autosomes=True, position_encoding=False)

        cancer_type = metadata[metadata['sample'] == sample]['histology_abbreviation'].iloc[0]
        data.append((sample, len(vcf), cancer_type))

        progress.update(1)
    
    progress.close()

    sample, length, cancer_type = zip(*data)
    df = pd.DataFrame({'ID': sample, 'n_mutations': length, 'cancer_type': cancer_type})
    df.to_csv('Steps/cancer_type_distribution.csv', index=False)

    os.makedirs('Figures', exist_ok=True)

    cancer_types = df.cancer_type.value_counts()
    
    plot_cancertype_distribution(cancer_types, 'Figures/cancer_type_distribution.png', min_samples=min_pr_class)


    ### PLOT DISTRIBUTION OF MUTATION COUNTS PER CANCER TYPE ###
    used_cancer_types = cancer_types.index[cancer_types >= min_pr_class] 
    used_data = [df.loc[df['cancer_type'] == cancer_type]['n_mutations'].tolist() for cancer_type in used_cancer_types]

    plot_multiple_distributions(used_data, used_cancer_types, xlabel='Number of mutations', outputfile='Figures/type_mutations_distribution_violin.png')

    mask = np.isin(used_cancer_types, ['Skin-Melanoma', 'ColoRect-AdenoCA'], invert=True)
    used_cancer_types2 = used_cancer_types[mask]

    idx1, idx2 = (used_cancer_types.tolist().index(ct) for ct in ['Skin-Melanoma', 'ColoRect-AdenoCA'])
    idx1, idx2 = sorted([idx1, idx2])

    data2 = used_data[:idx1] + used_data[idx1+1:idx2] + used_data[idx2+1:]

    plot_multiple_distributions(data2, used_cancer_types2, xlabel='Number of mutations', outputfile='Figures/type_mutations_distribution_violin_no_skinmelanoma+colorect.png', max_mutations=5000)

    used_cancer_types3 = used_cancer_types[~mask]
    data3 = [used_data[idx1], used_data[idx2]]
    
    plot_multiple_distributions(data3, used_cancer_types3, xlabel='Number of mutations', outputfile='Figures/type_mutations_distribution_violin_skinmelanoma+colorect.png')




