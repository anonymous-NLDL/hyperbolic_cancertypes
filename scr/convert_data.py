import argparse, py2bit, sys, os, logging, gzip, h5py 

from tqdm.contrib.concurrent import process_map
from tqdm import tqdm

from pathlib import Path

import matplotlib.pyplot as plt

import numpy as np
import pandas as pd

from utils.data import vcfReader, split_data, save_sample_to_hdf5
from utils.plot import cancertype_colormap

np.random.seed(42)

def count_variants(path): 
    """
    Counts the number of variants in a VCF file.
    """
    opener = gzip.open if path.suffix == ".gz" else open
    count = 0 
    with opener(path, 'rt') as f: 
        for line in f: 
            if line.startswith("#"): 
                continue
            fields = line.rstrip("\n").split()
            if len(fields) < 5: 
                continue
            
            ref, alt = fields[3], fields[4] 
            
            if len(ref) == 1 and len(alt) == 1:
                # Only count SNVs
                count += 1
      
    return count

def get_ID(file: Path) -> str: 
    """
    Extracts the ID from the file name.
    """
    ID = file.stem.replace('.vcf', '') #The files are on the format Path/ID.vcf.gz. This is used to get the ID from the file name.    
    return ID

def process_file(args): 
    """
    """
    file, ID, cancer_type, cancer_class, split, outputdir, reference_file, k, reverse_complement, only_autosomes, position_encoding, bin_size, max_splits, tensor_size = args

    logging.info(f"Processing {ID} on process {os.getpid()}")

    try:
        if not cancer_class is None: 
            class_dict = {'split': 0, split: 0}

        reference = py2bit.open(reference_file)

        vcf = vcfReader(file, 
                        reference,
                        k, 
                        reverse_complement = reverse_complement,
                        target_bin_size=bin_size, 
                        only_autosomes = only_autosomes,
                        position_encoding = position_encoding)

        results = {'length': len(vcf),
                   'cancer_type': cancer_type,
                   'splits_lengths': [], 
                   'split_cancer_types': [],
                   'position_bins': len(vcf.positional_encoding) if position_encoding else None}
        
        mutation_encodings, position_encodings = zip(*vcf) #Unpack the generator

        indices = np.random.permutation(len(mutation_encodings)) #To shuffle the data

        mutation_tensor = np.vstack(mutation_encodings)[indices]
        position_bin_tensor = np.array(position_encodings, dtype=np.int64)[indices] if position_encoding else None

        if split == 'test' or tensor_size == None or len(vcf) <= tensor_size:
            data = {'ID': ID, 'mutation_encoding': mutation_tensor, 'position_encoding': position_bin_tensor, 'cancer_type': cancer_type, 'cancer_class': cancer_class}

            h5_path = os.path.join(outputdir, f'{ID}.h5')
            with h5py.File(h5_path, 'w') as h5f:
                save_sample_to_hdf5(h5f, data, ID)

            if not cancer_class is None:
                class_dict['split'] += 1
                class_dict[split] += 1
            
            results['splits_lengths'].append(len(vcf))
            results['split_cancer_types'].append(cancer_type)
        
        else:
            #Split the data into the total number of whole splits than can be produced
            #If the total number of splits is larger than a cut-off there will only be produced a number of splits that corresponds to the cut-off
            split_indices = np.arange(tensor_size, len(mutation_tensor), tensor_size)
            number_of_splits = min(max_splits, (len(mutation_encodings) // tensor_size))
            mutation_chunks = np.array_split(mutation_tensor, split_indices)[:number_of_splits]
            position_bin_chunks = np.array_split(position_bin_tensor, split_indices)[:number_of_splits] if position_encoding else [None]*number_of_splits

            results['split_cancer_types'].extend([cancer_type]*number_of_splits)
            results['splits_lengths'].extend([len(chunk) for chunk in mutation_chunks])
            
            for i in range(number_of_splits):
                data = {'ID': ID, 'mutation_encoding': mutation_chunks[i], 'position_encoding': position_bin_chunks[i], 'cancer_type': cancer_type, 'cancer_class': cancer_class}
                sample = f'{ID}_{i}'

                h5_path = os.path.join(outputdir, f'{sample}.h5')
                with h5py.File(h5_path, 'w') as h5f:
                    save_sample_to_hdf5(h5f, data, sample)

                if not cancer_class is None:
                    class_dict['split'] += 1
                    class_dict[split] += 1
            
        results['class_info'] = class_dict
        
        return results
    
    except Exception as e:
        print(f"Error converting file {file}: {e}", file=sys.stderr)

def convert_data(reference, data: list, outputdir: str, tensor_size: int, split: str, class_info: dict = None, k: int = 3, reverse_complement: bool = True, 
                 position_encoding: bool = True, only_autosomes: bool = True, bin_size: int = 1000000, max_splits: int = float('inf'), cpus = 1) -> list: 
    """
    Converts the VCF files in the input directory to the desired format and saves them in the output directory.
    """
    assert split in ['train', 'val', 'test'], 'Split must be either train, val or test.'

    lengths = []
    split_lengths = []
    cancer_types = []
    split_cancer_types = []

    converted_files = 0
    
    args_list = [(file, ID, cancer_type, class_info[cancer_type]['class'] if class_info else None,
                  split, outputdir, reference, k, reverse_complement, only_autosomes, 
                  position_encoding, bin_size, max_splits, tensor_size) for (file, ID, _, cancer_type) in data]

    results = process_map(process_file, args_list, max_workers = cpus, chunksize=1, desc=f'Converting files in {split}-set. Saving in {outputdir}', unit='file',)

    for result in results:
        if result: 
            lengths.append(result['length'])
            cancer_types.append(result['cancer_type'])
            split_lengths.extend(result['splits_lengths'])
            split_cancer_types.extend(result['split_cancer_types'])
            converted_files += len(result['splits_lengths'])

            if class_info:
                for k, v in result['class_info'].items():
                    class_info[result['cancer_type']][k] += v
            
            position_bins = result['position_bins']


    print(f"Average number of mutations in converted files: {sum(lengths)/len(lengths)}", file=sys.stderr)
    print(f"Number of files converted: {len(lengths)}. After splitting it totals to {converted_files} files", file=sys.stderr)

    distribution_df = pd.DataFrame({'cancer_type': cancer_types, 'n_mutations': lengths})
    split_distribution_df = pd.DataFrame({'cancer_type': split_cancer_types, 'n_mutations': split_lengths})
    
    return position_bins, distribution_df, split_distribution_df

def set_axis_style(ax, labels, ylabel, xlabel):
    adjusted_positions = np.arange(1, len(labels) + 1) + 0.25 #Shift upward slightly
    ax.set_yticks(adjusted_positions, labels=labels, fontsize=12)
    ax.tick_params(axis='x', labelsize=12)
    ax.set_ylabel(ylabel, fontsize=10, weight='bold')
    ax.set_xlabel(xlabel, fontsize=10, weight='bold')
    ax.set_ylim(0.5, len(labels) + 1.5)
    ax.tick_params(axis='both', which='both', bottom=False, left=False)
    ax.grid(axis='x', linestyle='--', alpha=0.6, zorder = 0) 
    ax.set_axisbelow(True)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

def plot_lengths(distribution_df: pd.DataFrame, outputfile: str, max_mutations:int=None, xlabel:str = None): 
    labels = sorted(distribution_df['cancer_type'].unique(), reverse=True)
    data = [distribution_df[distribution_df['cancer_type'] == label]['n_mutations'].values for label in labels]


    fig, ax = plt.subplots(figsize=(10, len(labels) * 0.6))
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

    plt.savefig(outputfile, bbox_inches='tight', dpi=300)

def plot_cancertypes_multiple(datasets: dict[str, pd.DataFrame], outputfile: str):
    assert 'Training' in datasets.keys()
    
    cancer_types = datasets['Training'].cancer_type.value_counts().index.to_list()
    
    num_datasets = len(datasets)
    bar_width = 0.8 / num_datasets
    x = np.arange(len(cancer_types))

    fig, ax = plt.subplots(figsize=(12, 8))
    colors = ['skyblue', 'lightcoral', 'lightgreen']

    for i, (name, df) in enumerate(datasets.items()):
        counts = df.cancer_type.value_counts().reindex(cancer_types).fillna(0)
        ax.bar(x + i * bar_width, counts.values, width=bar_width, color=colors[i], edgecolor='black', label=name)

    
    ax.set_xticks(x + (num_datasets - 1) * bar_width / 2)
    ax.set_xticklabels(cancer_types, rotation=90)
    ax.set_ylabel('Number of samples', weight='bold')
    ax.set_ylim(0, max(max(df.cancer_type.value_counts().values) for df in datasets.values()) + 10)
    ax.grid(axis='y', linestyle='--', alpha=0.6, zorder = 0)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.legend()

    plt.savefig(outputfile, bbox_inches='tight', dpi=300)
    #plt.savefig(outputfile, format='pdf', bbox_inches='tight')
    


def main(): 
    parser = argparse.ArgumentParser(description='Convert VCF files into tensors to use in the model.')
    parser.add_argument('files', type=argparse.FileType('r'), help='.txt file containing the paths to the VCF files that should be converted.')
    parser.add_argument('-r', '--reference', type = str, help='Path to the reference genome file.')
    parser.add_argument('-m', '--metadata', type = str, help='Path to the metadata file containing the information about the samples. If used to filter the data, all samples in the metadata file must be present in the VCF files.')
    parser.add_argument('-o', '--outputdir', type = str, default='converted_files', help='Path to the directory where the converted files should be saved.')
    parser.add_argument('-k', '--k', type = int, default=3, help='Length of the k-mer.')
    parser.add_argument('-rc', '--reverse_complement', action='store_true', help='Include reverse complement encoding.')
    parser.add_argument('-mt', '--metadata_target', type = str, default='histology_abbreviation', help='The target column in the metadata file to use for cancer type.')
    parser.add_argument('-sc', '--sampleID_column', type = str, default='sample', help='The column in the metadata file containing the sample IDs.')
    parser.add_argument('-a', '--autosomes', action='store_true', help='Only include autosomes.')
    parser.add_argument('-min', '--min_pr_category', type = int, default=20, help='Minimum number of samples in a category to be included. If not filtering is wanted set -min to 0.')
    parser.add_argument('--pos', action='store_true', help='Include position encoding.')
    parser.add_argument('-l', '--tensor_size', type = int, default=None, help='Output size of the encodeings.')
    parser.add_argument('--split', nargs="+", type=float, default=[0.7, 0.1, 0.2], help='Split the data into training, validation and test sets. The numbers should be the fraction of the data that should be in each set.')
    parser.add_argument('--bin_size', type=int, default=1000000, help='Size of the bins for the position encoding.')
    parser.add_argument('--plot', action='store_true', help='Plot the distribution of the cancer types.')
    parser.add_argument('--max_splits', type=int, default=float('inf'), help="Maximum number of splits to make if a sample contains more than '--tensor_size' mutations.")
    parser.add_argument('--cores', type=int, default=1, help='Number of cores to use for the conversion.')

    args = parser.parse_args()

    #Sanity checks of argparser
    if not args.reference:
        parser.error('Reference genome file must be provided.')
    if not Path(args.reference).is_file():
        parser.error('Reference genome file does not exist.')
    
    outputdir = Path(args.outputdir)
    outputdir.mkdir(exist_ok=True, parents=True)

    int_file_list = [Path(line.strip()) for line in args.files]
    file_list = []
    progress = tqdm(total=len(int_file_list), desc="Getting file lengths")
    for file in int_file_list: 
        file_list.append((file, get_ID(file), count_variants(file), None))
        progress.update(1)
    progress.close()

    categories = None   
    class_info = None
    
    if not args.metadata:
        print('Metadata file not provided. Data will be converted without cancer type.')
    if args.metadata:
        if not Path(args.metadata).is_file(): 
            parser.error('Metadata file does not exist.')
        df = pd.read_csv(args.metadata, sep='\t')
        if args.sampleID_column not in df.columns:
            parser.error(f'{args.sampleID_column} not found in metadata file.')
        if args.metadata_target not in df.columns:
            parser.error(f'{args.metadata_target} not found in metadata file.')
        if len(df[args.sampleID_column].unique()) != len(df):
            parser.error('Sample IDs are not unique in metadata file.')
        if df.shape[0] != len(file_list): 
            parser.error('Number of samples in metadata file does not match the number of VCF files')
        
        categories = df[args.metadata_target].value_counts()
        categories = categories[categories >= args.min_pr_category]
        class_info = {categories.index[i]: {'class': i, 'n_samples': categories.iloc[i], 'split': 0, 'train': 0, 'val': 0, 'test': 0} for i in range(len(categories))}

        categories = categories.index
        
        file_list = [(file, ID, n_variants, df[df[args.sampleID_column] == ID][args.metadata_target].iloc[0]) for file, ID, n_variants, _ in file_list if df[df[args.sampleID_column] == ID][args.metadata_target].iloc[0] in categories]

        df = None
    
    if len(args.split) != 3 or int(sum(args.split)) != 1: 
        parser.error('The split option must have three values: training, validation and test fraction.')
    
    files, _, n_variants, cancer_types = zip(*file_list)
    
    train, val, test = split_data(files, cancer_types, n_variants, args.split) 

    distrubutions = {}
    name_dict = {'train': 'Training', 'val': 'Validation', 'test': 'Test'}

    log_path = f'{outputdir}.log'

    logging.basicConfig(filename=log_path,
                        level=logging.INFO,
                        format='[%(asctime)s] %(message)s',
                        datefmt='%Y-%m-%d %H:%M:%S',
                        filemode='a')
    
    tmp_dir = os.environ["TMPDIR"]
    
    for split_name, data in zip(['train', 'val', 'test'], [train, val, test]):
        if len(data) > 0:
            split_outputdir = Path(f'{tmp_dir}/{split_name}')
            split_outputdir.mkdir(exist_ok=True, parents=True)
            files = [file for file in file_list if file[0] in data]
            n_position_bins, distribution, split_distribution = convert_data(reference = args.reference, 
                                                            data = files, 
                                                            outputdir = split_outputdir,
                                                            tensor_size = args.tensor_size,
                                                            split = split_name, 
                                                            class_info = class_info, 
                                                            k = args.k, 
                                                            reverse_complement = args.reverse_complement,
                                                            position_encoding = args.pos,
                                                            only_autosomes = args.autosomes,
                                                            bin_size = args.bin_size, 
                                                            max_splits = args.max_splits, 
                                                            cpus = args.cores)
            
            if args.plot:
                distrubutions[name_dict[split_name]] = (distribution, split_distribution)
    
    print(f"Number of position bins: {n_position_bins}", file=sys.stderr)

    if class_info: 
        df = pd.DataFrame({'class_name': k, 'class_index': v['class'], 'n_samples': v['n_samples'], 'n_samples_after_split': v['split'], 'training_samples': v['train'], 'validation_samples': v['val'], 'test_samples': v['test']} for k, v in class_info.items())
        df.to_csv(outputdir / 'class_info.csv', index=False)

    if args.plot:
        file_name = str(outputdir.name)

        # Plot type distribution for not splitted data on all set 
        plot_cancertypes_multiple({split: data[0] for split, data in distrubutions.items()}, f'Figures/data_distributions/{file_name}_cancer_type_distribution_all.png')
        #plot_cancertypes_multiple({split: data[0] for split, data in distrubutions.items()}, f'Figures/data_distributions/{file_name}_cancer_type_distribution_all.pdf')

        # Plot type distribution for splitted data on training and validation set
        plot_cancertypes_multiple({'Training': distrubutions['Training'][1], 'Validation': distrubutions['Validation'][1]}, f'Figures/data_distributions/{file_name}_cancer_type_distribution_split.png')
        #plot_cancertypes_multiple({'Training': distrubutions['Training'][1], 'Validation': distrubutions['Validation'][1]}, f'Figures/data_distributions/{file_name}_cancer_type_distribution_split.pdf')

        # Plot length distribution after splitting on all sets 
        for split, data in distrubutions.items():
            plot_lengths(data[1], f'Figures/data_distributions/{file_name}_mutation_distribution_{split}.png', xlabel='Number of mutations')


if __name__ == '__main__':
    main()