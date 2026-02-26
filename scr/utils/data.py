import pickle, sys, bisect, os, gzip, os, h5py

import numpy as np

from math import ceil
from collections import defaultdict

import torch
from torch.utils.data import Dataset

if not torch.cuda.is_available():
    from sklearn.model_selection import train_test_split

cur_dir = os.path.dirname(os.path.abspath(__file__))

chromosome_map = {'chr1': 1, 'chr2': 2, 'chr3': 3, 'chr4': 4, 'chr5': 5, 'chr6': 6, 'chr7': 7, 'chr8': 8, 'chr9': 9, 'chr10': 10, 
                  'chr11': 11, 'chr12': 12, 'chr13': 13, 'chr14': 14, 'chr15': 15, 'chr16': 16, 'chr17': 17, 'chr18': 18, 'chr19': 19, 'chr20': 20, 
                  'chr21': 21, 'chr22': 22,  'chrX': 23, 'chrY': 24
                  }

def reverse_complement(sequence: str) -> str: 
    """
    Returns the reverse complement of a DNA sequence. 

    Parameters:
    - sequence (str): the DNA sequence

    Returns:
    - str: the reverse complement of the sequence
    """
    complement = {'A': 'T', 'C': 'G', 'G': 'C', 'T': 'A'}
    return ''.join(complement[base] for base in reversed(sequence))

class GenomeBinner: 
    """
    Class to bin the reference genome into bins of a target size.
    """
    _valid_chromosomes = [f'chr{i}' for i in range(1, 23)]
    
    def __init__(self, ref, target_bin_size: int = 1000000, only_autosomes = False) -> None:
        """
        Initialize the GenomeBinner class.
        Parameters:
        - ref (py2bit file): the reference genome
        - target_bin_size (int): the target bin size for the binned genome
        """
        self.reference = ref
        self.only_autosomes = only_autosomes
        self.target_bin_size = target_bin_size
        self.chrom_sizes = self.reference.chroms()
        self.bins = None
    
    def _calculate_bins(self): 
        """
        Calculate the bins for the reference genome and store them in the bins attribute.
        This method is called once during the first access of bins.
        """
        bins = {}
        for chrom, size in self.chrom_sizes.items():
            if self.only_autosomes and chrom not in self._valid_chromosomes: 
                continue
            bins[chrom] = self._split_chromosome(size)
        
        bins = {chrom:bins[chrom] for chrom in sorted(list(bins.keys()), key=lambda x: int(x.replace('chr', '')))}

        self.bins = bins
    
    def get_bins(self): 
        """
        Return the pre-calculated bins. If not calculated, trigger the calculation. 
        """
        if self.bins is None: 
            self._calculate_bins()
        return self.bins
    
    def _split_chromosome(self, chrom_size: int) -> list: 
        """
        Split a single chromosome into bins of approximately the target size. 

        Parameters:
        - chrom_size (int): the size of the chromosome

        Returns: 
        - A list of bin start positions
        """
        # Determine the number of bins for the chromosome 
        num_bins = ceil(chrom_size / self.target_bin_size)

        #Adjust the bin size to split evenly 
        adjusted_bin_size = chrom_size // num_bins
        remainder = chrom_size % num_bins

        bins = []
        start = 0

        for i in range(num_bins):
            bins.append((start))
            start += adjusted_bin_size + (1 if i < remainder else 0)
        
        return bins
    
    def __len__(self): 
        return sum(len(bins) for bins in self.get_bins().values())
    
    def find_bin(self, chrom: str, pos: int):
        """
        Uses binary search to find the bin that contains the given position.

        Parameters:
        - chrom (str): the chromosome
        - pos (int): the position

        Returns:
        - int: start position of the bin
        """ 
        bins = self.get_bins()[chrom]
        idx = bisect.bisect_right(bins, pos) - 1

        #Check that the position is within the bin
        if idx >= 0 and (bins[idx] <= pos < bins[idx+1] if idx < len(bins)-1 else bins[idx] <= pos): 
            return bins[idx]

        else:
            raise ValueError(f"Position {pos} is not within any bin in chromosome {chrom}")

class PositionalEncoding:
    def __init__(self, ref, target_bin_size: int = 1000000, only_autosomes = False) -> None:
        self.binner = GenomeBinner(ref, target_bin_size, only_autosomes)
        self.encoding = self.make_encoding(self.binner)

    def make_encoding(self, binner: GenomeBinner) -> dict:
        """
        """
        cummulative_index = 0 
        encoding = {}

        for chrom, bins in binner.get_bins().items():
            for start in bins:
                encoding[(chrom, start)] = cummulative_index
                cummulative_index += 1
        
        return encoding

    def encode(self, chrom: str, pos: int) -> int: 
        bin_start = self.binner.find_bin(chrom, pos)
        return self.encoding[(chrom, bin_start)]
    
    def __len__(self):
        return len(self.encoding)

class MutationEncoding:
    alphabet = {'A': 0, 'C': 1, 'G': 2, 'T': 3}

    def _onehot(self, key: str, dim: int = 4) -> np.ndarray:
        vec = np.zeros(dim)
        vec[self.alphabet[key]] = 1
        return vec
    
    def encode(self, sequence: str) -> np.ndarray:
        """
        Encode a sequence using the onehot encodings.
        Will return a flattened tensor of the k-mer context around the variant one-hot encoded.
        The order of the outputted thensor will be: reference k-mer (with nucleotides that mutates) + alternative allele 

        Parameters:
        - sequence (str): the sequence to encode. Should be in a string with the reference k-mer first, the last one bases being the alternative allele(s).

        Returns:
        - np.ndarray: a flattened tensor of the one-hot encoded sequence
        """
        assert len(sequence) % 2 == 0, "Sequence length must be odd and contain reference allele." # Sequence should be a string of kmer + alt
        assert all(base in self.alphabet for base in sequence), f"Invalid base in sequence: {sequence}"

        return np.concatenate([self._onehot(nucl) for nucl in sequence]) 
    

class vcfReader: 
    """
    Class to read a VCF file and return the values needed for the model.
    Finds the sequence around the variant and the genomic position bin that contains the variant.
    """
    def __init__(self, file: str, ref, k: int = 3, reverse_complement: bool = True, target_bin_size: int = 1000000, only_autosomes: bool = False, position_encoding: bool = False) -> None:
        """
        Initialize the vcfReader class.

        Parameters:
        - file (str): the path to the VCF file
        - ref: the reference genome in py2bit format
        - k (int): the size of the k-mer context containing the variant
        - reverse_complement (bool): whether to return the reverse complement of the sequence (default: True)
        - target_bin_size (int): the target bin size for the binned genome (default: 1000000)
        - only_autosomes (bool): whether to only consider autosomes (default: False)
        - position_encoding (bool): whether to return the position encoding (default: False)
        """
        if os.path.splitext(file)[1] == '.gz':
            with gzip.open(file, 'rt') as f: 
                self.file = f.readlines()
        else:
            with open(file, 'r') as f: 
                self.file = f.readlines()

        self.ref = ref
        self.ref_chrom_lengths = ref.chroms()
        self.radius = (k - 1) // 2
        self.reverse_complement = reverse_complement
        self.position = position_encoding
        self.only_autosomes = only_autosomes 
        self.kmer_dim = (k+1) * 4  # Each nucleotide is one-hot encoded into 4 dimensions
        
        self.mutation_encoding = MutationEncoding() 
        self.positional_encoding = PositionalEncoding(ref, target_bin_size, only_autosomes)
        
        self.valid_variants = self._get_valid_variant()
        self._index = 0
    
    def _get_valid_variant(self): 
        valid_variants = []
        for line in self.file: 
            if line[0] == '#':  # Skip header lines
                continue

            fields = line.split()
            chrom, pos, _, ref, alt = fields[:5]
            pos = int(pos)
            
			# Allow only SNVs 
            if len(ref) != len(alt) and len(ref) != 1:
                continue
            
            #Make sure that the chromosome is in the correct format to match the reference genome
            if not chrom.startswith('chr'):
                chrom = f'chr{chrom}'
            
            if self.only_autosomes and chrom not in GenomeBinner._valid_chromosomes:
                continue

            if chrom not in chromosome_map:
                continue 

            if self.validate_variant(chrom, pos, ref, alt, line):
                valid_variants.append((chrom, pos, ref, alt, line))
        
        return valid_variants
    
    def _reset_iterator(self):
        self._index = 0

    def set_k(self, k: int): 
        self.radius = (k - 1) // 2
        self.mutation_encoding = MutationEncoding()
        self.valid_variants = self._get_valid_variant()
        self._reset_iterator()
    
    def validate_variant(self, chrom: str, pos: int, ref: str, alt: str, line: str) -> bool: 
        """
        Validate a variant to check if it is a valid SNV.

        Parameters:
        - chrom (str): the chromosome
        - pos (int): the position
        - ref (str): the reference allele
        - alt (str): the alternate allele
        - line (str): the line from the VCF file

        Returns:
        - bool: True if the variant is valid, False otherwise
        """
        
        # Checks for all 
        if chrom not in self.ref_chrom_lengths:
            print(f"WARNING: Chromosome {chrom} not found in reference genome. Skipping line.", line.strip(), file=sys.stderr)
            return False
        
        if 'N' in ref or 'N' in alt:
            #print("WARNING: Reference or alternate allele contains N. Skipping line.", line.strip(), file=sys.stderr)
            return False
        
        if ref != self.ref.sequence(chrom, pos-1, pos+(len(ref)-1)): 
            print("WARNING: Reference allele does not match reference genome. Skipping line.", line.strip(), file=sys.stderr)
            return False
        
        # Checks for SNV only
        if len(ref) != len(alt):
            #print("WARNING: Only SNVs are supported. Skipping line.", line.strip(), file=sys.stderr)
            return False
            
        if len(ref) > 1:
            #print("WARNING: Only SNVs are supported. Skipping line.", line.strip(), file=sys.stderr)
            return False
            
        if pos < self.radius or pos+self.radius > self.ref_chrom_lengths[chrom]: 
            #print("WARNING: Variant is too close to the chromosome boundary. Skipping line.", line.strip(), file=sys.stderr)
            return False
            
        if 'N' in self.ref.sequence(chrom, pos-1-self.radius, pos+self.radius): 
            #print("WARNING: Reference sequence contains N. Skipping line.", line.strip(), file=sys.stderr)
            return False    
            
        return True
    
    def process_variant(self, chrom: str, pos: int, ref: str, alt: str, line: str) -> tuple:
        """
        Process a variant to return the sequence around the variant and the position bin that contains the variant.
        """
        position_encoding  = None 
        
        # Process the variant
        sequence = self.ref.sequence(chrom, pos-1-self.radius, pos+self.radius)

        # Create sequence with the variant 
        if sequence[self.radius] in ['G', 'A'] and self.reverse_complement: 
            sequence, alt = reverse_complement(sequence), reverse_complement(alt)
        
        sequence = sequence + alt
        mutation_encoding = self.mutation_encoding.encode(sequence)
        
        if self.position:
            position_encoding = self.positional_encoding.encode(chrom, pos)
        
        return mutation_encoding, position_encoding

    def __next__(self): 
        while self._index < len(self.valid_variants):
            chrom, pos, ref, alt, line = self.valid_variants[self._index]
            self._index += 1

            
            out = self.process_variant(chrom, pos, ref, alt, line)
            if out is None:
                continue

            # Out is (mutation_encoding, position_encoding)
            return out
        
        raise StopIteration
        
    def __iter__(self):
        self._reset_iterator()
        return self
    
    def __getitem__(self, idx): 
        if isinstance(idx, int):
            if idx >= len(self.file) or idx < 0:
                raise IndexError("Index out of range")
            
            chrom, pos, ref, alt, line = self.valid_variants[idx]
            out = self.process_variant(chrom, pos, ref, alt, line)
            # if valid variant out is (mutation_encoding, position_encoding)

            if out is None: 
                return None 
            
            return out
    
    def __len__(self):
        return len(self.valid_variants)

    def variant_positions(self) -> list:
        """
        Return a list of variant positions in the format (chromosome, position).
        """
        return [(chrom, pos) for chrom, pos, _, _, _ in self.valid_variants]


### SUPPORT FUNCTIONS AND CLASSES FOR DATA LOADING ###

def split_data(file_list: list, labels: list, mutation_counts: list, split: list, n_bins: int = 3) -> tuple: 
    """
    Split the data into training, validation and test sets.
    The split is stratified based on the labels.

    Parameters:
    - file_list (list): a list of file paths
    - labels (list): a list of labels for the file paths
    - split (list): a list of fractions for the training, validation and test sets

    Returns:
    - tuple: a tuple of lists with the file paths for the training, validation and test sets
    """
    assert sum(split) == 1, "The split fractions must sum to 1."
    assert len(split) == 3, "The split list must have three values: training, validation and test fraction."

    labels = np.array(labels)
    mutation_counts = np.array(mutation_counts)
    file_list = np.array(file_list)

    # Compute the minimum class size (min 2 pr. final split)
    min_class_split = int(np.ceil(2 / (min(split))))

    groups = defaultdict(list)
    for i, lab in enumerate(labels): 
        groups[lab].append(i)

    # Per-type bin assignment
    per_type_bins = np.zeros(len(labels), dtype=int)

    for lab, idxs in groups.items(): 
        idxs = np.array(idxs)
        counts = mutation_counts[idxs]

        if len(counts) <= min_class_split*n_bins: 
            per_type_bins[idxs] = 0
            continue
        
        # Compute type-specific quantiles 
        qs = np.quantile(counts, np.linspace(0, 1, n_bins+1))
        # Digitize using interior quantiles 
        per_type_bins[idxs] = np.digitize(counts, qs[1:-1], right=True)

    # Construct composite stratification label 
    # Format: <cancer_type>__bin<id>
    composite_labels = np.array([f"{lab}_bin{b}" for lab, b in zip(labels, per_type_bins)])

    print(f"Splitting data into {split[0]*100:.2f}% training, {split[1]*100:.2f}% validation and {split[2]*100:.2f}% test sets.", file=sys.stderr)

    train_files, temp_files, _, temp_labels = train_test_split(file_list, composite_labels, train_size=split[0], random_state=42, stratify=labels)

    test_size = split[2] / (split[1] + split[2]) #Get the fraction of the test set
    val_files, test_files, _, _ = train_test_split(temp_files, temp_labels, test_size=test_size, random_state=42, stratify=temp_labels)

    return train_files, val_files, test_files

def save_sample_to_hdf5(h5, results, sample):

    grp = h5.create_group(sample)

    for name in ['mutation_encoding', 'indel_encoding', 'variant_type', 'position_encoding', 'rmd_encoding', 'region_encoding', 'GROVER']:
        value = results[name]
        if value is not None: 
            grp.create_dataset(name, data=value)
    
    grp.create_dataset('cancer_class', data=results['cancer_class'], dtype='i8')
    grp.create_dataset('cancer_type', data=results['cancer_type'], dtype=h5py.string_dtype())
    grp.create_dataset('ID', data=results['ID'], dtype=h5py.string_dtype())

class PCAWG_Dataset(Dataset):
    def __init__(self, h5_file: str, sample_ids = None, return_labels: bool = False, max_length: int = None) -> None:
        self.h5 = h5py.File(h5_file, 'r')
        self.sample_ids = list(self.h5.keys()) if sample_ids is None else sample_ids
        self.return_labels = return_labels
        self.max_length = max_length

        self.subsampled = 0
    
    def __len__(self):
        return len(self.sample_ids)
    
    def __getitem__(self, idx: int) -> tuple:
        grp = self.h5[self.sample_ids[idx]]
        dset = grp['mutation_encoding']

        if self.max_length is not None:
            if dset.shape[0] > self.max_length:
                self.subsampled += 1
            dset = dset[:self.max_length]
        else: 
            dset = dset[()]

        if self.return_labels: 
            return torch.from_numpy(dset).type(torch.float32), torch.tensor(grp['cancer_class'][()]), grp['ID'][()].decode('utf-8')
        else:
            return torch.from_numpy(dset).type(torch.float32), torch.tensor(grp['cancer_class'][()])


     