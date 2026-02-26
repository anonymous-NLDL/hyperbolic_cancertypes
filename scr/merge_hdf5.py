import h5py, sys
from pathlib import Path
from tqdm import tqdm

def main(): 
	input_dir, output_file = Path(sys.argv[1]), Path(sys.argv[2])

	input_files = list(input_dir.glob('*.h5'))

	with h5py.File(output_file, 'w') as h5_out:
		for sample_file in tqdm(input_files):
			with h5py.File(sample_file, 'r') as h5_in:
				sample_id = list(h5_in.keys())[0] # Assuming each file has one top-level group per sample
				h5_in.copy(sample_id, h5_out, name=sample_id)

if __name__ == "__main__":
	main()