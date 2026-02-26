import os
from itertools import product
from decimal import Decimal

from gwf import Workflow, AnonymousTarget

def prepare_data(): 
    """
    Prepare the data for the workflow. This function is used to create the initial data files and directories.
    """
    inputs = []
    outputs = ['../DerivedData/filtered_filelist.txt',
               '../DerivedData/filtered_metadata.tsv',]
    options = {'memory': '16g', 'walltime': '24:00:00'} 
    spec = """echo "Job ID $SLURM_JOB_ID"

    echo "Filtering PCAWG data"
    awk -F'\t' 'NR==1 {for (i=1;i<=NF;i++) h[$i]=i; print; next} ($h["i_NumCallers"]>=2) && ($h["i_LOWSUPPORT"]=="" || $h["i_LOWSUPPORT"]=="False" || $h["i_LOWSUPPORT"]=="NA") && ($h["i_OXOGFAIL"]=="" || $h["i_OXOGFAIL"]=="False" || $h["i_OXOGFAIL"]=="NA") && ($h["i_REMAPFAIL"]=="" || $h["i_REMAPFAIL"]=="False" || $h["i_REMAPFAIL"]=="NA")' /home/mari256s/PCAWG/oct_2016/October_2016_whitelist_2583.snv_mnv_indel.maf > filtered.maf
    python scr/maf_to_vcf.py filtered.maf ../DerivedData/PCAWG PrimaryData/hg19.2bit
    rm filtered.maf

    echo "Filtering ENCODE blacklist"
    chmod +x bash/filter_blacklist.sh
    bash/filter_blacklist.sh

    echo "Make metadata and filelist for PCAWG"
    python scr/metadata.py ../DerivedData/PCAWG_filtered ../DerivedData/filtered
    """
    return AnonymousTarget(inputs=inputs, outputs=outputs, options=options, spec=spec)

def analyze_dataset(metadata = '../DerivedData/filtered_metadata.tsv', file_list = '../DerivedData/filtered_filelist.txt', ref = 'PrimaryData/hg19.2bit'):
    inputs = [metadata, file_list, ref]
    outputs = ['Steps/cancer_type_distribution.csv', 'Figures/cancer_type_distribution.png', 'Figures/type_mutations_distribution_violin.png', 
               'Figures/type_mutations_distribution_violin_no_skinmelanoma+colorect.png', 'Figures/type_mutations_distribution_violin_skinmelanoma+colorect.png']
    options= {}
    spec = """echo "Job ID $SLURM_JOB_ID"

    python scr/analyze_dataset.py {file_list} {metadata} {ref}
    """.format(file_list=file_list, metadata=metadata, ref=ref)
    return AnonymousTarget(inputs=inputs, outputs=outputs, options=options, spec=spec)

def convert_data(k, files: str, metadata, outputdir, split: list = [0.7, 0.1, 0.2], l=5000, min = 20, autosomes = True, rc = True, bin_size = 1000000, max_splits = 10, pos=False, sample_id_column = 'sample', cores = 1, time = '18:00:00', memory=8):    
    """
	Convert the data for the workflow. This function is used to convert raw data files into a format suitable for analysis.
	"""
    inputs = [files]
    outputs = [os.path.join(outputdir, 'train.h5'),
               os.path.join(outputdir, 'val.h5'),
                os.path.join(outputdir, 'test.h5'),
               os.path.join(outputdir, 'class_info.csv')]
    options = {'memory': f'{memory*cores}g', 'walltime': time, "cores":cores}

    spec = """echo "Job ID $SLURM_JOB_ID"
    python scr/convert_data.py {files} -r PrimaryData/hg19.2bit -m {metadata} -o {outputdir} -k {k}{rc}{autosomes} -min {min}{pos} -l {l} --split {split} --bin_size {bin_size} --plot --max_splits {max_splits} --cores {cores}

    echo "MERGE HDF5 FILES"
    python scr/merge_hdf5.py $TMPDIR/train {outputdir}/train.h5
    python scr/merge_hdf5.py $TMPDIR/val {outputdir}/val.h5
    python scr/merge_hdf5.py $TMPDIR/test {outputdir}/test.h5
    """.format(files=files, metadata=metadata, outputdir=outputdir, k=k, 
               rc = ' -rc' if rc else '', autosomes= ' -a' if autosomes else '', min=min, pos = ' --pos' if pos else '',
               l=l, split=' '.join(str(s) for s in split), bin_size = bin_size, max_splits = max_splits, cores = cores)
    return AnonymousTarget(inputs=inputs, outputs=outputs, options=options, spec=spec)


def train_model(data_path, output_dir, k=7, epochs=500, lr_encoder=1e-3, lr_prototypes=1e-2, step_size=50, gamma=0.8, pseudo_batch=1, lr_decay=True, plot_embeddings=True, patience=15,
                dropout=0.1, n_head=4, n_layer=1, embed_dim=512, euclidean_dim=128, clipping_r=3.0,
                hyperbolic=True, c=0.05, temperature=1.0, prototype_type='random', r=3.0, clipping=True):
    inputs = [f'{data_path}/train.h5', f'{data_path}/val.h5', f'{data_path}/class_info.csv']
    outputs = [f'{output_dir}/best_model.pth', f'{output_dir}/training_history.csv']
    options = {'memory': '16g', 'walltime': '168:00:00', 'gres':'gpu:1', 'queue':'gpu'}
    spec = """echo "Job ID $SLURM_JOB_ID"

    CONDA_BASE=$(conda info --base)
    source $CONDA_BASE/etc/profile.d/conda.sh
    conda activate hyperbolic-gpu

    nvidia-smi -L 
    export LD_LIBRARY_PATH=/usr/local/cuda/lib64:$LD_LIBRARY_PATH
    nvcc --version
    export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

    echo "Copy data to TMPDIR"
    cp -a {data_path} $TMPDIR/data

    python scr/training.py  --output_dir {output_dir} --k {k} --epochs {epochs} --lr_encoder {lr_encoder} --lr_prototypes {lr_prototypes} --step_size {step_size} --gamma {gamma} --pseudo_batch {pseudo_batch}{lr_decay}{plot}{patience} --dropout {dropout} --n_head {n_head} --n_layer {n_layer} --embed_dim {embed_dim} --euclidean_dim {euclidean_dim}{hyperbolic} --c {c} --temperature {temperature} --prototype_type {prototype_type} --r {r}{clipping} --clipping_r {clipping_r}
    """.format(
        data_path=data_path, output_dir=output_dir, k=k, epochs=epochs,
        lr_encoder=lr_encoder, lr_prototypes=lr_prototypes, step_size=step_size,
        gamma=gamma, pseudo_batch=pseudo_batch, lr_decay=' --lr_decay' if lr_decay else '',
        plot=' --plot' if plot_embeddings else '', patience=f' --patience {patience}' if patience is not None else '',
        dropout=dropout, n_head=n_head, n_layer=n_layer, embed_dim=embed_dim, euclidean_dim=euclidean_dim,
        hyperbolic=' --hyperbolic' if hyperbolic else '', c=c, temperature=temperature,
        prototype_type=prototype_type, r=r, clipping=' --clipping' if clipping else '', clipping_r=clipping_r
    )
    return AnonymousTarget(inputs=inputs, outputs=outputs, options=options, spec=spec)

def training_comparison(): 
    inputs = ['data/7mer/train.h5', 'data/7mer/val.h5', 'data/7mer/class_info.csv', 'Steps/euclidean_model/best_model.pth']
    outputs = ['Figures/training_comparison_loss.png', 'Figures/training_comparison_accuracy.png', 'Figures/training_comparison_gradient_layer.png']
    options = {'memory': '16g', 'walltime': '100:00:00', 'gres':'gpu:1', 'queue':'gpu'}
    spec = """echo "Job ID $SLURM_JOB_ID"

    CONDA_BASE=$(conda info --base)
    source $CONDA_BASE/etc/profile.d/conda.sh
    conda activate hyperbolic-gpu

    nvidia-smi -L 
    export LD_LIBRARY_PATH=/usr/local/cuda/lib64:$LD_LIBRARY_PATH
    nvcc --version
    export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

    echo "Copy data to TMPDIR"
    cp -a data/7mer/ $TMPDIR/data

    python scr/training_stability_experiment.py
    """
    return AnonymousTarget(inputs=inputs, outputs=outputs, options=options, spec=spec)


def prototype_comparison(): 
    inputs = ['data/7mer/train.h5', 'data/7mer/val.h5', 'data/7mer/class_info.csv', 'Steps/euclidean_model/best_model.pth']
    outputs = ['Figures/prototype_comparison_loss.png', 'Figures/prototype_comparison_accuracy.png']
    options = {'memory': '16g', 'walltime': '60:00:00', 'gres':'gpu:1', 'queue':'gpu'}
    spec = """echo "Job ID $SLURM_JOB_ID"

    CONDA_BASE=$(conda info --base)
    source $CONDA_BASE/etc/profile.d/conda.sh
    conda activate hyperbolic-gpu

    nvidia-smi -L 
    export LD_LIBRARY_PATH=/usr/local/cuda/lib64:$LD_LIBRARY_PATH
    nvcc --version
    export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

    echo "Copy data to TMPDIR"
    cp -a data/7mer/ $TMPDIR/data

    python scr/prototype_experiment.py
    """
    return AnonymousTarget(inputs=inputs, outputs=outputs, options=options, spec=spec)


def make_cv_split(output, input_file, metadata = '../DerivedData/combined_metadata.tsv', k_folds=5): 
    inputs = [input_file] 
    outputs = [f"{output}/{fold}_train.txt" for fold in range(1, k_folds+1)]
    options = {'memory': '16g', 'walltime': '1:00:00'} 
    spec = """echo "Job ID $SLURM_JOB_ID"

    python scr/split_data_nested.py --data {input_file} --output_dir {output} --metadata {metadata} --k_folds {k_folds}
    """.format(input_file=input_file, output=output, metadata=metadata, k_folds=k_folds)
    return AnonymousTarget(inputs=inputs, outputs=outputs, options=options, spec=spec)

def hyperparameter_search(subfolder, cv_names, cv_name_func, input_dir, data_dir, parameters: list, k_folds = 5, epochs=150, patience=10, k=7, hyperbolic=True, clipping=True, lr_decay=True): 
    """
    Performing hyperparameter search using nested cross-validation. 
    This function generates the commands for running the nested cross-validation with different hyperparameters and collects the results.
    Works only for same lr for encoder and prototypes.
    """
    jobs = []
    for params in parameters:
        name = cv_name_func(params)
        cmd = f"python scr/nested_CV.py -s {subfolder} -n {name} -i {input_dir} --k_folds {k_folds} --epochs {epochs} --patience {patience} --k {k} --lr_encoder {params['lr']} --lr_prototypes {params['lr']} --step_size {params['step_size']} --gamma {params['gamma']}{' --lr_decay' if lr_decay else ''} --embd_dim {params['embd_dim']} --euclidean_dim {params['euclidean_dim']} --dropout {params['dropout']} --n_head {params['n_head']} --n_layer {params['n_layer']}{' --hyperbolic' if hyperbolic else ''} --c {params['c']} --r {params['r']} --temperature {params['temperature']}{' --clipping' if clipping else ''}"
        cv_names.append('Steps/{subfolder}/{name}_results.csv'.format(subfolder=subfolder, name=name)) 
        jobs.append((cmd, name))

    command_block = "\n".join([cmd for cmd, _ in jobs])
    inputs = [f'{input_dir}/{fold}_train.txt' for fold in range(1, k_folds+1)]
    outputs = [f'Steps/{subfolder}/{cv_name}_results.csv' for _, cv_name in jobs]
    options = {'memory': '16g', 'walltime': '168:00:00', 'gres':'gpu:1', 'queue':'gpu'}
    spec = """echo "Job ID $SLURM_JOB_ID"
    
    CONDA_BASE=$(conda info --base)
    source $CONDA_BASE/etc/profile.d/conda.sh
    conda activate hyperbolic-gpu

    nvidia-smi -L
    export LD_LIBRARY_PATH=/usr/local/cuda/lib64:$LD_LIBRARY_PATH
    nvcc --version
    export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

    echo "Copy data to TMPDIR"
    cp -a {data_dir} $TMPDIR/data

    echo "Running hyperparameter search"
    {command_block}
    """.format(data_dir=data_dir, command_block=command_block)
    return AnonymousTarget(inputs=inputs, outputs=outputs, options=options, spec=spec)

def collect_cv(files, output): 
    inputs = files
    outputs = [f'Figures/{output}_loss.png', f'Figures/{output}_accuracy.png',
               f'Results/{output}_loss.csv', f'Results/{output}_accuracy.csv']
    options = {}
    spec = """echo "Job ID $SLURM_JOB_ID"

    python scr/collect_nested_CV.py {output} {files}
    """.format(files=' '.join(files), output=output)
    return AnonymousTarget(inputs=inputs, outputs=outputs, options=options, spec=spec)

def evaluate_model(model_path, data_path, model_name, parameters: dict, max_length=100_000, n_classes=26, memory=128):
    inputs = [model_path, f'{data_path}/test.h5', f'{data_path}/class_info.csv']
    outputs = [f'Results/{model_name}_test_predictions.csv', f'Results/{model_name}_test_metrics.txt', f'Results/{model_name}_per_class_metrics.csv', f'Figures/{model_name}_heatmap.png', f'Figures/{model_name}_ROC_curve.png', f'Figures/{model_name}_PR_curve.png', f'Figures/{model_name}_ROC_curve_average.png', f'Figures/{model_name}_PR_curve_average.png']
    if parameters['hyperbolic']:
        outputs.append(f'Figures/{model_name}_poincare_embeddings.png')
    options = {'memory': f'{memory}g', 'walltime': '48:00:00'}

    command = f'python scr/evaluate_model.py --model_path {model_path} --data_path {data_path} --model_name {model_name} --k {parameters["k"]} --embd_dim {parameters["embd_dim"]} --euclidean_dim {parameters["euclidean_dim"]} --n_head {parameters["n_head"]} --n_layer {parameters["n_layer"]}{" --hyperbolic" if parameters["hyperbolic"] else ""} --c {parameters["c"]} --r {parameters["r"]} --temperature {parameters["temperature"]} {"--clipping" if parameters["clipping"] else ""} --max_length {max_length} --n_classes {n_classes}'

    spec = """echo "Job ID $SLURM_JOB_ID"
    {command}""".format(command=command)
    return AnonymousTarget(inputs=inputs, outputs=outputs, options=options, spec=spec)
    



### WORKFLOW ###
files = '../DerivedData/filtered_filelist.txt'
metadata = '../DerivedData/filtered_metadata.tsv'

min=20 # Minimum number of samples per cancer type
l = 5000 # Maximum number of mutations per sample
max_splits=10 # Maximum number of splits per file

gwf = Workflow(defaults={'walltime': '05:00:00', 'memory': '16g', 'account': 'CancerTypePrediction'})

gwf.target_from_template('prepare_data', prepare_data())
gwf.target_from_template('analyze_dataset', analyze_dataset(metadata=metadata, file_list=files, ref='PrimaryData/hg19.2bit'))
gwf.target_from_template('convert_data_7mer', convert_data(k=7, files=files, metadata=metadata, outputdir='data/7mer', split=[0.7, 0.1, 0.2], l=l, min=min, max_splits=max_splits, time='6:00:00'))

euclidean_parameters = {'k': 7, 'embd_dim': 512, 'euclidean_dim': 128, 'dropout': 0.1, 'n_head': 4, 'n_layer': 1, 'hyperbolic': False, 'c': 0.05, 'temperature': 1.0, 'r': 3.0, 'clipping': False}
gwf.target_from_template('train_euclidean_model', train_model(data_path='data/7mer/', output_dir='Steps/euclidean_model', k=7, epochs=500, lr_decay=False, lr_encoder=1e-4, pseudo_batch=32, plot_embeddings=True, patience=20, hyperbolic=False))
gwf.target_from_template('evaluate_euclidean_model', evaluate_model(model_path='Steps/euclidean_model/best_model.pth', data_path='data/7mer/', model_name='euclidean_model', parameters=euclidean_parameters, max_length=50_000, memory=128))

gwf.target_from_template('training_comparison', training_comparison())
gwf.target_from_template('prototype_comparison', prototype_comparison())

### Hyperparameter search ### 
def make_combinations(d): 
    keys = d.keys()
    values = [d[key] for key in keys]
    combinations = [dict(zip(keys, combo)) for combo in product(*values)]
    return combinations
def split_combinations_to_chunks(combinations, chunk_size):
    for i in range(0, len(combinations), chunk_size):
        yield combinations[i:i + chunk_size]

gwf.target_from_template('split_cv', make_cv_split('data/cv_splits', 'data/7mer/train.h5'))

def name_step1(params): 
    return f'lr={Decimal(str(params["lr"]))}_r={params["r"]}_step={params["step_size"]}_gamma={params["gamma"]}'
step1_parameters = {'lr': [3e-4, 1e-3, 3e-3], 'step_size': [30, 80], 'gamma': [0.5, 0.8], 'embd_dim': [512], 'euclidean_dim': [128], 'dropout': [0.0], 'n_head': [4], 'n_layer': [1], 'c': [0.05], 'r': [2.0, 5.0], 'temperature': [1.0]}
cv_results_step1 = []
for i, params in enumerate(split_combinations_to_chunks(make_combinations(step1_parameters), chunk_size=8)): 
    gwf.target_from_template(f'hyperparam_step1_chunk{i}', hyperparameter_search(subfolder='hyperparameter_search', cv_names=cv_results_step1, cv_name_func=name_step1, input_dir='data/cv_splits', data_dir='data/7mer/', parameters=params))
gwf.target_from_template('collect_cv_step1', collect_cv(files=cv_results_step1, output='hyperparameter_step1'))
lr, r, step_size, gamma = 1e-3, 2.0, 80, 0.8

def name_step2(params):
    return f'c={params["c"]}_temp={params["temperature"]}'
step2_parameters = {'lr': [lr], 'step_size': [step_size], 'gamma': [gamma], 'embd_dim': [512], 'euclidean_dim': [128], 'dropout': [0.0], 'n_head': [4], 'n_layer': [1], 'c': [0.01, 0.1, 0.5], 'r': [r], 'temperature': [0.5, 1.0, 2.0]}
cv_results_step2 = []
for i, params in enumerate(split_combinations_to_chunks(make_combinations(step2_parameters), chunk_size=10)): 
    gwf.target_from_template(f'hyperparam_step2_chunk{i}', hyperparameter_search(subfolder='hyperparameter_search', cv_names=cv_results_step2, cv_name_func=name_step2, input_dir='data/cv_splits', data_dir='data/7mer/', parameters=params))
gwf.target_from_template('collect_cv_step2', collect_cv(files=cv_results_step2, output='hyperparameter_step2'))
c, temperature = 0.5, 1.0

hyperbolic_paramters = {'k': 7, 'embd_dim': 512, 'euclidean_dim': 128, 'dropout': 0.0, 'n_head': 4, 'n_layer': 1, 'hyperbolic': True, 'c': c, 'temperature': temperature, 'r': r, 'clipping': True}
gwf.target_from_template('train_hyperbolic_model', train_model(data_path='data/7mer/', output_dir='Steps/hyperbolic_model', k=7, epochs=500, lr_decay=True, step_size=step_size, gamma=gamma, lr_encoder=lr, lr_prototypes=lr, pseudo_batch=1, plot_embeddings=True, patience=20, hyperbolic=True, c=c, temperature=temperature, clipping=True, clipping_r=r))
gwf.target_from_template('evaluate_hyperbolic_model', evaluate_model(model_path='Steps/hyperbolic_model/best_model.pth', data_path='data/7mer/', model_name='hyperbolic_model', parameters=hyperbolic_paramters, max_length=50_000, memory=128))