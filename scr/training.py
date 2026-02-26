import argparse, os

import torch 
from torch.utils.data import DataLoader


from utils.model import cancer_classifier_hyperbolic, calculate_hyperbolic_prototypes, get_prototype_labels, count_parameters
from utils.data import PCAWG_Dataset
from utils.training import fit_model


def main(): 
	parser = argparse.ArgumentParser(description='Prototype Experiment')
	parser.add_argument('--output_dir', type=str, help='Output directory for results')
	parser.add_argument('--k', type=int, default=7, help='k-mer size')

	# Training parameters
	parser.add_argument('--epochs', type=int, default=150, help='Number of training epochs')
	parser.add_argument('--lr_encoder', type=float, default=1e-3, help='Learning rate for encoder')
	parser.add_argument('--lr_prototypes', type=float, default=1e-2, help='Learning rate for prototypes')
	parser.add_argument('--step_size', type=int, default=50, help='Step size for learning rate decay')
	parser.add_argument('--gamma', type=float, default=0.8, help='Gamma for learning rate decay')
	parser.add_argument('--pseudo_batch', type=int, default=1, help='Pseudo-batch size')
	parser.add_argument('--lr_decay', action='store_true', help='Use learning rate decay')
	parser.add_argument('--plot', action='store_true', help='Plot Poincare embeddings during training')
	parser.add_argument('--patience', type=int, default=None, help='Patience for early stopping. If not set, early stopping is disabled.')

	# Encoder parameters
	parser.add_argument('--wd', type=float, default=0.005, help='Weight decay')
	parser.add_argument('--dropout', type=float, default=0.1, help='Dropout rate')
	parser.add_argument('--n_head', type=int, default=1, help='Number of attention heads')
	parser.add_argument('--n_layer', type=int, default=1, help='Number of transformer layers')
	parser.add_argument('--embed_dim', type=int, default=256, help='Embedding dimension')
	parser.add_argument('--euclidean_dim', type=int, default=128, help='Euclidean dimension')
	
	# Hyperbolic parameters
	parser.add_argument('--hyperbolic', action='store_true', help='Use hyperbolic classifier')
	parser.add_argument('--c', type=float, default=0.05, help='Curvature for hyperbolic space')
	parser.add_argument('--temperature', type=float, default=1.0, help='Temperature for prototype scaling')	
	parser.add_argument('--prototype_type', type=str, default='random', help="Type of prototype initialization: 'random', 'boundary', or path to model")
	parser.add_argument('--r', type=float, default=3.0, help='Radius for boundary prototypes')
	parser.add_argument('--clipping', action='store_true', help='Enable clipping of hyperbolic embeddings')
	parser.add_argument('--clipping_r', type=float, default=3.0, help='Radius for clipping hyperbolic embeddings')
	args = parser.parse_args()

	assert args.prototype_type in ['random', 'boundary'] or os.path.isfile(args.prototype_type), "prototype_type must be 'random', 'boundary', or a valid model file path"
	os.makedirs(args.output_dir, exist_ok=True)
	device = 'cuda' if torch.cuda.is_available() else 'cpu'

	tmpdir = os.environ["TMPDIR"]

	### OPEN AND PREPARE DATA ###
	class_labels = get_prototype_labels(f'{tmpdir}/data/class_info.csv')
	n_classes = len(class_labels)
	
	train_data = PCAWG_Dataset(f'{tmpdir}/data/train.h5')
	val_data = PCAWG_Dataset(f'{tmpdir}/data/val.h5')
	
	train_loader = DataLoader(train_data, batch_size=1, shuffle=True)
	val_loader = DataLoader(val_data, batch_size=1, shuffle=False)

	### INITIALIZE MODEL ###

	prototypes = args.prototype_type
	
	# CALCULATE PROTOTYPES IF USING PRE-TRAINED MODEL FOR PROTOTYPES
	if args.hyperbolic and args.prototype_type not in ['random', 'boundary']:
		print(f'Calculating prototypes from pre-trained model: {args.prototype_type}')
		pretrained_model = cancer_classifier_hyperbolic(k=args.k, embd_dim=args.embed_dim, euclidean_dim=args.euclidean_dim, dropout=args.dropout, n_head=args.n_head, n_layer=args.n_layer, hyperbolic=False, n_classes=n_classes)
		pretrained_model = torch.load(args.prototype_type, map_location=device)
		pretrained_model.to(device)

		prototypes = calculate_hyperbolic_prototypes(pretrained_model, args.c, train_data, n_classes=n_classes, device = device)

	model = cancer_classifier_hyperbolic(k=args.k, embd_dim=args.embed_dim, euclidean_dim=args.euclidean_dim, dropout=args.dropout, n_head=args.n_head, n_layer=args.n_layer, hyperbolic=args.hyperbolic, c=args.c, n_classes=n_classes, temperature=args.temperature, prototype_type=prototypes, clipping=args.clipping, r=args.r, clip_r=args.clipping_r)
	
	if args.hyperbolic and args.prototype_type not in ['random', 'boundary']:
		model.encoder.load_state_dict(pretrained_model.encoder.state_dict())

	print(f'Model configured. Model has {count_parameters(model)} trainable parameters.')

	### TRAIN MODEL ###
	early_stopping = True if args.patience is not None else False
	fit_model(model, train_loader, val_loader, epochs=args.epochs, lr_encoder=args.lr_encoder, lr_prototypes=args.lr_prototypes, step_size=args.step_size, gamma=args.gamma, pseudo_batch=args.pseudo_batch, wd=args.wd, lr_decay=args.lr_decay, plot_embeddings=args.plot, early_stopping=early_stopping, patience=args.patience, output_dir=args.output_dir, cancer_type_labels=class_labels) 


if __name__ == "__main__":
	main()




