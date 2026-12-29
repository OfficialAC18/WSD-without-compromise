import os
import wandb
import torch
import logging
import argparse
import random
import re

from tqdm import tqdm
from utils.utils import get_dataset
from data.disentangled import DisentangledDataset
from torch.utils.data import DataLoader
from visualize.visualize_model import visualize_model

logging.basicConfig(filename='main.log', filemode='a', level=logging.INFO)

parser = argparse.ArgumentParser()
parser.add_argument('--model_dir', type=str, default='trained_models', help='Directory to model checkpoints')
parser.add_argument('--model_name', type=str, help='Name of the model', default='trained_model')
parser.add_argument('--latent_dim', type=int, default=10, help='Dimension of the latent space')
parser.add_argument('--dataset', type=str, default='dSprites', help='Name of the dataset to use')
parser.add_argument('--seed', type=int, help='Seed for the pipeline')
parser.add_argument('--overwrite', action='store_true', help='Overwrite existing model checkpoints')
parser.add_argument('--model', type=str, default='G_VAE', help='Model to use (VAE, ML_VAE, G_VAE)')
parser.add_argument('--k', type=int, default=1, help='Number of factors of variation')
parser.add_argument('--observed_idx', type=str, default='random', help='Index of the observed factors')
parser.add_argument('--aggregate', type=str, default='argmax', help='Aggregation method for the VAE')
parser.add_argument('--learning_rate', type=float, default=1e-3, help='Learning rate for the optimizer')
parser.add_argument('--batch_size', type=int, default=64, help='Batch size for training')
parser.add_argument('--num_train_steps', type=int, default=100000, help='Number of training steps')
parser.add_argument('--beta', type=float, default=1, help='Weighting of KL loss')
parser.add_argument('--recon_loss', type=str, default='bernoulli', help='Which reconstruction loss to use')
parser.add_argument('--checkpoint_freq', type=int, default=10000, help='Checkpoint and visualization frequency')


def main(args):
    os.makedirs(args.model_dir, exist_ok=True)
    model_path = os.path.join(args.model_dir, f'{args.model_name}_{args.seed}')

    #Load the relevant sampler
    sampler = get_dataset(args.dataset, seed=args.seed)

    #Load the dataset object
    dataset = DisentangledDataset(sampler, observed_idx=args.observed_idx,
                                k_observed=args.k)

    #Load the dataloader
    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, collate_fn=lambda data: data)

    #Load the model
    if args.model in ['ML_VAE', 'MLVAE']:
        if args.aggregate == 'argmax':
            from models.ML_VAE import MLVAEArgMax
            model = MLVAEArgMax(data_shape=dataset.sampler.data_shape,
                                latent_dim=args.latent_dim, beta = args.beta, reconstruction_loss=args.recon_loss,
                                num_channels=dataset.sampler.data_shape[0],
                                labels=False)
        else:
            from models.ML_VAE import MLVAELabels
            model = MLVAELabels(data_shape=dataset.sampler.data_shape,
                                latent_dim=args.latent_dim, beta = args.beta, reconstruction_loss=args.recon_loss,
                                num_channels=dataset.sampler.data_shape[0],
                                labels=True)
    elif args.model in ['G_VAE', 'GVAE']:
        if args.aggregate == 'argmax':
            from models.GVAE import GroupVAEArgMax
            model = GroupVAEArgMax(data_shape=dataset.sampler.data_shape,
                                   latent_dim=args.latent_dim, beta = args.beta, reconstruction_loss=args.recon_loss,
                                   num_channels=dataset.sampler.data_shape[0],
                                   labels=False)
        else:
            from models.GVAE import GroupVAELabels
            model = GroupVAELabels(data_shape=dataset.sampler.data_shape,
                                   latent_dim=args.latent_dim, beta = args.beta, reconstruction_loss=args.recon_loss,
                                   num_channels=dataset.sampler.data_shape[0],
                                   labels=True)
    elif args.model == 'VAE':
        from models.VAE import VAE
        model = VAE(data_shape=dataset.sampler.data_shape, latent_dim=args.latent_dim,
                    reconstruction_loss=args.recon_loss, beta=args.beta)
    else:
        logging.error(f"Incorrect model from arguments: {args.model}. Must be either VAE, ML_VAE or G_VAE. Aborting.")
        exit(1)

    step = 0
    epoch = 0

    # Load model from saved checkpoint
    if not args.overwrite:
        # Check if trained model with same path as prefix exists
        pattern = re.compile(rf"{args.model_name}_{args.seed}_(\d+).pth")
        highest_step = -1
        for filename in os.listdir(args.model_dir):
            match = re.search(pattern, filename)
            if match:
                highest_step = max(highest_step, int(match.group(1)))
        if highest_step >= 0:
            # We matched a file and load the latest checkpoint
            model.load_state_dict(torch.load(f"{model_path}_{highest_step}.pth"))
            step = highest_step
            logging.info(f"Loading model from step {step}.")


    # Setup optimizer
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate if hasattr(args, 'learning_rate') else 1e-3,
                                 betas = (0.9, 0.999), eps=1e-8)
    
    # Initialize wandb for experiment tracking
    # wandb.init(
    #     project="disentangled-representations",
    #     config={
    #         "model": args.model,
    #         "dataset": args.dataset,
    #         "latent_dim": args.latent_dim,
    #         "aggregate": args.aggregate,
    #         "observed_idx": args.observed_idx,
    #         "k_observed": args.k_observed,
    #         "learning_rate": args.learning_rate if hasattr(args, 'learning_rate') else 1e-3,
    #         "batch_size": args.batch_size,
    #         "training_steps": args.training_steps if hasattr(args, 'training_steps') else 10000
    #     }
    # )
    
    # Set device with priority: CUDA > MPS (Apple Silicon) > CPU
    import platform
    if torch.cuda.is_available():
        device = torch.device('cuda')
    elif platform.system() == 'Darwin' and torch.backends.mps.is_available():
        device = torch.device('mps')
    else:
        device = torch.device('cpu')
    
    model.to(device)
    logging.info(f'Using device: {device}')
    
    # Training loop based on number of steps
    num_training_steps = args.num_train_steps
    model.train()
    
    # Initialize tqdm progress bar
    pbar = tqdm(total=num_training_steps, initial=step, desc="Training", unit="step")
    
    while step < num_training_steps:
        for batch_data in dataloader:
            if step >= num_training_steps:
                break
            
            # Move data to device
            if isinstance(batch_data, torch.Tensor):
                batch_data = batch_data.to(device)
            elif isinstance(batch_data, (list, tuple)):
                batch_data = [x.to(device) if isinstance(x, torch.Tensor) else x for x in batch_data]
                labels = batch_data[1]
                batch_data = batch_data[0]

            # Forward pass
            if model.labels:
                x1_recons, x2_recons, loss, elbo = model(batch_data, labels)
            else:
                x1_recons, x2_recons, loss, elbo = model(batch_data)
            
            # Backward pass
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            # Update progress bar with current metrics
            pbar.set_postfix({
                'Loss': f'{loss.item():.4f}',
                'ELBO': f'{elbo.item():.4f}',
                'Epoch': epoch
            })
            pbar.update(1)
            
            # Log batch metrics to wandb
            # if step % 100 == 0:
            #     wandb.log({
            #         "loss": loss.item(),
            #         "elbo": elbo.item(),
            #         "step": step,
            #         "epoch": epoch
            #     })
            
            # Log detailed progress less frequently
            if step % args.checkpoint_freq == 0:
                logging.info(f'Step [{step}/{num_training_steps}], Epoch: {epoch}, Loss: {loss.item():.4f}, '
                             f'ELBO: {elbo.item():.4f}')
                torch.save(model.state_dict(), f'{model_path}_{step}.pth')
                visualize_model(args, step, dataset.sampler, model, device)

            step += 1

        epoch += 1
    
    # Close progress bar
    pbar.close()

    # Final log
    logging.info(
        f'Step [{step}/{num_training_steps}], Epoch: {epoch}, Loss: {loss.item():.4f}, ELBO: {elbo.item():.4f}')
    torch.save(model.state_dict(), f'{model_path}_{step}.pth')
    visualize_model(args, step, dataset.sampler, model, device)
    
    # Save model to wandb
    # wandb.save(model_path)
    # wandb.finish()


if __name__ == '__main__':
    args = parser.parse_args()

    # Set or configure seed for reproducibility
    if args.seed:
        random.seed(args.seed)
        torch.manual_seed(args.seed)
    else:
        # We generate a random number as the seed, so that the experiment run can still be reproduced
        args.seed = random.randint(0, 100000)
        random.seed(args.seed)
        torch.manual_seed(args.seed)

    logging.info(f"====================\nRunning with arguments: {args}")
    logging.info(f"Using seed {args.seed}")

    main(args)



