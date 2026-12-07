import sys
import pathlib
import numpy as np
import torch
from tqdm import tqdm, trange
import matplotlib.pyplot as plt
import plot

# ====================================================================
# Training Configuration Class
# ====================================================================
class TrainingConfig:
    '''
    TrainingConfig: Class containing all information on the data, device, LR,
    Number of SGD steps, paths for saving, etc.
    '''
    DATASET = ''                # Dataset name (MNIST, CIFAR, Imagenet, CelebA)
    IMG_SHAPE = (3, 32, 32)     # Fixed input image size
    BATCH_SIZE = 128            # Batch size
    DEVICE = 'cuda'             # Name of the device to be used
    NUM_WORKERS = 2             # Number of workers
    LR = 1e-4                   # Learning rate
    N_STEPS = int(1e5)+1        # Number of SGD steps
    DIFFUSION_T = 1000          # Define number of diffusion timesteps
    path_save = ''              # Path for saving plots and models
    path_data = ''              # Path for the data
    CENTER = True               # Whether the dataset should be centered
    STANDARDIZE = False         # Whether the dataset should be standardized

    n_images = 500              # Total number of images
    props = [0.5, 0.5]          # Proportion of the binary classes
    mean = 0                    # Mean of the dataset (to be computed)
    std = 0                     # Std of the dataset (to be computed)

def get(element: torch.Tensor, t: torch.Tensor, dim: int=2):
    '''
    Get value at index position "t" in "element" and
        reshape it to have the same dimension as a batch of images.
    '''
    ele = element[t]
    if dim == 4:
        return ele.view(-1, 1, 1, 1)
    elif dim == 3:
        return  ele.view(-1, 1, 1)


# ====================================================================
# Diffusion class
# ====================================================================
class DiffusionConfig:
    '''
    ClassDiffusion: Class containing information related to the
    diffusion process (number of steps, device, variance, etc.)
    '''
    def __init__(self, diffusion_T=1000, img_shape=(3, 32, 32), device='cpu',
                 schedule='fixed'):
        '''
        Initialize DiffusionConfig

        Args:
            diffusion_T: Number of diffusion timesteps
            img_shape: Shape of input images
            device: Device for computation
            schedule: Noise schedule type ('fixed', 'linear', 'cosine')
        '''
        self.diffusion_T = diffusion_T
        self.img_shape = img_shape
        self.device = device
        self.schedule = schedule
        self.initialize()

    def initialize(self):
        '''
        Initialize the DiffusionConfig
        '''
        if self.schedule == 'fixed':
            self.beta = self.fixed_schedule()
        elif self.schedule == 'linear':
            self.beta = self.linear_schedule()
        elif self.schedule == 'cosine':
            self.beta = self.cosine_schedule()
        else:
            raise ValueError(f"Unknown schedule: {self.schedule}. Use 'fixed', 'linear', or 'cosine'")

        # self.beta  = self.linear_schedule()  # Linear or fixed

        self.alpha = 1 - self.beta

        self.alpha_cumulative                = torch.cumprod(self.alpha, dim=0)
        self.sqrt_alpha_cumulative           = torch.sqrt(self.alpha_cumulative)
        self.one_by_sqrt_alpha               = 1. / torch.sqrt(self.alpha)
        self.sqrt_one_minus_alpha_cumulative = torch.sqrt(1 - self.alpha_cumulative)

        self.times = 1 - np.linspace(0, 1.0, self.diffusion_T + 1)

    def linear_schedule(self, b0=None, bT=None):
        '''
        Linear schedule from b0 to bT as used in Ho et al., 2020.

        Args:
            b0: Starting beta value. Default 1e-4
            bT: Ending beta value. Default 2e-2
        '''
        if b0 is None:
            b0 = 1e-4
        if bT is None:
            bT = 2e-2

        scale = 1000.0 / self.diffusion_T
        beta_start, beta_end = b0 * scale, bT * scale
        if beta_end >= 1.0:
            beta_start, beta_end = min(beta_start, 0.999), min(beta_end, 0.999)

        return torch.linspace(beta_start, beta_end, self.diffusion_T,
                              dtype=torch.float32,
                              device=self.device)

    def cosine_schedule(self, s=0.008):
        '''
        Cosine schedule as proposed in "Improved Denoising Diffusion Probabilistic Models"
        (Nichol & Dhariwal, 2021). This schedule works better for small T values.

        Args:
            s: Small offset to prevent beta from being too small near t=0
        '''
        steps = self.diffusion_T
        t = torch.linspace(0, steps, steps + 1, dtype=torch.float32, device=self.device)
        alphas_cumprod = torch.cos(((t / steps) + s) / (1 + s) * torch.pi * 0.5) ** 2
        alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
        betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
        return torch.clip(betas, 0.0001, 0.9999)

    def fixed_schedule(self, b=None, target_alpha_T=None):
        '''
        Fixed (constant) beta schedule.

        Args:
            b: Constant beta value for all timesteps. If None, automatically
               chosen based on target_alpha_T.
            target_alpha_T: Target final cumulative alpha (ᾱ_T). If None and
                            b is None, defaults to 0.01 (99% noise).
        '''
        if b is None:
            if target_alpha_T is None:
                target_alpha_T = 0.01  # Default: 99% noise
            # Solve: (1-β)^T = target_alpha_T → β = 1 - target_alpha_T^(1/T)
            b = 1.0 - (target_alpha_T ** (1.0 / self.diffusion_T))
            b = min(b, 0.999)  # Safety cap

        return torch.full((self.diffusion_T,), b,
                         dtype=torch.float32,
                         device=self.device)


# ====================================================================
# Diffusion functions
# ====================================================================
def forward_diffusion(df, x0, timesteps):
    dim = len(x0.shape)
    # Generate noise realisation with the same size as a batch of images
    eps = torch.randn_like(x0)

    # Apply the forward diffusion kernel at times timesteps
    mean    = get(df.sqrt_alpha_cumulative, timesteps, dim) * x0        # Image scaled by exp(-t)
    std_dev = get(df.sqrt_one_minus_alpha_cumulative, timesteps, dim)   # Noise scaled by sqrt(1-exp(-2t))
    sample_a  = mean + std_dev * eps                                    # step t of the forward process

    # Return the noisy image and the noise realisation
    return sample_a, eps

@torch.no_grad()
def sample_diffusion_from_noise(model, n_images=25, config=TrainingConfig(),
                                df=DiffusionConfig(), dim=3):

    # Generate n_images starting points from N(0, 1)
    if dim == 4: # Assumes [B, C, H, W] for 2d
        x_init = torch.randn(n_images, config.IMG_SHAPE[0], config.IMG_SHAPE[1],
                             config.IMG_SHAPE[2]).to(config.DEVICE)
    elif dim == 3: # Assumes [B, C, N] for 1d
        x_init = torch.randn(n_images, config.IMG_SHAPE[0],
                             config.IMG_SHAPE[1]).to(config.DEVICE)
    x = x_init.clone()

    model.eval()
    for t in reversed(range(0, config.DIFFUSION_T)):
        # Time tensor
        ts = torch.ones(n_images, dtype=torch.long, device=config.DEVICE) * t

        # Generate one realisation of the noise
        z = torch.randn_like(x) if t > 1 else torch.zeros_like(x)

        # Predict the noise at times ts
        eps_ts = model(x, ts)

        # Get scaling quantities
        beta_t                            = get(df.beta, ts, dim)
        one_by_sqrt_alpha_t               = get(df.one_by_sqrt_alpha, ts, dim)
        sqrt_one_minus_alpha_cumulative_t = get(df.sqrt_one_minus_alpha_cumulative, ts, dim)

        # Langevin sampling from Ho et al., 2020
        x = (one_by_sqrt_alpha_t
             * (x - (beta_t / sqrt_one_minus_alpha_cumulative_t)
                * eps_ts) + torch.sqrt(beta_t) * z)
    return x, x_init


#==========================================
# Training functions
#==========================================
def train_one_batch(X, model, optimizer, loss_fn,
                    config=TrainingConfig(),
                    sd=DiffusionConfig()):
    model.train()

    # Generate random times
    ts = torch.randint(low=1, high=config.DIFFUSION_T, size=(X.shape[0],), device=config.DEVICE)

    # Extract noisy images from times t
    X_t, noise_t = forward_diffusion(sd, X, ts)
    X_t = X_t.to(config.DEVICE)

    # Apply the model
    x_ts = ts
    Y = model(X_t.float(), x_ts)

    # The loss is comparing the predicted and true noises
    loss = loss_fn(noise_t, Y)

    # Update parameters of the model
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    # Return the current loss and the batch of noisy images
    return loss.detach().item(), X_t


def train(model, trainloader, optimizer, config, sd, loss_fn,
          save_every=500, suffix='', start_step=0, classes=None,
          save_steps=None, save_schedule='linear'):
    """
    Train a diffusion model.

    Parameters:
        save_every: save every N steps (used when save_steps is None)
        save_steps: explicit set/list of step numbers at which to save.
                    When provided, save_every is ignored.
        save_schedule: 'linear' or 'log'. When 'log', '_logckpt' is appended
                       to checkpoint filenames so they can be distinguished.
    """

    n_steps = start_step     # Number of SGD steps (can resume from checkpoint)

    # Build class suffix for filenames (e.g., "_c1_8" for classes [1, 8])
    class_suffix = ''
    if classes is not None:
        class_suffix = f'_c{"_".join(str(c) for c in classes)}'

    # Checkpoint schedule tag: linear checkpoints have no extra tag (backward compat),
    # log checkpoints get '_logckpt' appended before the step number
    ckpt_tag = '_logckpt' if save_schedule == 'log' else ''

    # Pre-compute save steps set for O(1) lookup
    if save_steps is not None:
        save_steps_set = set(int(s) for s in save_steps)
    else:
        save_steps_set = None

    # Percentage-based loss logging: log every 0.1% of total progress to stderr
    total_steps = config.N_STEPS
    log_interval = max(1, total_steps // 1000)  # every 0.1% of total steps
    next_log_step = ((start_step // log_interval) + 1) * log_interval  # next 0.1% boundary
    running_loss = 0.0
    running_loss_count = 0

    # Build log prefix for identifying this run in shared .err files
    prop = str(config.props[0]).replace('.', '_')
    log_prefix = f'b{prop}{class_suffix}'

    # Setup loss CSV log file (appends on resume)
    path_models = pathlib.Path(config.path_save) / 'models'
    path_models.mkdir(parents=True, exist_ok=True)
    loss_log_path = path_models / suffix / f'loss_log_{log_prefix}{ckpt_tag}.csv'
    loss_log_path.parent.mkdir(parents=True, exist_ok=True)
    # Write header only if file doesn't exist
    if not loss_log_path.exists():
        with open(loss_log_path, 'w') as f:
            f.write('step,progress_pct,avg_loss,last_loss\n')

    # tqdm progress bar that only updates every 0.1%
    bar = tqdm(total=config.N_STEPS,
               initial=start_step,
               file=sys.stdout,
               desc=f'[{log_prefix}]',
               miniters=float('inf'),
               maxinterval=float('inf'))

    while n_steps < config.N_STEPS:
        for i, (X, _) in enumerate(trainloader):
            X = X.to(config.DEVICE) # Push X to device
            loss, _, = train_one_batch(X, model, optimizer, loss_fn, config, sd)
            n_steps += 1            # Update number of steps
            bar.update(1)

            if save_steps_set is not None:
                shallSave = (n_steps in save_steps_set)
            else:
                shallSave = (n_steps % save_every == 0)
            if n_steps >= config.N_STEPS:
                shallSave = 1

            if shallSave == 1:
                # Save model
                # using pathlib to create directories if they don't exist
                prop = str(config.props[0]).replace('.', '_')
                path_models = pathlib.Path(config.path_save) / 'models'
                path_models.mkdir(parents=True, exist_ok=True)
                p = path_models / suffix / f'model_diffusion_{sd.schedule}_t{config.DIFFUSION_T}_b{prop}{class_suffix}{ckpt_tag}_{n_steps}.pt'
                torch.save(model.state_dict(), p)

                # Sample a small batch and save it to check quality visually
                if len(X.shape) == 4: # For images, assumes [B, C, H, W]
                    samples, _ = sample_diffusion_from_noise(model, 64, config, sd, dim=4) # _ stands for x_init
                    path_images = pathlib.Path(config.path_save) / 'images'
                    path_images.mkdir(parents=True, exist_ok=True)

                    fig = plot.imshow(samples.cpu(), config.mean, config.std)

                    fig.savefig(path_images / suffix / f'sample_diffusion_{sd.schedule}_t{config.DIFFUSION_T}_b{prop}{class_suffix}{ckpt_tag}_{n_steps}.pdf',
                                bbox_inches='tight')
                    plt.close('all')

            # Accumulate loss for periodic logging
            running_loss += loss
            running_loss_count += 1

            # Log loss at every 0.1% progress interval
            if n_steps >= next_log_step or n_steps >= config.N_STEPS:
                avg_loss = running_loss / running_loss_count if running_loss_count > 0 else loss
                progress_pct = n_steps / total_steps * 100

                # Update tqdm postfix and force display refresh
                bar.set_postfix(avg_loss=f'{avg_loss:.6f}', last_loss=f'{loss:.6f}', refresh=True)

                # Append to CSV loss log
                with open(loss_log_path, 'a') as f:
                    f.write(f'{n_steps},{progress_pct:.2f},{avg_loss:.6f},{loss:.6f}\n')
                running_loss = 0.0
                running_loss_count = 0
                next_log_step += log_interval

            # If we performed all the steps, exit
            if n_steps >= config.N_STEPS:
                break

    bar.close()
    # Return nothing
    return
