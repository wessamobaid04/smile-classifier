import os

CONFIG = {
    # Image settings
    'IMAGE_SIZE':        (128, 128),
    'BATCH_SIZE':        32,

    # Training settings
    'EPOCHS_CNN':        10,
    'EPOCHS_TRANSFER':   10,
    'LEARNING_RATE':     0.001,
    'RANDOM_SEED':       42,

    # Dataset splits
    'VALIDATION_SPLIT':  0.2,
    'TEST_SPLIT':        0.1,
    'NUM_SAMPLES':       1000,

    # Paths
    'DATASET_DIR':       './celeba_dataset',
    'MODELS_DIR':        './saved_models',
    'RESULTS_DIR':       './results',
}

# Create directories automatically
for path in ['DATASET_DIR', 'MODELS_DIR', 'RESULTS_DIR']:
    os.makedirs(CONFIG[path], exist_ok=True)