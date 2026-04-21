IMG_SIZE = 224
BATCH_SIZE = 32
EPOCHS = 10
PATIENCE = 3

LR = 3e-4
WEIGHT_DECAY = 1e-4

NUM_CLASSES = 2

DATA_ROOT = "data"          # ✅ ADD THIS
TRAIN_RATIO = 0.8           # ✅ ADD THIS

TRAIN_DIR = "data/train"
TEST_DIR  = "data/test"

CHECKPOINT_FILE = "checkpoint.pth"
BEST_MODEL_FILE = "best_swin_model.pth"
FINAL_MODEL_FILE = "swin_transformer_real_fake.pth"