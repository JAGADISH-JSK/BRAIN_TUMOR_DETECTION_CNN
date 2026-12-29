"""Fixed experimental protocol for the final high-resolution comparison."""
from training.final_data import GRID, SIZE
from training.grouped_pilot import FOLDS
from training.phase5_data import SEED
from training.region_plan import BACKBONES

DENSE, EFF, CONV = BACKBONES
PLAN = dict(seed=SEED, members=list(BACKBONES), folds=FOLDS, size=SIZE, grid=GRID, hidden=128,
            epochs=16, batch=96, lr=.0015, mask_weight=.35, class_weight_power=-.35,
            fine_epochs=3, fine_batch=32, primary="tuned320", multiscale_share=.5,
            fine={DENSE: dict(first="conv5_block9_", lr=.000025),
                  EFF: dict(first="block6e_", lr=.000015),
                  CONV: dict(first="convnext_tiny_stage_3_block_1_", lr=.000006)})
