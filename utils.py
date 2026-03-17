import os
import numpy as np
import shutil
import warnings
import torch


def save_checkpoint(state, is_best, save_path, filename="checkpoint_last.pth.tar"):
    torch.save(state, os.path.join(save_path, filename))
    if is_best:
        shutil.copyfile(
            os.path.join(save_path, filename),
            os.path.join(save_path, "model_best.pth.tar"),
        )


class AverageMeter(object):
    """Computes and stores the average and current value"""

    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count

    def __repr__(self):
        return "{:.3f} ({:.3f})".format(self.val, self.avg)


def flow2rgb(flow_map, max_value):
    flow_map_np = flow_map.detach().cpu().numpy()
    while flow_map_np.ndim > 3:
        flow_map_np = flow_map_np[0]
    _, h, w = flow_map_np.shape
    flow_map_np[:, (flow_map_np[0] == 0) & (flow_map_np[1] == 0)] = float("nan")
    rgb_map = np.ones((3, h, w)).astype(np.float32)
    if max_value is not None:
        normalized_flow_map = flow_map_np / max_value
    else:
        normalized_flow_map = flow_map_np / (np.abs(flow_map_np).max())
    rgb_map[0] += normalized_flow_map[0]
    rgb_map[1] -= 0.5 * (normalized_flow_map[0] + normalized_flow_map[1])
    rgb_map[2] += normalized_flow_map[1]
    return rgb_map.clip(0, 1)


class StepLRWithWarmup(torch.optim.lr_scheduler._LRScheduler):
    def __init__(self, optimizer, milestones=None, step_size=None, gamma=0.1, warmup_epochs=3, warmup_lr_init=1e-5,
                 min_lr=1e-5, start_epoch=0,
                 last_epoch=-1, verbose=False):
        self.step_size = step_size
        self.gamma = gamma
        self.warmup_epochs = warmup_epochs
        self.warmup_lr_init = warmup_lr_init
        self.min_lr = min_lr
        self.milestones = milestones
        
        assert milestones is not None or step_size is not None 

        super().__init__(optimizer, last_epoch, verbose)
        
        self.last_epoch = start_epoch

    def get_lr(self):
        if not self._get_lr_called_within_step:
            warnings.warn("To get the last learning rate computed by the scheduler, "
                          "please use `get_last_lr()`.", UserWarning)

        if (self.last_epoch == 0):
            return [self.warmup_lr_init for _ in self.optimizer.param_groups]

        if self.last_epoch in list(range(self.warmup_epochs)):
            coef = self.last_epoch * (self.base_lrs[0] - self.warmup_lr_init) / self.warmup_epochs
            return [self.warmup_lr_init + coef for _ in self.optimizer.param_groups]
        if self.last_epoch == self.warmup_epochs:
            return self.base_lrs
        
        if self.step_size is not None:
            if (self.last_epoch - self.warmup_epochs) % self.step_size != 0:
                return [group['lr'] for group in self.optimizer.param_groups]
            if (self.last_epoch - self.warmup_epochs) % self.step_size == 0:
                cur_lrs = [group['lr'] for group in self.optimizer.param_groups]
                if cur_lrs[0] * self.gamma >= self.min_lr:
                    return [group['lr'] * self.gamma for group in self.optimizer.param_groups]
                else:
                    return cur_lrs
        else:
            if (self.last_epoch - self.warmup_epochs) not in self.milestones:
                return [group['lr'] for group in self.optimizer.param_groups]
            if (self.last_epoch - self.warmup_epochs) in self.milestones:
                cur_lrs = [group['lr'] for group in self.optimizer.param_groups]
                if cur_lrs[0] * self.gamma >= self.min_lr:
                    return [group['lr'] * self.gamma for group in self.optimizer.param_groups]
                else:
                    return cur_lrs
            
        return [group['lr'] for group in self.optimizer.param_groups]