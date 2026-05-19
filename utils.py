"""
    Some handy functions for pytroch model training ...
"""
import torch
import logging
import os

# mae,rmse acc nmi ari f1 pre,recall,mao,nmr auc logloss mr

# Checkpoints
def save_checkpoint(model, model_dir):
    torch.save(model.state_dict(), model_dir)


def resume_checkpoint(model, model_dir, device_id):
    state_dict = torch.load(model_dir,
                            map_location=lambda storage, loc: storage.cuda(device=device_id))  # ensure all storage are on gpu
    model.load_state_dict(state_dict)


# Hyper params
def use_cuda(enabled, device_id=0):
    if enabled:
        assert torch.cuda.is_available(), 'CUDA is not available'
        torch.cuda.set_device(device_id)



def initLogging(logFilename):
    """Init for logging
    """
    log_dir = os.path.dirname(logFilename)
    log_base = os.path.basename(logFilename)
    for char in '<>:"|?*':
        log_base = log_base.replace(char, '-')
    logFilename = os.path.join(log_dir, log_base)
    os.makedirs(log_dir, exist_ok=True)
    logging.getLogger('').handlers.clear()
    # logging.basicConfig(
    #                 level    = logging.DEBUG,
    #                 format='%(asctime)s-%(levelname)s-%(message)s',
    #                 datefmt  = '%y-%m-%d %H:%M',
    #                 filename = logFilename,
    #                 filemode = 'w');
    # console = logging.StreamHandler()
    # console.setLevel(logging.INFO)
    # formatter = logging.Formatter('%(asctime)s-%(levelname)s-%(message)s')
    # console.setFormatter(formatter)
    # logging.getLogger('').addHandler(console)
    logging.basicConfig(
        level=logging.DEBUG,
        format='%(asctime)s.%(msecs)03d-%(levelname)s-%(message)s',
        datefmt='%y-%m-%d %H:%M:%S',
        filename=logFilename,
        filemode='w'
    )
    console = logging.StreamHandler()
    console.setLevel(logging.INFO)
    formatter = logging.Formatter('%(asctime)s.%(msecs)03d-%(levelname)s-%(message)s')
    console.setFormatter(formatter)
    logging.getLogger('').addHandler(console)
