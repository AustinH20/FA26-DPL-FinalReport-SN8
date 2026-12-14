
# coding=utf-8
from __future__ import absolute_import, division, print_function

import logging
import argparse
import os
import random
import time
import numpy as np

from datetime import timedelta

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

from tqdm import tqdm
from torch.utils.tensorboard import SummaryWriter

from models.modeling import VisionTransformer, CONFIGS
from utils.scheduler import WarmupLinearSchedule, WarmupCosineSchedule
from utils.data_utils import get_loader
from utils.dist_util import get_world_size


logger = logging.getLogger(__name__)

CIFAR10_CLASSES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck"
]

CIFAR100_CLASSES = [
    "apple", "aquarium_fish", "baby", "bear", "beaver", "bed", "bee", "beetle",
    "bicycle", "bottle", "bowl", "boy", "bridge", "bus", "butterfly", "camel",
    "can", "castle", "caterpillar", "cattle", "chair", "chimpanzee", "clock",
    "cloud", "cockroach", "couch", "crab", "crocodile", "cup", "dinosaur",
    "dolphin", "elephant", "flatfish", "forest", "fox", "girl", "hamster",
    "house", "kangaroo", "keyboard", "lamp", "lawn_mower", "leopard", "lion",
    "lizard", "lobster", "man", "maple_tree", "motorcycle", "mountain", "mouse",
    "mushroom", "oak_tree", "orange", "orchid", "otter", "palm_tree", "pear",
    "pickup_truck", "pine_tree", "plain", "plate", "poppy", "porcupine",
    "possum", "rabbit", "raccoon", "ray", "road", "rocket", "rose", "sea",
    "seal", "shark", "shrew", "skunk", "skyscraper", "snail", "snake", "spider",
    "squirrel", "streetcar", "sunflower", "sweet_pepper", "table", "tank",
    "telephone", "television", "tiger", "tractor", "train", "trout", "tulip",
    "turtle", "wardrobe", "whale", "willow_tree", "wolf", "woman", "worm",
]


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


def simple_accuracy(preds, labels):
    return (preds == labels).mean()


# Classwise accuracy
def print_classwise_accuracy(preds, labels, class_names):
    print("\nClasswise Test Accuracy")
    print("-----------------------")

    for i, class_name in enumerate(class_names):
        class_mask = labels == i
        class_total = np.sum(class_mask)

        if class_total > 0:
            class_correct = np.sum(preds[class_mask] == labels[class_mask])
            accuracy = 100.0 * class_correct / class_total
        else:
            class_correct = 0
            accuracy = 0.0

        print(
            f"{class_name:15s} | "
            f"Accuracy: {accuracy:6.2f}% | "
            f"Correct: {class_correct}/{class_total}"
        )


def save_model(args, model):
    model_to_save = model.module if hasattr(model, 'module') else model
    model_checkpoint = os.path.join(args.output_dir, "%s_checkpoint.bin" % args.name)
    torch.save(model_to_save.state_dict(), model_checkpoint)
    logger.info("Saved model checkpoint to [DIR: %s]", args.output_dir)


def setup(args):
    # Prepare model
    config = CONFIGS[args.model_type]

    num_classes = 10 if args.dataset == "cifar10" else 100

    model = VisionTransformer(config, args.img_size, zero_head=True, num_classes=num_classes)
    model.load_from(np.load(args.pretrained_dir))
    model.to(args.device)
    num_params = count_parameters(model)

    logger.info("{}".format(config))
    logger.info("Training parameters %s", args)
    logger.info("Total Parameter: \t%2.1fM" % num_params)

    return args, model


def count_parameters(model):
    params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return params / 1000000


def set_seed(args):
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if args.n_gpu > 0:
        torch.cuda.manual_seed_all(args.seed)


def valid(args, model, writer, test_loader, global_step):
    # Validation!
    eval_losses = AverageMeter()

    logger.info("***** Running Validation *****")
    logger.info("  Num steps = %d", len(test_loader))
    logger.info("  Batch size = %d", args.eval_batch_size)

    model.eval()
    all_preds, all_label = [], []

    epoch_iterator = tqdm(
        test_loader,
        desc="Validating...",
        bar_format="{l_bar}{r_bar}",
        dynamic_ncols=True,
        mininterval=5,
        miniters=1,
        disable=True
    )

    loss_fct = torch.nn.CrossEntropyLoss()

    for step, batch in enumerate(epoch_iterator):
        batch = tuple(t.to(args.device, non_blocking=(args.device.type == "cuda")) for t in batch)
        x, y = batch

        with torch.no_grad():
            logits = model(x)[0]

            eval_loss = loss_fct(logits, y)
            eval_losses.update(eval_loss.item(), y.size(0))

            preds = torch.argmax(logits, dim=-1)

        if len(all_preds) == 0:
            all_preds.append(preds.detach().cpu().numpy())
            all_label.append(y.detach().cpu().numpy())
        else:
            all_preds[0] = np.append(
                all_preds[0], preds.detach().cpu().numpy(), axis=0
            )
            all_label[0] = np.append(
                all_label[0], y.detach().cpu().numpy(), axis=0
            )

        epoch_iterator.set_description(
            "Validating... (loss=%2.5f)" % eval_losses.val
        )

    all_preds, all_label = all_preds[0], all_label[0]
    accuracy = simple_accuracy(all_preds, all_label)

    logger.info("\n")
    logger.info("Validation Results")
    logger.info("Global Steps: %d" % global_step)
    logger.info("Valid Loss: %2.5f" % eval_losses.avg)
    logger.info("Valid Accuracy: %2.5f" % accuracy)

    writer.add_scalar("test/accuracy", scalar_value=accuracy, global_step=global_step)
    writer.add_scalar("test/loss", scalar_value=eval_losses.avg, global_step=global_step)

    return accuracy, eval_losses.avg, all_preds, all_label


def _sync_data_utils_args(args):
    """Ensure attributes expected by utils/data_utils.py exist on args."""
    if not getattr(args, "data", None):
        args.data = args.dataset
    if not getattr(args, "data_path", None):
        args.data_path = "./data"
    if not getattr(args, "model_name", None):
        args.model_name = args.model_type
    if not hasattr(args, "num_workers"):
        args.num_workers = 2
    if not hasattr(args, "pin_memory"):
        args.pin_memory = bool(getattr(args, "device", None) and args.device.type == "cuda")


def train(args, model):
    """ Train the model """
    if args.local_rank in [-1, 0]:
        os.makedirs(args.output_dir, exist_ok=True)
        writer = SummaryWriter(log_dir=os.path.join("logs", args.name))

    args.train_batch_size = args.train_batch_size // args.gradient_accumulation_steps

    # Prepare dataset
    _sync_data_utils_args(args)
    train_loader, test_loader = get_loader(args)

    steps_per_epoch = max(1, len(train_loader) // args.gradient_accumulation_steps)
    if args.epochs is not None:
        args.num_steps = args.epochs * steps_per_epoch

    # Prepare optimizer and scheduler
    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=args.learning_rate,
        momentum=0.9,
        weight_decay=args.weight_decay
    )

    t_total = args.num_steps

    if args.decay_type == "cosine":
        scheduler = WarmupCosineSchedule(
            optimizer, warmup_steps=args.warmup_steps, t_total=t_total
        )
    else:
        scheduler = WarmupLinearSchedule(
            optimizer, warmup_steps=args.warmup_steps, t_total=t_total
        )

    use_amp = bool(args.fp16 and args.device.type == "cuda")

    if args.fp16 and args.device.type != "cuda":
        logger.warning("--fp16 requested on non-CUDA device (%s); disabling GradScaler.", args.device.type)

    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    # Distributed training
    if args.local_rank != -1:
        model = DDP(model, device_ids=[args.local_rank], output_device=args.local_rank)

    # Train!
    logger.info("***** Running training *****")

    if args.epochs is not None:
        logger.info("  Epochs = %d (steps per epoch = %d)", args.epochs, steps_per_epoch)

    logger.info("  Total optimization steps = %d", args.num_steps)
    logger.info("  Instantaneous batch size per GPU = %d", args.train_batch_size)

    logger.info(
        "  Total train batch size (w. parallel, distributed & accumulation) = %d",
        args.train_batch_size * args.gradient_accumulation_steps * (
            torch.distributed.get_world_size() if args.local_rank != -1 else 1
        )
    )

    logger.info("  Gradient Accumulation steps = %d", args.gradient_accumulation_steps)

    model.zero_grad(set_to_none=True)
    set_seed(args)

    losses = AverageMeter()
    total_train_loss = 0.0
    global_step, best_acc, last_eval_step = 0, 0, -1
    epoch_num = 0
    last_val_loss = None
    last_val_accuracy = None
    final_preds, final_labels = None, None
    non_blocking = args.device.type == "cuda"

    # Training time only. Validation and checkpoint saving are excluded.
    training_time = 0.0
    training_timer_start = None

    def start_training_timer():
        nonlocal training_timer_start
        if args.device.type == "cuda":
            torch.cuda.synchronize()
        training_timer_start = time.perf_counter()

    def pause_training_timer():
        nonlocal training_time, training_timer_start
        if training_timer_start is not None:
            if args.device.type == "cuda":
                torch.cuda.synchronize()
            training_time += time.perf_counter() - training_timer_start
            training_timer_start = None

    start_training_timer()

    loss_fct = torch.nn.CrossEntropyLoss()

    while True:
        model.train()
        epoch_num += 1
        epoch_losses = AverageMeter()
        epoch_correct = 0
        epoch_total = 0

        epoch_iterator = tqdm(
            train_loader,
            desc="Training (X / X Steps) (loss=X.X)",
            bar_format="{l_bar}{r_bar}",
            dynamic_ncols=True,
            mininterval=5,
            miniters=1,
            disable=False
        )

        for step, batch in enumerate(epoch_iterator):
            batch = tuple(t.to(args.device, non_blocking=non_blocking) for t in batch)
            x, y = batch

            with torch.amp.autocast(device_type=args.device.type, enabled=use_amp):
                logits = model(x)[0]
                loss = loss_fct(logits, y)

                if args.gradient_accumulation_steps > 1:
                    loss = loss / args.gradient_accumulation_steps

            # Calculate training accuracy
            preds = torch.argmax(logits, dim=-1)
            epoch_correct += (preds == y).sum().item()
            epoch_total += y.size(0)

            if use_amp:
                scaler.scale(loss).backward()
            else:
                loss.backward()

            if (step + 1) % args.gradient_accumulation_steps == 0:
                step_loss = loss.item() * args.gradient_accumulation_steps
                losses.update(step_loss)
                epoch_losses.update(step_loss, y.size(0))
                total_train_loss += step_loss

                if use_amp:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
                    optimizer.step()

                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1

                epoch_iterator.set_description(
                    "Training (%d / %d Steps) (loss=%2.5f)" %
                    (global_step, t_total, losses.val)
                )

                if args.local_rank in [-1, 0]:
                    writer.add_scalar(
                        "train/loss", scalar_value=losses.val, global_step=global_step
                    )
                    writer.add_scalar(
                        "train/lr", scalar_value=scheduler.get_lr()[0], global_step=global_step
                    )

                if global_step % args.eval_every == 0 and args.local_rank in [-1, 0]:
                    print(f"\nStep {global_step} | Loss: {losses.val:.5f}")

                    pause_training_timer()

                    accuracy, val_loss, final_preds, final_labels = valid(
                        args, model, writer, test_loader, global_step
                    )

                    last_val_loss = val_loss
                    last_val_accuracy = accuracy
                    last_eval_step = global_step

                    if best_acc < accuracy:
                        save_model(args, model)
                        best_acc = accuracy

                    model.train()
                    start_training_timer()

                if global_step >= t_total:
                    break

        if args.local_rank in [-1, 0]:
            if last_eval_step != global_step:
                pause_training_timer()

                accuracy, val_loss, final_preds, final_labels = valid(
                    args, model, writer, test_loader, global_step
                )

                last_val_loss = val_loss
                last_val_accuracy = accuracy
                last_eval_step = global_step

                if best_acc < accuracy:
                    save_model(args, model)
                    best_acc = accuracy

                model.train()
                start_training_timer()

            train_accuracy = epoch_correct / epoch_total if epoch_total > 0 else 0

            print(
                f"\nEpoch {epoch_num}/{args.epochs if args.epochs is not None else 'N/A'} | "
                f"Train Loss: {epoch_losses.avg:.5f} | "
                f"Train Accuracy: {train_accuracy * 100:.2f}% | "
                f"Test Loss: {last_val_loss:.5f} | "
                f"Test Accuracy: {last_val_accuracy * 100:.2f}%"
            )

            # Classwise accuracy
            if final_preds is not None and final_labels is not None:
                if args.dataset == "cifar100":
                    class_names = CIFAR100_CLASSES
                else:
                    class_names = CIFAR10_CLASSES

                print_classwise_accuracy(final_preds, final_labels, class_names)

        losses.reset()

        if global_step >= t_total:
            break

    # Stop the training timer before any final validation.
    pause_training_timer()

    if args.local_rank in [-1, 0] and last_eval_step != global_step:
        accuracy, val_loss, final_preds, final_labels = valid(
            args, model, writer, test_loader, global_step
        )

        last_val_loss = val_loss
        last_val_accuracy = accuracy
        last_eval_step = global_step

        if best_acc < accuracy:
            save_model(args, model)
            best_acc = accuracy

    if args.local_rank in [-1, 0]:
        writer.close()

    logger.info("Best Accuracy: \t%f" % best_acc)
    logger.info("End Training!")

    if args.local_rank in [-1, 0] and final_preds is not None:
        num_classes = len(CIFAR100_CLASSES) if args.dataset == "cifar100" else int(final_labels.max()) + 1

        print("\nTraining Complete")
        print("-----------------")
        print(f"Best Accuracy:      {best_acc * 100:.2f}%")
        print(f"Parameter Count:    {count_parameters(model):.2f}M")
        print(f"Total Train Loss:   {total_train_loss:.5f}")
        print(f"Training Time:      {training_time:.2f} seconds")


def main():
    parser = argparse.ArgumentParser()

    # Required parameters
    parser.add_argument(
        "--name", required=True,
        help="Name of this run. Used for monitoring."
    )

    parser.add_argument(
        "--dataset", choices=["cifar10", "cifar100"], default="cifar10",
        help="Which downstream task."
    )

    parser.add_argument(
        "--model_type",
        choices=["ViT-B_8", "ViT-B_16", "ViT-B_32",
                 "ViT-L_16", "ViT-L_32", "ViT-H_14",
                 "R50-ViT-B_16"],
        default="ViT-B_16",
        help="Which variant to use."
    )

    parser.add_argument(
        "--pretrained_dir", type=str, default="checkpoint/ViT-B_16.npz",
        help="Where to search for pretrained ViT models."
    )

    parser.add_argument(
        "--output_dir", default="output", type=str,
        help="The output directory where checkpoints will be written."
    )

    parser.add_argument(
        "--img_size", default=224, type=int,
        help="Resolution size"
    )

    parser.add_argument(
        "--train_batch_size", default=512, type=int,
        help="Total batch size for training."
    )

    parser.add_argument(
        "--eval_batch_size", default=64, type=int,
        help="Total batch size for eval."
    )

    parser.add_argument(
        "--eval_every", default=100, type=int,
        help="Run prediction on validation set every so many steps."
             "Will always run one evaluation at the end of training."
    )

    parser.add_argument(
        "--learning_rate", default=3e-2, type=float,
        help="The initial learning rate for SGD."
    )

    parser.add_argument(
        "--weight_decay", default=0, type=float,
        help="Weight deay if we apply some."
    )

    parser.add_argument(
        "--num_steps", default=10000, type=int,
        help="Total number of optimization steps to perform when --epochs is not set."
    )

    parser.add_argument(
        "--epochs", type=int, default=None,
        help="Optional number of training epochs; overrides --num_steps when provided."
    )

    parser.add_argument(
        "--decay_type", choices=["cosine", "linear"], default="cosine",
        help="How to decay the learning rate."
    )

    parser.add_argument(
        "--warmup_steps", default=500, type=int,
        help="Step of training to perform learning rate warmup for."
    )

    parser.add_argument(
        "--max_grad_norm", default=1.0, type=float,
        help="Max gradient norm."
    )

    parser.add_argument(
        "--local_rank", type=int, default=-1,
        help="local_rank for distributed training on gpus"
    )

    parser.add_argument(
        '--seed', type=int, default=42,
        help="random seed for initialization"
    )

    parser.add_argument(
        '--gradient_accumulation_steps', type=int, default=1,
        help="Number of updates steps to accumulate before performing a backward/update pass."
    )

    parser.add_argument(
        '--fp16', action='store_true',
        help="Whether to use 16-bit float precision instead of 32-bit"
    )

    parser.add_argument(
        '--fp16_opt_level', type=str, default='O2',
        help="For fp16: Apex AMP optimization level selected in ['O0', 'O1', 'O2', and 'O3']."
             "See details at https://nvidia.github.io/apex/amp.html"
    )

    parser.add_argument(
        '--loss_scale', type=float, default=0,
        help="Loss scaling to improve fp16 numeric stability. Only used when fp16 set to True.\n"
             "0 (default value): dynamic loss scaling.\n"
             "Positive power of 2: static loss scaling value.\n"
    )

    parser.add_argument(
        '--num_workers', type=int, default=2,
        help="Number of DataLoader worker processes if supported by get_loader."
    )

    args = parser.parse_args()

    # Setup CUDA, GPU & distributed training
    if args.local_rank == -1:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        args.n_gpu = torch.cuda.device_count()
    else:
        torch.cuda.set_device(args.local_rank)
        device = torch.device("cuda", args.local_rank)
        torch.distributed.init_process_group(
            backend='nccl',
            timeout=timedelta(minutes=60)
        )
        args.n_gpu = 1

    args.device = device

    if args.device.type == "cuda":
        torch.backends.cudnn.benchmark = True

    _sync_data_utils_args(args)

    # Setup logging
    logging.basicConfig(
        format='%(asctime)s - %(levelname)s - %(name)s - %(message)s',
        datefmt='%m/%d/%Y %H:%M:%S',
        level=logging.WARNING
    )

    # Set seed
    set_seed(args)

    # Model & Tokenizer Setup
    args, model = setup(args)

    # Training
    train(args, model)


if __name__ == "__main__":
    main()
