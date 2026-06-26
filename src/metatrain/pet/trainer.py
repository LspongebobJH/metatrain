import copy, os, time
import logging
import math
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Union, cast
from tqdm import tqdm

import torch
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader, DistributedSampler

from metatrain.utils.abc import ModelInterface, TrainerInterface
from metatrain.utils.additive import get_remove_additive_transform
from metatrain.utils.augmentation import RotationalAugmenter
from metatrain.utils.data import (
    CollateFn,
    Dataset,
    MaxAtomDistributedBatchSampler,
    get_num_workers,
    unpack_batch,
    validate_num_workers,
)
from metatrain.utils.data.ase_db_datasets import (
    AseDBCollateFn,
    AseDBRawDataset,
    is_ase_db_dataset,
)
from metatrain.utils.data.atomic_basis_helpers import (
    get_prepare_atomic_basis_targets_transform,
)
from metatrain.utils.distributed.batch_utils import should_skip_batch
from metatrain.utils.distributed.distributed_data_parallel import (
    DistributedDataParallel,
)
from metatrain.utils.distributed.slurm import initialize_slurm_nccl_process_group
from metatrain.utils.evaluate_model import evaluate_model
from metatrain.utils.io import check_file_extension
from metatrain.utils.logging import ROOT_LOGGER, MetricLogger
from metatrain.utils.loss import LossAggregator, LossSpecification
from metatrain.utils.metrics import MAEAccumulator, RMSEAccumulator
from metatrain.utils.neighbor_lists import (
    get_requested_neighbor_lists,
    get_system_with_neighbor_lists_transform,
)
from metatrain.utils.per_atom import average_by_num_atoms
from metatrain.utils.scaler import get_remove_scale_transform
from metatrain.utils.transfer import batch_to
from metatrain.utils.distributed.logging import is_main_process

from . import checkpoints
from .documentation import TrainerHypers
from .model import PET
from .modules.finetuning import apply_finetuning_strategy


def get_scheduler(
    optimizer: torch.optim.Optimizer,
    train_hypers: TrainerHypers,
    steps_per_epoch: int,
    restart_epoch: Optional[int] = None,
) -> LambdaLR:
    """
    Get a CosineAnnealing learning-rate scheduler with warmup

    :param optimizer: The optimizer for which to create the scheduler.
    :param train_hypers: The training hyperparameters.
    :param steps_per_epoch: The number of steps per epoch.
    :param restart_epoch: If provided, compute total_steps from this epoch to the end
                         (for restarting training). If None, use the full training schedule.
    :return: The learning rate scheduler.
    """
    if restart_epoch is not None:
        # When restarting, compute steps from restart_epoch to num_epochs
        remaining_epochs = train_hypers["num_epochs"] - restart_epoch
        total_steps = remaining_epochs * steps_per_epoch
    else:
        # Full training schedule
        total_steps = train_hypers["num_epochs"] * steps_per_epoch

    warmup_steps = int(train_hypers["warmup_fraction"] * total_steps)
    min_lr_ratio = 0.0  # hardcoded for now, could be made configurable in the future

    def lr_lambda(current_step: int) -> float:
        if current_step < warmup_steps:
            # Linear warmup
            return float(current_step) / float(max(1, warmup_steps))
        else:
            # Cosine decay
            progress = (current_step - warmup_steps) / float(
                max(1, total_steps - warmup_steps)
            )
            cosine_decay = 0.5 * (1.0 + math.cos(math.pi * progress))
            return min_lr_ratio + (1.0 - min_lr_ratio) * cosine_decay

    scheduler = LambdaLR(optimizer, lr_lambda=lr_lambda)
    return scheduler


class Trainer(TrainerInterface[TrainerHypers]):
    __checkpoint_version__ = 14

    def __init__(self, hypers: TrainerHypers) -> None:
        super().__init__(hypers)

        self.optimizer_state_dict: Optional[Dict[str, Any]] = None
        self.scheduler_state_dict: Optional[Dict[str, Any]] = None
        self.epoch: Optional[int] = None
        self.step: int = 0

    def train(
        self,
        model: PET,
        dtype: torch.dtype,
        devices: List[torch.device],
        train_dataset: Dataset,
        val_dataset: Dataset,
        checkpoint_dir: str,
    ) -> None:
        assert dtype in PET.__supported_dtypes__

        # Validate data_ratio
        data_ratio = self.hypers.get("data_ratio", 1.0)
        if not (0.0 < data_ratio <= 1.0):
            raise ValueError(
                f"data_ratio must be between 0.0 (exclusive) and 1.0 (inclusive), "
                f"got {data_ratio}"
            )

        is_distributed = self.hypers["distributed"]
        is_finetune = self.hypers["finetune"]["read_from"] is not None

        if is_distributed:
            if len(devices) > 1:
                raise ValueError(
                    "Requested distributed training with the `multi-gpu` device. "
                    " If you want to run distributed training with PET, please "
                    "set `device` to cuda."
                )
            # the calculation of the device number works both when GPUs on different
            # processes are not visible to each other and when they are
            device, world_size, rank = initialize_slurm_nccl_process_group(
                self.hypers["distributed_port"]
            )
        else:
            rank = 0
            world_size = 1
            device = devices[0]
            # only one device, as we don't support non-distributed multi-gpu for now

        if is_distributed:
            logging.info(f"Training on {world_size} devices with dtype {dtype}")
        else:
            logging.info(f"Training on device {device} with dtype {dtype}")

        # Apply fine-tuning strategy if provided
        if is_finetune:
            assert self.hypers["finetune"]["read_from"] is not None  # for mypy
            model = apply_finetuning_strategy(model, self.hypers["finetune"])
            method = self.hypers["finetune"]["method"]
            num_params = sum(p.numel() for p in model.parameters())
            num_trainable_params = sum(
                p.numel() for p in model.parameters() if p.requires_grad
            )

            logging.info(f"Applied finetuning strategy: {method}")
            logging.info(
                f"Number of trainable parameters: {num_trainable_params} "
                f"[{num_trainable_params / num_params:.2%} %]"
            )
            inherit_heads = self.hypers["finetune"]["inherit_heads"]
            if inherit_heads:
                logging.info(
                    "Inheriting initial weights for heads and last layers for targets: "
                    f"from {list(inherit_heads.values())} to "
                    f"{list(inherit_heads.keys())}"
                )

        # Move the model to the device and dtype:
        model.to(device=device, dtype=dtype)
        # The additive models of PET are always in float64 (to avoid numerical errors in
        # the composition weights, which can be very large).
        for additive_model in model.additive_models:
            additive_model.to(dtype=torch.float64)
        model.scaler.to(dtype=torch.float64)

        # Set up transformations
        dataset_info = model.dataset_info
        train_targets = dataset_info.targets
        extra_data_info = dataset_info.extra_data
        rotational_augmenter = RotationalAugmenter(
            target_info_dict=train_targets, extra_data_info_dict=extra_data_info
        )
        requested_neighbor_lists = get_requested_neighbor_lists(model)
        max_atoms = self.hypers["max_atoms_per_batch"]
        # When max_atoms_per_batch is set, batches are pre-filtered by atom count at
        # construction time, so batch_atom_bounds filtering in the collate function is
        # not needed (and its documented behaviour is to be ignored in this mode).
        batch_atom_bounds = (
            None if max_atoms is not None else self.hypers["batch_atom_bounds"]
        )
        atomic_basis_transform, atomic_basis_reverse_transform = (
            get_prepare_atomic_basis_targets_transform(train_targets, extra_data_info)
        )

        logging.info("Calculating composition weights")
        model.additive_models[0].train_model(  # this is the composition model
            train_dataset,
            model.additive_models[1:],
            self.hypers["batch_size"],
            is_distributed,
            self.hypers["atomic_baseline"],
            initial_transforms=[atomic_basis_transform],
        )

        if self.hypers["scale_targets"]:
            logging.info("Calculating scaling weights")
            model.scaler.train_model(
                train_dataset,
                model.additive_models,
                self.hypers["batch_size"],
                is_distributed,
                self.hypers["fixed_scaling_weights"],
                initial_transforms=[atomic_basis_transform],
                per_structure_targets=self.hypers["per_structure_targets"],
            )

        logging.info("Setting up data loaders")

        if is_distributed:
            train_sampler = DistributedSampler(
                train_dataset,
                num_replicas=world_size,
                rank=rank,
                shuffle=True,
                drop_last=True,
            )
            val_sampler = DistributedSampler(
                val_dataset,
                num_replicas=world_size,
                rank=rank,
                shuffle=False,
                drop_last=False,
            )
        else:
            train_sampler = None
            val_sampler = None

        # Extract additive models and scaler and move them to CPU/float64 so they
        # can be used in the collate function
        model.additive_models[0].weights_to(device="cpu", dtype=torch.float64)
        additive_models = copy.deepcopy(
            model.additive_models.to(dtype=torch.float64, device="cpu")
        )
        model.additive_models.to(device)
        model.additive_models[0].weights_to(device=device, dtype=torch.float64)
        model.scaler.scales_to(device="cpu", dtype=torch.float64)
        scaler = copy.deepcopy(model.scaler.to(dtype=torch.float64, device="cpu"))
        model.scaler.to(device)
        model.scaler.scales_to(device=device, dtype=torch.float64)

        # Create collate functions:
        collate_callables_train = [
            atomic_basis_transform,
            rotational_augmenter.apply_random_augmentations,
            get_system_with_neighbor_lists_transform(requested_neighbor_lists),
            get_remove_additive_transform(additive_models, train_targets),
            get_remove_scale_transform(scaler),
        ]
        collate_callables_val = [
            atomic_basis_transform,
            get_system_with_neighbor_lists_transform(requested_neighbor_lists),
            get_remove_additive_transform(additive_models, train_targets),
            get_remove_scale_transform(scaler),
        ]
        target_keys = list(train_targets.keys())
        collate_fn_train = CollateFn(
            target_keys=target_keys,
            callables=collate_callables_train,
            batch_atom_bounds=batch_atom_bounds,
        )
        ase_db_collate_fn_train = AseDBCollateFn(
            target_keys=target_keys,
            callables=collate_callables_train,
            batch_atom_bounds=batch_atom_bounds,
            conf_targets=getattr(train_dataset, "conf_targets", None),
        )
        collate_fn_val = CollateFn(
            target_keys=target_keys,
            callables=collate_callables_val,
            batch_atom_bounds=batch_atom_bounds,
        )
        ase_db_collate_fn_val = AseDBCollateFn(
            target_keys=target_keys,
            callables=collate_callables_val,
            batch_atom_bounds=batch_atom_bounds,
            conf_targets=getattr(val_dataset, "conf_targets", None),
        )

        # Create dataloaders:
        if self.hypers["num_workers"] is None:
            num_workers = get_num_workers()
            logging.info(
                "Number of workers for data-loading not provided and chosen "
                f"automatically. Using {num_workers} workers."
            )
        else:
            num_workers = self.hypers["num_workers"]
            validate_num_workers(num_workers)

        epoch_samplers: List[
            Union[DistributedSampler, MaxAtomDistributedBatchSampler]
        ] = []

        use_ase_db_train_collate = is_ase_db_dataset(train_dataset)
        train_loader_dataset = (
            AseDBRawDataset(train_dataset) if use_ase_db_train_collate else train_dataset
        )
        train_loader_collate_fn = (
            ase_db_collate_fn_train if use_ase_db_train_collate else collate_fn_train
        )
        if max_atoms is not None:
            batch_sampler = MaxAtomDistributedBatchSampler(
                dataset=train_dataset,
                max_atoms=max_atoms,
                min_atoms=self.hypers["min_atoms_per_batch"],
                num_replicas=world_size,
                rank=rank,
                shuffle=True,
                drop_last=True,
            )
            epoch_samplers.append(batch_sampler)
            train_dataloader = DataLoader(
                dataset=train_loader_dataset,
                batch_sampler=batch_sampler,
                collate_fn=train_loader_collate_fn,
                num_workers=num_workers,
            )
        else:
            if len(train_dataset) < self.hypers["batch_size"]:
                raise ValueError(
                    f"A training dataset has fewer samples "
                    f"({len(train_dataset)}) than the batch size "
                    f"({self.hypers['batch_size']}). "
                    "Please reduce the batch size."
                )
            if train_sampler is not None:
                epoch_samplers.append(train_sampler)
            train_dataloader = DataLoader(
                dataset=train_loader_dataset,
                batch_size=self.hypers["batch_size"],
                sampler=train_sampler,
                shuffle=(train_sampler is None),
                drop_last=(train_sampler is None),
                collate_fn=train_loader_collate_fn,
                num_workers=num_workers,
            )

        use_ase_db_val_collate = is_ase_db_dataset(val_dataset)
        val_loader_dataset = (
            AseDBRawDataset(val_dataset) if use_ase_db_val_collate else val_dataset
        )
        val_loader_collate_fn = (
            ase_db_collate_fn_val if use_ase_db_val_collate else collate_fn_val
        )
        if max_atoms is not None:
            val_batch_sampler = MaxAtomDistributedBatchSampler(
                dataset=val_dataset,
                max_atoms=max_atoms,
                num_replicas=world_size,
                rank=rank,
                shuffle=False,
                drop_last=False,
            )
            val_dataloader = DataLoader(
                dataset=val_loader_dataset,
                batch_sampler=val_batch_sampler,
                collate_fn=val_loader_collate_fn,
                num_workers=num_workers,
            )
        else:
            val_dataloader = DataLoader(
                dataset=val_loader_dataset,
                batch_size=self.hypers["validation_batch_size"],
                sampler=val_sampler,
                shuffle=False,
                drop_last=False,
                collate_fn=val_loader_collate_fn,
                num_workers=num_workers,
            )

        # Calculate effective steps per epoch considering data_ratio
        # This affects both the scheduler and the actual training loop
        data_ratio = self.hypers.get("data_ratio", 1.0)
        if data_ratio < 1.0 and use_ase_db_train_collate:
            effective_steps_per_epoch = int(len(train_dataloader) * data_ratio)
            logging.info(
                f"Using data_ratio={data_ratio}: will train on first {effective_steps_per_epoch} "
                f"out of {len(train_dataloader)} batches per epoch (ASE DB dataset)"
            )
        elif data_ratio < 1.0 and not use_ase_db_train_collate:
            logging.warning(
                f"data_ratio={data_ratio} < 1.0 specified but dataset is not an ASE DB dataset. "
                "Ignoring data_ratio and using all training data."
            )
            effective_steps_per_epoch = len(train_dataloader)
        else:
            effective_steps_per_epoch = len(train_dataloader)

        if is_distributed:
            model = DistributedDataParallel(model, device_ids=[device])

        outputs_list = []
        for target_name, target_info in train_targets.items():
            outputs_list.append(target_name)
            for gradient_name in target_info.gradients:
                outputs_list.append(f"{target_name}_{gradient_name}_gradients")

        # Create a loss function:
        loss_hypers = cast(Dict[str, LossSpecification], self.hypers["loss"])  # mypy
        loss_fn = LossAggregator(targets=train_targets, config=loss_hypers)
        logging.info("Using the following loss functions:")
        for name, info in loss_fn.metadata.items():
            logging.info(f"{name}:")
            main = {k: v for k, v in info.items() if k != "gradients"}
            logging.info(main)
            if "gradients" not in info or len(info["gradients"]) == 0:
                continue
            logging.info("With gradients:")
            for grad, ginfo in info["gradients"].items():
                logging.info(f"\t{name}::{grad}: {ginfo}")

        restart_lr = self.hypers.get("restart_lr")
        logging.info(
            f"Base learning rate: {self.hypers['learning_rate']} "
        )
        if restart_lr:
            # Use restart_lr and reset the optimizer state
            effective_lr = restart_lr
            logging.info(
                f"Restarting from epoch {self.epoch} with new learning rate: {effective_lr}"
            )
        else:
            # Use the original learning rate
            effective_lr = self.hypers["learning_rate"]

        if self.hypers["weight_decay"] is not None:
            optimizer = torch.optim.AdamW(
                model.parameters(),
                lr=effective_lr,
                weight_decay=self.hypers["weight_decay"],
            )
        else:
            optimizer = torch.optim.Adam(
                model.parameters(), lr=effective_lr
            )

        # Load optimizer state dict (preserves momentum buffers even when changing LR)
        # The optimizer state (momentum, adaptive per-parameter LR info) is valuable
        # regardless of whether we're using a new base learning rate
        if self.optimizer_state_dict is not None:
            # try to load the optimizer state dict, but this is only possible
            # if there are no new targets in the model (new parameters)
            if not (model.module if is_distributed else model).has_new_targets:
                optimizer.load_state_dict(self.optimizer_state_dict)

                # If using restart_lr, override the LR in param_groups after loading
                # (load_state_dict restores the old LR, but we want the new one)
                if restart_lr:
                    for param_group in optimizer.param_groups:
                        param_group['initial_lr'] = restart_lr
                        param_group['lr'] = restart_lr
                    logging.info(
                        f"Loaded optimizer state (momentum buffers) from checkpoint "
                        f"and set LR to {restart_lr}"
                    )

        # Create a learning rate scheduler
        # Determine the restart epoch for scheduler calculation
        if restart_lr:
            # Schedule from restart epoch to end
            restart_epoch = self.epoch + 1  # Next epoch after checkpoint
            lr_scheduler = get_scheduler(optimizer, self.hypers, effective_steps_per_epoch, restart_epoch)
            logging.info(
                f"Scheduler configured for remaining {self.hypers['num_epochs'] - restart_epoch} epochs "
                f"(from epoch {restart_epoch} to {self.hypers['num_epochs']})"
            )
        else:
            # Use full schedule or load saved state
            lr_scheduler = get_scheduler(optimizer, self.hypers, effective_steps_per_epoch)

        # Load scheduler state dict only if not using restart_lr
        if self.scheduler_state_dict is not None and not restart_lr:
            # same as the optimizer, try to load the scheduler state dict
            if not (model.module if is_distributed else model).has_new_targets:
                lr_scheduler.load_state_dict(self.scheduler_state_dict)

        per_structure_targets = self.hypers["per_structure_targets"]

        validation_metric_logger: Optional[MetricLogger] = None

        def validate_and_checkpoint(
            epoch: int, 
            step: Optional[int] = None,
            use_validation: bool = True
        ) -> Dict[str, float]:
            """
            Run validation and save checkpoint. These operations are always coupled.

            :param epoch: Current epoch number
            :param step: Current step within epoch (None for end-of-epoch)
            :return: Dictionary of finalized validation metrics
            """
            # NOTE: this function must run on *all* ranks. The validation loop and
            # the checkpoint barrier below contain collective operations
            # (all_reduce / all_gather / barrier) that every rank has to enter
            # together, otherwise NCCL deadlocks. Only the actual logging and the
            # file write are restricted to rank 0 (further below).

            """
            validation
            """
            nonlocal validation_metric_logger

            if use_validation:
                val_rmse_calculator = RMSEAccumulator(self.hypers["log_separate_blocks"])
                if self.hypers["log_mae"]:
                    val_mae_calculator = MAEAccumulator(
                        self.hypers["log_separate_blocks"]
                    )

                val_loss = 0.0
                with torch.set_grad_enabled(
                    any(target_info.gradients for target_info in train_targets.values())
                ):
                    for batch in tqdm(val_dataloader):
                        if should_skip_batch(batch, is_distributed, device):
                            continue

                        systems, targets, extra_data = unpack_batch(batch)
                        systems, targets, extra_data = batch_to(
                            systems, targets, extra_data, dtype=dtype, device=device
                        )
                        predictions = evaluate_model(
                            model,
                            systems,
                            {key: train_targets[key] for key in targets.keys()},
                            is_training=False,
                        )

                        predictions = average_by_num_atoms(
                            predictions, systems, per_structure_targets
                        )
                        targets = average_by_num_atoms(
                            targets, systems, per_structure_targets
                        )

                        predictions = (model.module if is_distributed else model).scaler(
                            systems,
                            predictions,
                            remove=False,
                            use_per_target_scales=False,
                            use_per_property_scales=True,
                        )

                        val_loss_batch = loss_fn(predictions, targets, extra_data)

                        if is_distributed:
                            torch.distributed.all_reduce(val_loss_batch)
                        val_loss += val_loss_batch.item()

                        scaled_predictions = (
                            model.module if is_distributed else model
                        ).scaler(
                            systems,
                            predictions,
                            remove=False,
                            use_per_target_scales=True,
                            use_per_property_scales=False,
                        )
                        scaled_targets = (model.module if is_distributed else model).scaler(
                            systems,
                            targets,
                            remove=False,
                            use_per_target_scales=True,
                            use_per_property_scales=False,
                        )

                        if self.hypers["log_separate_blocks"]:
                            systems, scaled_targets, extra_data = (
                                atomic_basis_reverse_transform(
                                    systems, scaled_targets, extra_data
                                )
                            )
                            systems, scaled_predictions, _ = atomic_basis_reverse_transform(
                                systems, scaled_predictions, {}
                            )

                        val_rmse_calculator.update(
                            scaled_predictions, scaled_targets, extra_data
                        )
                        if self.hypers["log_mae"]:
                            val_mae_calculator.update(
                                scaled_predictions, scaled_targets, extra_data
                            )

                finalized_val_info = val_rmse_calculator.finalize(
                    not_per_atom=["positions_gradients"] + per_structure_targets,
                    is_distributed=is_distributed,
                    device=device,
                )
                if self.hypers["log_mae"]:
                    finalized_val_info.update(
                        val_mae_calculator.finalize(
                            not_per_atom=["positions_gradients"] + per_structure_targets,
                            is_distributed=is_distributed,
                            device=device,
                        )
                    )

                finalized_val_info = {
                    "loss": val_loss,
                    **finalized_val_info,
                }

                # Log validation metrics
                if validation_metric_logger is None:
                    validation_metric_logger = MetricLogger(
                        log_obj=ROOT_LOGGER,
                        dataset_info=(model.module if is_distributed else model).dataset_info,
                        initial_metrics=[finalized_val_info],
                        names=["validation"],
                    )
                validation_metric_logger.log(
                    metrics=[finalized_val_info],
                    epoch=epoch,
                    rank=rank,
                    learning_rate=optimizer.param_groups[0]["lr"],
                )

            """
            Checkpoint
            """
            # Save checkpoint (always coupled with validation). All ranks build the
            # state dicts; only rank 0 writes the file. The barrier afterwards makes
            # every rank wait until the checkpoint has been flushed to disk.
            self.optimizer_state_dict = optimizer.state_dict()
            self.scheduler_state_dict = lr_scheduler.state_dict()
            self.epoch = epoch

            if rank == 0:
                # Determine checkpoint name based on whether this is mid-epoch or end-of-epoch
                if step is not None:
                    checkpoint_name = f"model_{epoch}_{step}.ckpt"
                else:
                    checkpoint_name = f"model_{epoch}.ckpt"

                self.save_checkpoint(
                    (model.module if is_distributed else model),
                    Path(checkpoint_dir) / checkpoint_name,
                )

            if is_distributed:
                torch.distributed.barrier()

        start_epoch = 0 if self.epoch is None else self.epoch + 1

        # Train the model:
        logging.info("Starting training")
        epoch = start_epoch

        checkpoint_interval = self.hypers.get("checkpoint_interval", None)
        use_validation = self.hypers.get("use_validation", True)

        for epoch in range(start_epoch, self.hypers["num_epochs"]):
            for sampler in epoch_samplers:
                sampler.set_epoch(epoch)
            train_rmse_calculator = RMSEAccumulator(self.hypers["log_separate_blocks"])
            if self.hypers["log_mae"]:
                train_mae_calculator = MAEAccumulator(
                    self.hypers["log_separate_blocks"]
                )

            train_loss = 0.0
            time_st = time.time() # jiahang: debug! temp time test, will remove later

            for batch_idx, batch in enumerate(train_dataloader):
                # break # jiahang: debug!
                # Skip batches beyond effective_steps_per_epoch limit
                if batch_idx >= effective_steps_per_epoch:
                    break

                # Skip None batches (those outside batch_atom_bounds)

                if batch_idx % 100 == 0 and is_main_process(): # jiahang: debug! log every 10 batches, will remove later
                    logging.info(
                        f"Epoch {epoch}: batch {batch_idx}/{effective_steps_per_epoch}"
                        f" ({time.time() - time_st:.2f}s)"
                    )
                    time_st = time.time()
                    
                if should_skip_batch(batch, is_distributed, device):
                    continue

                optimizer.zero_grad()

                systems, targets, extra_data = unpack_batch(batch)
                systems, targets, extra_data = batch_to(
                    systems, targets, extra_data, dtype=dtype, device=device
                )
                predictions = evaluate_model(
                    model,
                    systems,
                    {key: train_targets[key] for key in targets.keys()},
                    is_training=True,
                )

                # average by the number of atoms
                predictions = average_by_num_atoms(
                    predictions, systems, per_structure_targets
                )
                targets = average_by_num_atoms(targets, systems, per_structure_targets)

                # Apply per-property scales to the predictions before loss computation.
                # The targets from the dataloader have only been scaled per-target, and
                # not per-property. This transformation only applies to targets with
                # per-property scales (i.e. multiple blocks or multiple properties), and
                # leaves the others unchanged.

                # jiahang: note, this atom scaling has no effect at all.
                predictions = (model.module if is_distributed else model).scaler(
                    systems,
                    predictions,
                    remove=False,
                    use_per_target_scales=False,  # never before loss
                    use_per_property_scales=True,
                )

                train_loss_batch = loss_fn(predictions, targets, extra_data)

                if is_distributed:
                    # make sure all parameters contribute to the gradient calculation
                    # to make torch DDP happy
                    for param in model.parameters():
                        train_loss_batch += 0.0 * param.sum()

                train_loss_batch.backward()
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), self.hypers["grad_clip_norm"]
                )
                optimizer.step()
                lr_scheduler.step()

                if is_distributed:
                    # sum the loss over all processes
                    torch.distributed.all_reduce(train_loss_batch)
                train_loss_batch_item = train_loss_batch.item()
                train_loss += train_loss_batch_item

                self.step += 1
                # Reapply scales and accumulate quantities for computing train metrics,
                if self.step % 100 == 0 and is_main_process():
                    scaled_predictions = (
                        model.module if is_distributed else model
                    ).scaler(
                        systems,
                        predictions,
                        remove=False,
                        use_per_target_scales=True,
                        use_per_property_scales=False,
                    )
                    scaled_targets = (model.module if is_distributed else model).scaler(
                        systems,
                        targets,
                        remove=False,
                        use_per_target_scales=True,
                        use_per_property_scales=False,
                    )

                    if self.hypers["log_separate_blocks"]:
                        # if any atomic basis outputs are present and metrics are to be
                        # reported per-block, reverse the transform (i.e. sparsify)
                        # before calculating metrics
                        systems, scaled_targets, extra_data = (
                            atomic_basis_reverse_transform(
                                systems, scaled_targets, extra_data
                            )
                        )
                        systems, scaled_predictions, _ = atomic_basis_reverse_transform(
                            systems, scaled_predictions, {}
                        )

                    train_rmse_calculator.update(
                        scaled_predictions, scaled_targets, extra_data
                    )
                    if self.hypers["log_mae"]:
                        train_mae_calculator.update(
                            scaled_predictions, scaled_targets, extra_data
                        )

                    # Rank-local estimate: this block only runs on the main process,
                    # so we must NOT request a distributed finalize (it would call
                    # collectives that the other ranks never reach -> deadlock).
                    finalized_train_info = train_rmse_calculator.finalize(
                        not_per_atom=["positions_gradients"] + per_structure_targets,
                        is_distributed=False,
                        device=device,
                    )
                    if self.hypers["log_mae"]:
                        finalized_train_info.update(
                            train_mae_calculator.finalize(
                                not_per_atom=["positions_gradients"]
                                + per_structure_targets,
                                is_distributed=False,
                                device=device,
                            )
                        )

                    finalized_train_info = {
                        "loss": train_loss_batch,
                        **finalized_train_info,
                    }

                    
                    metric_logger = MetricLogger(
                        log_obj=ROOT_LOGGER,
                        dataset_info=(
                            model.module if is_distributed else model
                        ).dataset_info,
                        initial_metrics=[finalized_train_info],
                        names=["training"],
                    )
                    
                    metric_logger.log(
                        metrics=[finalized_train_info],
                        epoch=epoch,
                        rank=rank,
                        learning_rate=optimizer.param_groups[0]["lr"],
                    )

                # Step-wise validation and checkpointing
                if checkpoint_interval is not None and self.step % checkpoint_interval == 0:
                    logging.info(
                        f"Running validation at epoch {epoch}, step {self.step}" +
                        (f" w/ " if use_validation else " w/o ") +
                        "validation"
                    )
                    validate_and_checkpoint(
                        epoch, 
                        self.step,
                        use_validation
                    )

            # End-of-epoch validation and checkpointing (ALWAYS at the end of each epoch)
            logging.info(
                f"Running end-of-epoch validation at epoch {epoch}" +
                (f" w/ " if use_validation else " w/o ") +
                "validation"
            )
            validate_and_checkpoint(
                epoch, 
                None,
                use_validation
            )
            
            # Compute train metrics if they are to be logged this epoch:
            # The train calculators are only updated on the main process (see the
            # per-step block above), so this is a rank-local finalize: a distributed
            # finalize would just aggregate rank 0's data with empty contributions
            # from the other ranks and yield the same numbers at the cost of an
            # extra collective.
            if epoch == start_epoch or epoch % self.hypers["log_interval"] == 0:
                finalized_train_info = train_rmse_calculator.finalize(
                    not_per_atom=["positions_gradients"] + per_structure_targets,
                    is_distributed=False,
                    device=device,
                )
                if self.hypers["log_mae"]:
                    finalized_train_info.update(
                        train_mae_calculator.finalize(
                            not_per_atom=["positions_gradients"]
                            + per_structure_targets,
                            is_distributed=False,
                            device=device,
                        )
                    )

            # Now we log the information:
            if epoch == start_epoch or epoch % self.hypers["log_interval"] == 0:
                finalized_train_info = {
                    "loss": train_loss,
                    **finalized_train_info,
                }

                if epoch == start_epoch:
                    metric_logger = MetricLogger(
                        log_obj=ROOT_LOGGER,
                        dataset_info=(
                            model.module if is_distributed else model
                        ).dataset_info,
                        initial_metrics=[finalized_train_info],
                        names=["training"],
                    )
                if epoch % self.hypers["log_interval"] == 0:
                    metric_logger.log(
                        metrics=[finalized_train_info],
                        epoch=epoch,
                        rank=rank,
                        learning_rate=optimizer.param_groups[0]["lr"],
                    )
        
        # prepare for the checkpoint that will be saved outside the function
        self.epoch = epoch
        self.optimizer_state_dict = optimizer.state_dict()
        self.scheduler_state_dict = lr_scheduler.state_dict()

        if is_distributed:
            torch.distributed.destroy_process_group()

    def save_checkpoint(self, model: ModelInterface, path: Union[str, Path]) -> None:
        checkpoint = model.get_checkpoint()
        checkpoint.update(
            {
                "trainer_ckpt_version": self.__checkpoint_version__,
                "train_hypers": self.hypers,
                "epoch": self.epoch,
                "step": self.step,
                "optimizer_state_dict": self.optimizer_state_dict,
                "scheduler_state_dict": self.scheduler_state_dict,
            }
        )
        torch.save(
            checkpoint,
            check_file_extension(path, ".ckpt"),
        )

    @classmethod
    def load_checkpoint(
        cls,
        checkpoint: Dict[str, Any],
        hypers: TrainerHypers,
        context: Literal["restart", "finetune"],
    ) -> "Trainer":
        trainer = cls(hypers)
        trainer.optimizer_state_dict = checkpoint["optimizer_state_dict"]
        trainer.scheduler_state_dict = checkpoint["scheduler_state_dict"]
        if context == "restart":
            trainer.epoch = checkpoint["epoch"]
            trainer.step = checkpoint.get("step", 0)
        else:
            assert context == "finetune"
            trainer.epoch = None  # interpreted as zero in the training loop
            trainer.step = 0

        return trainer

    @classmethod
    def upgrade_checkpoint(cls, checkpoint: Dict) -> Dict:
        for v in range(1, cls.__checkpoint_version__):
            if checkpoint["trainer_ckpt_version"] == v:
                update = getattr(checkpoints, f"trainer_update_v{v}_v{v + 1}")
                update(checkpoint)
                checkpoint["trainer_ckpt_version"] = v + 1

        if checkpoint["trainer_ckpt_version"] != cls.__checkpoint_version__:
            raise RuntimeError(
                f"Unable to upgrade the checkpoint: the checkpoint is using "
                f"trainer version {checkpoint['trainer_ckpt_version']}, while the "
                f"current trainer version is {cls.__checkpoint_version__}."
            )
        return checkpoint
