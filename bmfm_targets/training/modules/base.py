import logging
import pathlib
from collections import Counter, defaultdict, deque
from itertools import chain
from pathlib import Path
from typing import Literal

import clearml
import pytorch_lightning as pl
import torch
import transformers
from lightning_utilities.core.rank_zero import rank_zero_only
from matplotlib import pyplot as plt
from peft import get_peft_model
from torchmetrics.wrappers import MultitaskWrapper

from bmfm_targets.config import LabelColumnInfo, TrainerConfig
from bmfm_targets.config.model_config import SCModelConfigBase
from bmfm_targets.models import get_model_from_config
from bmfm_targets.models.model_utils import SequenceClassifierOutputWithEmbeddings
from bmfm_targets.models.predictive.layers import get_embeddings_from_outputs
from bmfm_targets.tokenization import MultiFieldTokenizer
from bmfm_targets.training.losses import (
    FieldSource,
    LabelSource,
    LossTask,
    WCEDFieldSource,
    calculate_losses,
    calculate_predictions,
)
from bmfm_targets.training.metrics import (
    log_confusion_matrix_to_clearml,
    plots,
)
from bmfm_targets.training.metrics.batch_prediction_metrics import (
    create_field_predictions_df,
    create_label_predictions_df,
    field_predictions_df_columns,
    get_best_and_worst_genes,
    get_gene_level_expression_error,
    get_gene_metrics_from_gene_errors,
)
from bmfm_targets.training.metrics.metric_handling import (
    limit_confusion_matrix_to_numerical_labels,
)

logger = logging.getLogger(__name__)


def _sanitize_config_for_logging(model_config) -> dict:
    """
    Serialization-safe view of a transformers v5 config for loggers.

    The raw PretrainedConfig dataclass breaks OmegaConf (its `dtype` field is a
    torch.dtype / forward-ref). Coerce any non-OmegaConf-primitive value to str so
    TensorBoard/ClearML can log the architecture.
    """

    def coerce(v):
        if isinstance(v, dict):
            return {k: coerce(x) for k, x in v.items()}
        if isinstance(v, list | tuple):
            return [coerce(x) for x in v]
        if isinstance(v, str | int | float | bool | type(None)):
            return v
        return str(v)

    return coerce(model_config.to_dict())


class BaseTrainingModule(pl.LightningModule):
    def __init__(
        self,
        model_config: SCModelConfigBase,
        trainer_config: TrainerConfig,
        tokenizer: MultiFieldTokenizer | None = None,
        label_dict: dict[str, dict[str, int]] | None = None,
        **kwargs,
    ):
        """
        Pytorch Lightning module for training a masked language model.

        Args:
        ----
            model_config_dict (dict): Dictionary containing the model configuration.
            trainer_config (TrainerConfig): Training configuration.

        """
        super().__init__()

        if "config_is_loaded_from_ckpt" in kwargs.keys():
            model_config.checkpoint = None

        # In predict mode, clear label_columns if checkpoint has no label decoder weights
        if "clear_label_columns_for_predict" in kwargs.keys():
            if hasattr(model_config, "label_columns") and model_config.label_columns:
                logger.info(
                    f"Clearing {len(model_config.label_columns)} label_columns for predict mode "
                    "(checkpoint has no label decoder weights)"
                )
                model_config.label_columns = []

        # Every released checkpoint pickles tie_word_embeddings=True (the old
        # transformers default). These models never tie embeddings, so pin it to
        # False rather than depend on tie_weights() tolerating the stale flag.
        if getattr(model_config, "tie_word_embeddings", False):
            logger.info(
                "Forcing tie_word_embeddings=False: these models do not tie "
                "input/output embeddings, and a checkpoint config predating that "
                "declaration otherwise crashes in tie_weights()."
            )
            model_config.tie_word_embeddings = False

        # this is needed when model_config is loaded from old checkpoints which don't contain the label_columns item in "hyperparameter" section
        if (
            not hasattr(model_config, "label_columns")
            or model_config.label_columns is None
            and label_dict is not None
        ):
            logger.warning(
                f"Adding label columns to model_config from label_dict: {label_dict.keys()}"
            )
            setattr(
                model_config,
                "label_columns",
                [
                    LabelColumnInfo(
                        label_column_name=label_column_name, n_unique_values=len(labels)
                    )
                    for label_column_name, labels in label_dict.items()
                ],
            )

        self.model_config = model_config
        self.tokenizer = tokenizer
        self.trainer_config = trainer_config
        self.label_dict = label_dict

        # Initialize loss tasks (instantiated at config layer, bound here)
        self.loss_tasks = []
        for loss_task in self.trainer_config.losses or []:
            if isinstance(loss_task, LossTask):
                task = loss_task
            elif isinstance(loss_task, dict):
                # Handle checkpoint loading or legacy configs
                from bmfm_targets.training.losses import loss_dict_to_task

                task = loss_dict_to_task(
                    loss_task, self.model_config.fields, self.model_config.label_columns
                )
            else:
                raise TypeError(f"Expected LossTask or dict, got {type(loss_task)}")

            task.bind(
                self.model_config.fields,
                self.model_config.label_columns,
                self.tokenizer,
            )
            self.loss_tasks.append(task)
        self.kwargs = kwargs

        self.initialize_metrics()
        self.model = get_model_from_config(self.model_config)

        # Load checkpoint with automatic migration
        if self.model_config.checkpoint and "config_is_loaded_from_ckpt" not in kwargs:
            from bmfm_targets.models.model_utils import migrate_checkpoint_if_needed

            label_name = (
                self.model_config.label_columns[0].label_column_name
                if self.model_config.label_columns
                else None
            )
            ckpt = migrate_checkpoint_if_needed(
                self.model_config.checkpoint, label_name
            )
            state_dict = ckpt.get("state_dict", ckpt)
            cleaned = {
                k[6:] if k.startswith("model.") else k: v for k, v in state_dict.items()
            }

            self.model.load_state_dict(cleaned, strict=False)
            self.model_config.checkpoint = None

        self.lora_config = self.trainer_config.get_lora_config()
        logger.info(f"LoRA config from trainer_config: {self.lora_config}")
        logger.info(
            f"trainer_config.lora_config raw value: {self.trainer_config.lora_config}"
        )
        if self.lora_config:
            peft_config = self.lora_config.to_peft_config()
            logger.info(
                f"Applying LoRA with config: r={peft_config.r}, "
                f"lora_alpha={peft_config.lora_alpha}, "
                f"layers_to_transform={peft_config.layers_to_transform}, "
                f"layers_pattern={peft_config.layers_pattern}, "
                f"target_modules={peft_config.target_modules}"
            )
            self.model = get_peft_model(self.model, peft_config)
            self.model.print_trainable_parameters()
        else:
            logger.info("LoRA is NOT active - lora_config is None or False")

        # Note: token_values are now handled by TokenValueObjective during bind()
        # No need to construct them here

        self.prediction_df = {}
        self.token_level_errors = {}
        self.sample_metadata_keys = ["cell_name", "seq_id", "perturbed_genes"]
        # `model_config` is excluded from `save_hyperparameters` because transformers >= 5
        # turned `PretrainedConfig` into a dataclass whose `dtype` field is annotated
        # `Union[str, torch.dtype]`. When a logger (e.g. TensorBoard) serialises hparams
        # via OmegaConf, it recurses into that dataclass and raises an *uncaught*
        # error (NameError on the `torch` forward-ref, then ConfigValueError on the
        # container union), crashing training. Instead, a serialization-safe summary dict
        # (produced by `_sanitize_config_for_logging`) is re-injected below so loggers
        # show the architecture; the real config object is persisted straight into the
        # checkpoint in `on_save_checkpoint` so `load_from_checkpoint` still receives
        # the actual `SCModelConfigBase`.
        self.save_hyperparameters(ignore=["tokenizer", "model_config"])
        # Re-expose the architecture to loggers in a serialization-safe form. The raw
        # PretrainedConfig is excluded above (its v5 dtype field breaks OmegaConf); the
        # real object is still persisted into the checkpoint by on_save_checkpoint for
        # load_from_checkpoint. Loggers read hparams_initial (a frozen snapshot), so we
        # must update it too, not just self.hparams.
        model_config_summary = _sanitize_config_for_logging(self.model_config)
        self.hparams["model_config"] = model_config_summary
        if hasattr(self, "_hparams_initial") and self._hparams_initial is not None:
            self._hparams_initial["model_config"] = model_config_summary

    def update_metrics(
        self,
        labels: torch.Tensor,
        outputs: SequenceClassifierOutputWithEmbeddings,
        split: Literal["test", "train", "validation"],
    ):
        """
        Process model outputs and calculate metrics for the given split.

        Extracts and formats inputs for each task's metrics, then applies the
        appropriate metric collection based on the data split.

        Args:
        ----
            labels: Dictionary of ground truth labels for each task
            outputs: Model output object containing logits
            split: Data split name ("test", "train", "validation")

        Returns:
        -------
            Dictionary of metric values from the appropriate metrics collection

        """
        model_outputs = {}
        gt_labels = {}
        metric_inputs = [
            loss_task.extract_metric_inputs(outputs.logits, labels)
            for loss_task in self.loss_tasks
        ]
        # Filter out None results (e.g., from conditional decoders like MVC)
        metric_inputs = [mi for mi in metric_inputs if mi is not None]

        duplicated_metric_keys = [
            k for k, v in Counter([i[0] for i in metric_inputs]).items() if v > 1
        ]
        predictions = calculate_predictions(self.loss_tasks, outputs.logits)
        for metric_key, task_outputs, task_labels in metric_inputs:
            if metric_key in duplicated_metric_keys:
                task_outputs = predictions[metric_key].reshape(task_labels.shape)
                if metric_key in model_outputs:
                    continue
            # ignore -100 labels explicitly when dealing with PCC-type outputs
            if task_labels.shape == task_outputs.shape:
                ignore_mask = task_labels != -100
                task_labels = task_labels[ignore_mask]
                task_outputs = task_outputs[ignore_mask]
            model_outputs[metric_key] = task_outputs
            gt_labels[metric_key] = task_labels

        # Filter out metric keys that don't have predictions
        # (e.g., MVC decoders may not produce outputs if embeddings not provided)
        if not model_outputs:
            return {}

        # Call metrics individually for keys that have data
        metrics_wrapper = self.split_metrics(split)
        results = {}
        for metric_key in model_outputs.keys():
            if metric_key in metrics_wrapper.task_metrics:
                metric = metrics_wrapper.task_metrics[metric_key]
                results[metric_key] = metric(
                    model_outputs[metric_key], gt_labels[metric_key]
                )

        return results

    def initialize_metrics(self):
        # Count how many tasks share each metric_key
        metric_key_counts = Counter(lt.metric_key for lt in self.loss_tasks)

        metrics_dict = {}
        for loss_task in self.loss_tasks:
            # Perplexity needs logits, but duplicated metric_keys use predictions
            exclude = (
                {"perplexity"} if metric_key_counts[loss_task.metric_key] > 1 else None
            )
            metrics_dict[loss_task.metric_key] = loss_task.get_metrics(exclude=exclude)

        self.train_metrics = MultitaskWrapper(metrics_dict).clone()
        self.val_metrics = MultitaskWrapper(metrics_dict).clone()
        self.test_metrics = MultitaskWrapper(metrics_dict).clone()

        deque_len = self.trainer_config.batch_prediction_behavior
        if not isinstance(deque_len, int):
            deque_len = None
        self.val_batch_predictions = defaultdict(lambda: deque(maxlen=deque_len))
        self.test_batch_predictions = defaultdict(lambda: deque(maxlen=deque_len))

    def on_test_start(self) -> None:
        self.test_batch_predictions.clear()

    def on_validation_start(self) -> None:
        self.val_batch_predictions.clear()

    def on_save_checkpoint(self, checkpoint: dict) -> None:
        """
        Persist ``model_config`` into the checkpoint hyper_parameters.

        It is excluded from ``save_hyperparameters`` (see ``__init__``) so loggers do
        not try to OmegaConf-serialise the transformers >= 5 config dataclass. We add the
        real object back here, after Lightning has populated ``hyper_parameters``, so that
        ``load_from_checkpoint`` receives it as a constructor argument.
        """
        super().on_save_checkpoint(checkpoint)
        hparams = checkpoint.setdefault(self.CHECKPOINT_HYPER_PARAMS_KEY, {})
        hparams["model_config"] = self.model_config

    def on_load_checkpoint(self, checkpoint: dict) -> None:
        """Migrate old checkpoint formats before Lightning loads them."""
        if "state_dict" not in checkpoint:
            return

        from run.migrate_checkpoints_to_multitask import (
            convert_mlm_to_multitask,
            convert_seqcls_to_multitask,
            detect_checkpoint_type,
        )

        # Remove "model." prefix for detection
        cleaned = {
            k[6:] if k.startswith("model.") else k: v
            for k, v in checkpoint["state_dict"].items()
        }

        ckpt_type, label_name = detect_checkpoint_type(cleaned)
        if ckpt_type == "multitask":
            return

        logger.info(f"Migrating {ckpt_type} checkpoint")

        if ckpt_type == "mlm_or_seqlabel":
            migrated = convert_mlm_to_multitask(cleaned)
        elif ckpt_type in ("sequence_classification", "multitask_classifier"):
            migrated = convert_seqcls_to_multitask(cleaned, label_name=label_name)
        else:
            raise ValueError(f"Unknown checkpoint type: {ckpt_type}")

        checkpoint["state_dict"] = {f"model.{k}": v for k, v in migrated.items()}

    def split_batch_predictions(self, split):
        if split == "test":
            return self.test_batch_predictions
        if split == "validation":
            return self.val_batch_predictions

        raise ValueError(f"No batch predictions for split: {split}")

    def split_metrics(
        self, split: Literal["test", "train", "validation"]
    ) -> MultitaskWrapper:
        if split == "test":
            return self.test_metrics
        if split == "train":
            return self.train_metrics
        if split == "validation":
            return self.val_metrics
        raise ValueError(f"Invalid metrics object {split}")

    def forward(self, batch) -> dict:  # type: ignore[override]
        """
        Forward pass of the model.

        Args:
        ----
            batch (dict): Batch of data.

        Returns:
        -------
            dict: Dictionary containing the model outputs.

        """
        return self.model(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            labels=batch.get("labels"),
        )

    def training_step(self, batch, batch_idx):
        labels = batch["labels"]
        batch_size = batch["input_ids"].shape[0]

        outputs = self.model(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            labels=labels,
        )

        all_losses = calculate_losses(self.loss_tasks, outputs.logits, labels)
        loss = all_losses["loss"]
        step_metrics = self.update_metrics(labels, outputs, split="train")

        with torch.no_grad():
            self.log_losses(
                all_losses, batch_size, on_step=True, on_epoch=True, sync_dist=True
            )
            self.log_metrics(
                step_metrics, split="train", batch_size=batch_size, suffix="_step"
            )

            # Diagnostic logging for decoder projection (every 1000 steps)
            if batch_idx % 1000 == 0:
                self._log_decoder_projection_diagnostics()

        if loss != 0.0:
            return loss
        else:
            return None

    def validation_step(self, batch, batch_idx):
        labels = batch["labels"]
        batch_size = batch["input_ids"].shape[0]

        outputs = self.model(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            labels=labels,
        )

        all_losses = calculate_losses(self.loss_tasks, outputs.logits, labels)
        loss = all_losses["loss"]
        self.update_metrics(labels, outputs, split="validation")

        with torch.no_grad():
            if self.trainer_config.batch_prediction_behavior:
                self.record_batch_predictions(batch, outputs, "validation")
            self.log_losses(
                all_losses,
                batch_size,
                split="validation",
                on_step=False,
                on_epoch=True,
                sync_dist=True,
            )

        return loss

    def test_step(self, batch, batch_idx):
        labels = batch["labels"]
        batch_size = batch["input_ids"].shape[0]

        outputs = self.model(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            labels=labels,
        )

        all_losses = calculate_losses(self.loss_tasks, outputs.logits, labels)
        loss = all_losses["loss"]
        step_metrics = self.update_metrics(labels, outputs, split="test")
        with torch.no_grad():
            if self.trainer_config.batch_prediction_behavior:
                self.record_batch_predictions(batch, outputs, "test")
            self.log_metrics(step_metrics, split="test", batch_size=batch_size)
            self.log_losses(
                all_losses,
                batch_size,
                split="test",
                on_step=False,
                on_epoch=True,
                sync_dist=True,
            )
        return loss

    def predict_step(self, batch, batch_idx, dataloader_idx=0):
        outputs = self.model(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            output_hidden_states=True,
        )

        return self.get_predict_step_output(batch, outputs)

    def get_predict_step_output(self, batch, outputs):
        predictions_dict = {}
        embeddings = get_embeddings_from_outputs(
            outputs,
            batch["attention_mask"],
            pooling_method=self.trainer_config.pooling_method,
        )
        predictions_dict["embeddings"] = embeddings.to(torch.float32).cpu().numpy()

        for key in self.sample_metadata_keys:
            if key in batch:
                predictions_dict[key] = batch[key]

        for loss_task in filter(
            lambda x: isinstance(x.source, LabelSource), self.loss_tasks
        ):
            metric_key = loss_task.metric_key
            predictions_dict[f"{metric_key}_predictions"] = loss_task.get_predictions(
                outputs.logits
            )
            predictions_dict[f"{metric_key}_logits"] = (
                outputs.logits[metric_key].cpu().numpy()
            )
        return predictions_dict

    def log_losses(
        self,
        all_losses,
        batch_size,
        split="train",
        prefix="",
        suffix="",
        on_step=True,
        on_epoch=False,
        sync_dist=False,
    ):
        # note: 'validation/loss' is hardcoded as the metric to monitor for best
        # checkpoint saving, dont change the string without syncing checkpointing code
        for loss_name, loss_value in all_losses.items():
            self.log(
                f"{split}/{prefix}{loss_name}{suffix}",
                loss_value,
                batch_size=batch_size,
                on_step=on_step,
                on_epoch=on_epoch,
                sync_dist=sync_dist,
                prog_bar=True,
            )

    def log_metrics(
        self,
        computed_metrics,
        split,
        batch_size: int | None = None,
        suffix="",
        on_step=True,
        on_epoch=False,
        sync_dist=False,
    ):
        for label, metric_collection in computed_metrics.items():
            for metric_name, metric_or in metric_collection.items():
                if "confusion_matrix" in metric_name:
                    continue
                if (
                    "auc" in metric_name and metric_or.numel() > 1
                ):  # # If in case for the multi-label classification with no reduction
                    metric_or[torch.isnan(metric_or)] = 0.5
                    metric_or[metric_or == 0] = 0.5
                    metric = metric_or.mean()
                else:
                    metric = metric_or
                self.log(
                    f"{split}/{label}_{metric_name}{suffix}",
                    metric,
                    sync_dist=sync_dist,
                    on_epoch=on_epoch,
                    on_step=on_step,
                    batch_size=batch_size,
                )

    def get_prediction_active_keys(self, label_task_only=False):
        """Returns a list of keys to save batch predictions."""
        active_keys = {
            loss_task.metric_key: loss_task
            for loss_task in self.loss_tasks
            if loss_task.objective.name
            != "hce"  # FIXED: Check objective.name instead of loss_display_name
            and (not label_task_only or isinstance(loss_task.source, LabelSource))
        }
        return active_keys

    def record_batch_predictions(self, batch, outputs, split):
        predictions = calculate_predictions(self.loss_tasks, outputs.logits)
        # predictions are on the level of the field, not the loss task
        # each field/label gets all the logits combined for the tracking code
        active_keys = self.get_prediction_active_keys()
        for _, loss_task in active_keys.items():
            batch_tensors = loss_task.concat_batch_tensors(batch, outputs, predictions)
            batch_tensors = batch_tensors.detach().cpu()
            self.split_batch_predictions(split)[loss_task.metric_key].append(
                batch_tensors
            )

        for key in self.sample_metadata_keys:
            if key in batch:
                self.split_batch_predictions(split)[key].append(batch[key])

    def on_test_epoch_end(self):
        self._shared_test_val_on_end("test")

    def on_validation_epoch_end(self) -> None:
        self.log_epoch_metrics_and_reset("validation")
        self._shared_test_val_on_end("validation")

    def on_train_epoch_start(self) -> None:
        # This is a temporary partial fix for the issue: https://github.com/Lightning-AI/pytorch-lightning/issues/19604
        if self.global_step > 0:
            self.log_epoch_metrics_and_reset("train", suffix="_epoch")

    def _shared_test_val_on_end(self, split: str):
        if not self.trainer_config.batch_prediction_behavior:
            logger.warning(
                "Unable to calculate rich metrics because batches were not tracked. "
                'Please re-run with `trainer_config.batch_prediction_behavior` set to "track" or "dump"'
            )
            return
        self.process_batch_predictions(split)
        logger.info(f"plotting batch_predictions for split {split}")
        self.plot_batch_predictions_for_split(split)

        logger.info(f"logging token level errors for split {split}")
        self.log_token_level_errors_for_split(split)

        if self.trainer_config.batch_prediction_behavior == "dump":
            logger.info(f"dumping batch predictions {split}")

            self.dump_batch_predictions(split)
        if self.trainer_config.batch_prediction_behavior == "dump_token_level_errors":
            for metric_key, gene_level_error in self.token_level_errors.items():
                ofname = f"{split}_token_level_errors_{metric_key}_iteration_{self.global_step}.csv"
                gene_level_error.to_csv(Path(self.logger.log_dir) / ofname)

    def log_token_level_errors_for_split(self, split):
        if len(self.get_supported_field_metric_keys()) == 0:
            return

        for metric_key, gene_level_error in self.token_level_errors.items():
            gene_metrics = get_gene_metrics_from_gene_errors(gene_level_error)
            for k, v in gene_metrics.items():
                if hasattr(self.logger.experiment, "add_scalar"):
                    self.logger.experiment.add_scalar(
                        f"{split}/{metric_key}_{k}", v, self.global_step
                    )
            best_genes, worst_genes = get_best_and_worst_genes(gene_level_error)
            cl = clearml.Logger.current_logger()
            if cl:
                cl.report_table(
                    f"Best performing common genes {metric_key} (top decile nonzero count, lowest avg err)",
                    series=split,
                    iteration=self.global_step,
                    table_plot=best_genes,
                )
                cl.report_table(
                    f"Worst performing common genes {metric_key} (top decile nonzero count, highest avg err)",
                    series=split,
                    iteration=self.global_step,
                    table_plot=worst_genes,
                )

    def plot_batch_predictions_for_split(self, split):
        for field_metric_key in self.get_supported_field_metric_keys(
            limit_to_continuous_value_encoder=True
        ):
            preds_df = self.prediction_df[field_metric_key]
            if "delta_" in field_metric_key:
                field = [
                    f.field for f in self.loss_tasks if f.metric_key == field_metric_key
                ][0]
                gt_label = f"label_{field.field_name}"
                predicted_label = f"predicted_{field.field_name}"
                plot_only_non_zeros = False
            else:
                gt_label = "label_expressions"
                predicted_label = "predicted_expressions"
                plot_only_non_zeros = True

            logger.info(f"creating density plot for split {split}")
            self.create_and_log_predictions_density_plot(
                split,
                preds_df,
                suffix=field_metric_key,
                gt_label=gt_label,
                predicted_label=predicted_label,
                plot_only_non_zeros=plot_only_non_zeros,
            )
        for label_task in filter(
            lambda x: isinstance(x.source, LabelSource), self.loss_tasks
        ):
            preds_df = self.prediction_df.get(label_task.metric_key, None)
            if preds_df is not None:
                if label_task.label_column.is_regression_label:
                    gt_label = label_task.metric_key + "_label"
                    predicted_label = label_task.metric_key + "_prediction"
                    logger.info(f"creating density plot for {split}, {predicted_label}")
                    self.create_and_log_predictions_density_plot(
                        split,
                        preds_df,
                        gt_label=gt_label,
                        predicted_label=predicted_label,
                        suffix=label_task.metric_key,
                        plot_only_non_zeros=False,
                    )
                else:
                    logger.info(
                        f"creating accuracy by target for {split}, {label_task.source.name}"
                    )

                    self.create_and_log_accuracy_by_targets_w_ci(
                        split,
                        preds_df,
                        label_column_name=label_task.source.name,
                    )

    def dump_batch_predictions(self, split):
        active_keys = self.get_prediction_active_keys()
        for source_name, lt in active_keys.items():
            if isinstance(lt.source, FieldSource):
                columns = field_predictions_df_columns(
                    self.model_config.fields, lt.field
                )
                include_nonmasked = not isinstance(lt.source, WCEDFieldSource)
                preds_df = self._get_field_predictions_df(
                    split,
                    lt.metric_key,
                    include_nonmasked=include_nonmasked,
                    columns=columns,
                )
            else:
                preds_df = self._get_label_predictions_df(split, lt.source.name)
            ofname = f"{split}_{source_name}_iteration_{self.global_step}.csv"
            preds_df.to_csv(Path(self.logger.log_dir) / ofname)

    def create_and_log_accuracy_by_targets_w_ci(
        self, split, preds_df, label_column_name
    ):
        title = f"Accuracy with binomial CI per {label_column_name}"
        fig = plots.make_accuracy_by_target_plot(preds_df, label_column_name)
        cl = clearml.Logger.current_logger()
        if cl:
            cl.report_matplotlib_figure(
                title=f"{title} - {split}",
                series=split,
                figure=fig,
                iteration="",
            )
        plt.close(fig)

    def create_and_log_predictions_density_plot(
        self,
        split,
        preds_df,
        predicted_label="predicted_expressions",
        gt_label="label_expressions",
        plot_only_non_zeros=True,
        suffix="",
    ):
        if plot_only_non_zeros:
            mask = preds_df[gt_label] > 0
            mask &= preds_df[predicted_label] > 0
            nonzero_preds = preds_df[mask]
            logger.info(f"computed mask, new shape: {nonzero_preds.shape}")
            fig = plots.make_predictions_gt_density_plot(
                nonzero_preds,
                predicted_label=predicted_label,
                gt_label=gt_label,
            )
        else:
            fig = plots.make_predictions_gt_density_plot(
                preds_df,
                predicted_label=predicted_label,
                gt_label=gt_label,
            )
        cl = clearml.Logger.current_logger()
        if cl:
            cl.report_matplotlib_figure(
                title=f"Predicted expression vs ground truth expression {suffix}",
                series=split,
                figure=fig,
                iteration=self.global_step,
            )
        plt.close(fig)

    def _log_decoder_projection_diagnostics(self):
        """
        Log diagnostic metrics for decoder projection learning.

        Tracks:
        - Gradient norm: confirms gradients are flowing
        - Distance from identity: confirms projection is learning
        """
        for name, module in self.model.named_modules():
            if hasattr(module, "decoder_proj") and module.decoder_proj is not None:
                proj = module.decoder_proj

                # Gradient norm (confirms learning signal)
                if proj.weight.grad is not None:
                    grad_norm = proj.weight.grad.norm().item()
                    self.log(
                        f"decoder_proj/{name}/grad_norm",
                        grad_norm,
                        on_step=True,
                        on_epoch=False,
                        sync_dist=True,
                    )

                # Distance from identity (confirms movement)
                identity = torch.eye(
                    proj.weight.shape[0],
                    device=proj.weight.device,
                    dtype=proj.weight.dtype,
                )
                distance = (proj.weight - identity).norm().item()
                self.log(
                    f"decoder_proj/{name}/distance_from_identity",
                    distance,
                    on_step=True,
                    on_epoch=False,
                    sync_dist=True,
                )

    def configure_optimizers(self):
        optimizer_grouped_parameters = get_weight_decay_groups(
            self.trainer_config.weight_decay, self.model
        )
        optimizer = torch.optim.AdamW(
            optimizer_grouped_parameters,
            betas=self.trainer_config.betas,
            lr=self.trainer_config.learning_rate,
            eps=self.trainer_config.epsilon,
        )
        if self.trainer_config.lr_decay_steps:
            if self.trainer_config.lr_decay_steps == -1:
                num_training_steps = (
                    self.trainer.estimated_stepping_batches
                    - self.trainer_config.warmup_steps
                )
                logger.info(
                    f"Number of lr decay steps set at {num_training_steps} since -1 was asked"
                )
            else:
                if (
                    self.trainer_config.lr_decay_steps
                    > 2 * self.trainer.estimated_stepping_batches
                ):
                    logger.warning(
                        f"Asked for {self.trainer_config .lr_decay_steps} LR decay steps but the"
                        f" model will only be trained for {self.trainer.estimated_stepping_batches}"
                        " steps, this might be an oversight."
                    )
                num_training_steps = self.trainer_config.lr_decay_steps

            schedule = transformers.get_linear_schedule_with_warmup(
                optimizer,
                num_warmup_steps=self.trainer_config.warmup_steps,
                num_training_steps=num_training_steps
                + self.trainer_config.warmup_steps,
            )
            schedulers = [{"scheduler": schedule, "interval": "step"}]
        elif self.trainer_config.warmup_steps > 0:
            schedule = transformers.get_constant_schedule_with_warmup(
                optimizer,
                num_warmup_steps=self.trainer_config.warmup_steps,
            )
            schedulers = [{"scheduler": schedule, "interval": "step"}]
        else:
            schedulers = []

        return [optimizer], schedulers

    @rank_zero_only
    def save_transformer(
        self,
        save_dir: pathlib.Path,
        tokenizer: transformers.PreTrainedTokenizer | None = None,
    ):
        """
        Save the model and tokenizer to the specified directory.

        Args:
        ----
            save_dir (pathlib.Path): Directory to save the model to.
            tokenizer (transformers.PreTrainedTokenizer, optional): Tokenizer to save. Defaults to None.

        """
        save_dir.mkdir(parents=True, exist_ok=True)
        logger.info(f"Saving model to {save_dir}")
        self.model.save_pretrained(str(save_dir))
        if tokenizer is not None:
            logger.info(f"Saving tokenizer to {save_dir}")
            tokenizer.save_pretrained(
                str(save_dir), legacy_format=not tokenizer.is_fast
            )

    def compute_confusion_matrix_dict(self, prefix, cm_name="confusion_matrix"):
        metrics_obj = self.split_metrics(prefix)
        cm = {}
        for label in metrics_obj.task_metrics.keys():
            if cm_name in metrics_obj.task_metrics[label]:
                cm[label] = (
                    metrics_obj.task_metrics[label][cm_name].compute().cpu().numpy()
                )
                metrics_obj.task_metrics[label][cm_name].reset()
        return cm

    def log_epoch_metrics_and_reset(self, split, suffix=""):
        epoch_metrics = self.split_metrics(split).compute()
        self.log_metrics(
            epoch_metrics,
            split,
            suffix=suffix,
            on_epoch=True,
            on_step=False,
            sync_dist=True,
        )

        self.log_split_confusion_matrix(split)
        self.split_metrics(split).reset()

    def get_confusion_matrices(
        self, prefix, cm_types=("confusion_matrix", "nonzero_confusion_matrix")
    ):
        """Retrieve and reset confusion matrices from metrics."""
        metrics_obj = self.split_metrics(prefix)
        cm_dict = {name: {} for name in cm_types}

        for source_name, source_name_metrics in metrics_obj.task_metrics.items():
            for cm_name in cm_types:
                if cm_name in source_name_metrics:
                    cm_dict[cm_name][source_name] = (
                        source_name_metrics[cm_name].compute().cpu().numpy()
                    )
                    source_name_metrics[cm_name].reset()

        return cm_dict

    def log_confusion_matrices(self, split, cm_dict):
        """Log confusion matrices using ClearML."""
        if not clearml.Logger.current_logger():
            return

        for cm_type, cm_data in cm_dict.items():
            for source_name, cm in cm_data.items():
                labels = None
                # Try to get token values from tokenizer for field-based confusion matrices
                if cm_type == "confusion_matrix" and self.tokenizer is not None:
                    token_values = self.tokenizer.get_token_values(source_name)
                    if token_values is not None:
                        labels, cm = limit_confusion_matrix_to_numerical_labels(
                            token_values, cm
                        )
                elif self.label_dict and source_name in self.label_dict:
                    labels = [
                        k
                        for k, _ in sorted(
                            self.label_dict[source_name].items(), key=lambda x: x[1]
                        )
                    ]

                if cm_type == "nonzero_confusion_matrix":
                    labels = ["non-zero", "zero"]

                log_confusion_matrix_to_clearml(
                    cm, split, labels, source_name.capitalize(), self.global_step
                )

    def log_split_confusion_matrix(self, split):
        cm_dict = self.get_confusion_matrices(split)
        self.log_confusion_matrices(split, cm_dict)

    def process_batch_predictions(self, split):
        for metric_key in self.get_supported_field_metric_keys():
            field = [f.field for f in self.loss_tasks if f.metric_key == metric_key][0]
            columns = field_predictions_df_columns(self.model_config.fields, field)
            preds_df = self._get_field_predictions_df(
                split, metric_key, include_nonmasked=False, columns=columns
            )
            self.prediction_df[metric_key] = preds_df
            logger.info(f"calculating get_gene_level_expression_error for {metric_key}")
            try:
                self.token_level_errors[metric_key] = get_gene_level_expression_error(
                    preds_df
                )
            except Exception as e:
                logger.warning(
                    f"Unable to calculate gene level errors for {metric_key} due to {e}"
                )
        for label_metric_key in self.get_prediction_active_keys(label_task_only=True):
            self.prediction_df[label_metric_key] = self._get_label_predictions_df(
                split, label_metric_key
            )

    def get_supported_field_metric_keys(
        self, limit_to_continuous_value_encoder=False
    ) -> set[str]:
        is_supported_filter = (
            lambda lt: isinstance(lt.source, FieldSource)
            and "expressions" in lt.source.name
        )
        if limit_to_continuous_value_encoder:
            filter_func = (
                lambda lt: is_supported_filter(lt)
                and lt.field.tokenization_strategy == "continuous_value_encoder"
            )
        else:
            filter_func = is_supported_filter
        return {lt.metric_key for lt in filter(filter_func, self.loss_tasks)}

    def _get_field_predictions_df(self, split, metric_key, include_nonmasked, columns):
        predictions_list = self.split_batch_predictions(split)[metric_key]
        if "genes" in self.tokenizer.field_to_tokenizer_map:
            id2gene = {v: k for k, v in self.tokenizer.get_field_vocab("genes").items()}
        elif "dna_chunks" in self.tokenizer.field_to_tokenizer_map:
            id2gene = {
                v: k for k, v in self.tokenizer.get_field_vocab("dna_chunks").items()
            }
        else:
            raise ValueError("Expected 'genes'/'dna_chunks' tokenizer field missing")
        sample_level_metadata = {}
        for key in self.sample_metadata_keys:
            if key in self.split_batch_predictions(split):
                sample_level_metadata[key] = list(
                    chain.from_iterable(self.split_batch_predictions(split)[key])
                )

        return create_field_predictions_df(
            predictions_list=predictions_list,
            id2gene=id2gene,
            columns=columns,
            sample_names=sample_level_metadata.pop("cell_name", None),
            include_nonmasked=include_nonmasked,
            sample_level_metadata=sample_level_metadata,
        )

    def _get_label_predictions_df(self, split, label_name):
        predictions_list = self.split_batch_predictions(split)[label_name]
        if "cell_name" in self.split_batch_predictions(split):
            sample_names = list(
                chain.from_iterable(self.split_batch_predictions(split)["cell_name"])
            )
        else:
            sample_names = None
        return create_label_predictions_df(
            predictions_list, label_name, sample_names, self.label_dict[label_name]
        )

    def log_table(self, split, table_title, df):
        cl = clearml.Logger.current_logger()
        if cl:
            cl.report_table(
                title=table_title,
                series=split,
                iteration=self.global_step,
                table_plot=df,
            )


def get_weight_decay_groups(weight_decay, model):
    """Code from MinGPT https://github.com/karpathy/minGPT/blob/master/mingpt/model.py."""
    if weight_decay is not None:
        decay = set()
        no_decay = set()
        # Import here to avoid circular dependency
        from bmfm_targets.models.predictive.layers import (
            FieldDecoder,
            PerceiverWCEDDecoder,
        )

        whitelist_weight_modules = (torch.nn.Linear,)
        # Matched on their own `weight` only: the Perceiver also contains LayerNorms
        decoder_weight_modules = (FieldDecoder, PerceiverWCEDDecoder)
        blacklist_weight_modules = (
            torch.nn.LayerNorm,
            torch.nn.Embedding,
            torch.nn.Conv2d,
        )
        for mn, m in model.named_modules():
            for pn, p in m.named_parameters():
                fpn = f"{mn}.{pn}" if mn else pn  # full param name
                # random note: because named_modules and named_parameters are recursive
                # we will see the same tensors p many many times. but doing it this way
                # allows us to know which parent module any tensor p belongs to...

                # Skip if already categorized (avoids double-counting in recursive traversal)
                if fpn in decay or fpn in no_decay:
                    continue

                if (
                    pn.endswith("bias")
                    or pn.endswith("basis")
                    or pn.endswith("scale")
                    or pn.endswith("aux_tokens")
                ):
                    # all biases will not be decayed
                    no_decay.add(fpn)
                elif "lora_magnitude_vector" in pn:
                    no_decay.add(fpn)
                elif pn.endswith("weight") and isinstance(m, blacklist_weight_modules):
                    # weights of blacklist modules will NOT be weight decayed
                    # Check blacklist BEFORE whitelist to give blacklist precedence
                    no_decay.add(fpn)
                elif pn.endswith("weight") and isinstance(m, whitelist_weight_modules):
                    # weights of whitelist modules will be weight decayed
                    decay.add(fpn)
                elif pn == "weight" and isinstance(m, decoder_weight_modules):
                    decay.add(fpn)

        # validate that we considered every parameter
        param_dict = dict(model.named_parameters())
        inter_params = decay & no_decay
        union_params = decay | no_decay
        assert (
            len(inter_params) == 0
        ), f"parameters {str(inter_params)} made it into both decay/no_decay sets!"
        assert (
            len(param_dict.keys() - union_params) == 0
        ), f"parameters {str(param_dict.keys() - union_params)} were not separated into either decay/no_decay set!"

        # create the pytorch optimizer object
        optim_groups = [
            {
                "params": [param_dict[pn] for pn in sorted(decay)],
                "weight_decay": weight_decay,
            },
            {
                "params": [param_dict[pn] for pn in sorted(no_decay)],
                "weight_decay": 0.0,
            },
        ]
    else:
        optim_groups = [
            {
                "params": [p for n, p in model.named_parameters()],
                "weight_decay": 0.0,
            },
        ]

    return optim_groups
