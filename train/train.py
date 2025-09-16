import json
from dataclasses import field, dataclass
from typing import Optional, List
import huggingface_hub
import sys
sys.path.append('./')
from data.dataset import ConversationDataset, CollatorWithPadding
from data.utils import load_pos_neg_data_with_prompts
import torch
import torch.nn.functional as F
import transformers
from transformers import Trainer
import logging
from peft import LoraConfig, get_peft_model, TaskType
from torch.utils.data import Subset, DataLoader
import numpy as np

logging.basicConfig(level=logging.INFO)


@dataclass
class TrainingArguments(transformers.TrainingArguments):
    model_name_or_path: str = field(default="google/flan-t5-base")
    model_max_length: int = 4096
    task_name: str = None
    template: str = None
    pos_path: str = field(default=None)
    neg_path: str = field(default=None)
    prompt_path: str = field(default=None)
    question_path: str = field(default=None)
    pos_num: int = field(default=1000)
    neg_num: int = field(default=1000)
    cache_dir: Optional[str] = field(default=None)
    optim: str = field(default="adamw_torch")
    per_device_train_batch_size = 8
    learning_rate: float = 5e-5
    num_train_epochs: int = 3
    subset_m: int = 512
    subset_seed: Optional[int] = None


class NATTrainer(Trainer):
    """Trainer that computes per-sample losses to log batch and epoch stats."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._current_epoch_losses: List[float] = []

    def compute_loss(self, model, inputs, return_outputs=False):
        # Separate metadata from model inputs
        labels = inputs.get("labels")
        is_positive = inputs.pop("is_positive", None)
        outputs = model(**inputs)
        logits = outputs.get("logits")
        if logits is None or labels is None:
            # Fallback to default behavior
            return (outputs["loss"], outputs) if return_outputs else outputs["loss"]

        # Compute per-sample loss for causal LM with ignore_index=-100
        # Shift for next-token prediction
        shift_logits = logits[:, :-1, :].to(torch.float32)
        shift_labels = labels[:, 1:]
        # Compute token losses
        token_losses = F.cross_entropy(
            shift_logits.transpose(1, 2),
            shift_labels,
            reduction="none",
            ignore_index=-100,
        )  # shape: (batch, seq_len-1)
        valid_mask = (shift_labels != -100).to(token_losses.dtype)
        per_sample_sums = (token_losses * valid_mask).sum(dim=1)
        per_sample_counts = valid_mask.sum(dim=1).clamp_min(1)
        per_sample_losses = per_sample_sums / per_sample_counts

        # Log batch statistics (overall)
        with torch.no_grad():
            batch_max = per_sample_losses.max().item()
            batch_min = per_sample_losses.min().item()
            batch_mean = per_sample_losses.mean().item()
            # Use population std (unbiased=False)
            batch_std = per_sample_losses.float().std(unbiased=False).item()
            batch_median = per_sample_losses.median().item()
        self.log({
            "batch_loss/max": batch_max,
            "batch_loss/min": batch_min,
            "batch_loss/mean": batch_mean,
            "batch_loss/std": batch_std,
            "batch_loss/median": batch_median,
        })

        # If pos/neg flags provided, log split stats too
        if is_positive is not None:
            with torch.no_grad():
                pos_mask = (is_positive == 1)
                neg_mask = (is_positive == 0)
                def masked_stats(losses, mask):
                    if mask.any():
                        vals = losses[mask]
                        return {
                            "max": vals.max().item(),
                            "min": vals.min().item(),
                            "mean": vals.mean().item(),
                            "std": vals.float().std(unbiased=False).item(),
                            "median": vals.median().item(),
                        }
                    return None
                pos_stats = masked_stats(per_sample_losses, pos_mask)
                neg_stats = masked_stats(per_sample_losses, neg_mask)
            if pos_stats:
                self.log({f"batch_loss_pos/{k}": v for k, v in pos_stats.items()})
            if neg_stats:
                self.log({f"batch_loss_neg/{k}": v for k, v in neg_stats.items()})

        # Accumulate for epoch-level stats
        losses_list = per_sample_losses.detach().cpu().tolist()
        self._current_epoch_losses.extend(losses_list)
        if is_positive is not None:
            if not hasattr(self, "_current_epoch_pos_losses"):
                self._current_epoch_pos_losses = []
                self._current_epoch_neg_losses = []
            is_pos_np = is_positive.detach().cpu().numpy().tolist()
            for loss_val, flag in zip(losses_list, is_pos_np):
                if flag == 1:
                    self._current_epoch_pos_losses.append(loss_val)
                else:
                    self._current_epoch_neg_losses.append(loss_val)

        # Return token-weighted mean loss (matches HF default behavior)
        total_loss = (token_losses * valid_mask).sum()
        total_tokens = valid_mask.sum().clamp_min(1)
        loss = total_loss / total_tokens
        return (loss, outputs) if return_outputs else loss


class LossLoggingCallback(transformers.TrainerCallback):
    """Logs epoch-level loss stats and percentiles on a fixed seeded subset."""

    def __init__(self, subset_m: int, subset_seed: Optional[int] = None, trainer: Optional[NATTrainer] = None):
        super().__init__()
        self.subset_m = subset_m
        self.subset_seed = subset_seed
        self.subset_indices: Optional[List[int]] = None
        self._subset_loader: Optional[DataLoader] = None
        self._trainer: Optional[NATTrainer] = trainer

    def on_train_begin(self, args, state, control, model=None, tokenizer=None, **kwargs):
        trainer: NATTrainer = self._trainer or kwargs.get("trainer")
        if trainer is None:
            raise RuntimeError("LossLoggingCallback requires a trainer reference. Pass trainer=trainer when constructing the callback.")
        dataset = trainer.train_dataset
        num_samples = len(dataset)
        m = min(self.subset_m, num_samples)
        rng = np.random.default_rng(self.subset_seed if self.subset_seed is not None else args.seed)
        self.subset_indices = rng.choice(num_samples, size=m, replace=False).tolist()
        # Persist chosen indices for reproducibility
        try:
            output_path = f"{args.output_dir}/fixed_subset_indices.json"
            with open(output_path, "w") as f:
                json.dump(self.subset_indices, f)
        except Exception as e:
            logging.warning(f"Failed to save subset indices: {e}")

        subset = Subset(dataset, self.subset_indices)
        self._subset_loader = DataLoader(
            subset,
            batch_size=args.per_device_eval_batch_size or args.per_device_train_batch_size,
            shuffle=False,
            collate_fn=trainer.data_collator,
        )

    def on_epoch_begin(self, args, state, control, **kwargs):
        trainer: NATTrainer = self._trainer or kwargs.get("trainer")
        trainer._current_epoch_losses = []
        trainer._current_epoch_pos_losses = []
        trainer._current_epoch_neg_losses = []

    @torch.no_grad()
    def on_epoch_end(self, args, state, control, **kwargs):
        trainer: NATTrainer = self._trainer or kwargs.get("trainer")
        device = trainer.model.device

        # Epoch-level stats over all training samples seen this epoch
        epoch_losses = np.array(trainer._current_epoch_losses, dtype=np.float32)
        if epoch_losses.size > 0:
            epoch_stats = {
                "epoch_loss/mean": float(epoch_losses.mean()),
                "epoch_loss/max": float(epoch_losses.max()),
                "epoch_loss/min": float(epoch_losses.min()),
                "epoch_loss/std": float(epoch_losses.std(ddof=0)),
                "epoch_loss/median": float(np.median(epoch_losses)),
                "epoch_loss/iqr": float(np.percentile(epoch_losses, 75) - np.percentile(epoch_losses, 25)),
            }
            trainer.log(epoch_stats)

        # Epoch-level split stats
        if hasattr(trainer, "_current_epoch_pos_losses") and len(trainer._current_epoch_pos_losses) > 0:
            pos_np = np.array(trainer._current_epoch_pos_losses, dtype=np.float32)
            trainer.log({
                "epoch_loss_pos/mean": float(pos_np.mean()),
                "epoch_loss_pos/max": float(pos_np.max()),
                "epoch_loss_pos/min": float(pos_np.min()),
                "epoch_loss_pos/std": float(pos_np.std(ddof=0)),
                "epoch_loss_pos/median": float(np.median(pos_np)),
                "epoch_loss_pos/iqr": float(np.percentile(pos_np, 75) - np.percentile(pos_np, 25)),
            })
        if hasattr(trainer, "_current_epoch_neg_losses") and len(trainer._current_epoch_neg_losses) > 0:
            neg_np = np.array(trainer._current_epoch_neg_losses, dtype=np.float32)
            trainer.log({
                "epoch_loss_neg/mean": float(neg_np.mean()),
                "epoch_loss_neg/max": float(neg_np.max()),
                "epoch_loss_neg/min": float(neg_np.min()),
                "epoch_loss_neg/std": float(neg_np.std(ddof=0)),
                "epoch_loss_neg/median": float(np.median(neg_np)),
                "epoch_loss_neg/iqr": float(np.percentile(neg_np, 75) - np.percentile(neg_np, 25)),
            })

        # Percentiles on fixed subset (overall & split)
        if self._subset_loader is not None:
            was_training = trainer.model.training
            trainer.model.eval()
            subset_losses: List[float] = []
            subset_pos_losses: List[float] = []
            subset_neg_losses: List[float] = []
            for batch in self._subset_loader:
                batch = {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}
                is_positive = batch.pop("is_positive", None)
                outputs = trainer.model(**batch)
                logits = outputs.get("logits")
                labels = batch.get("labels")
                if logits is None or labels is None:
                    continue
                shift_logits = logits[:, :-1, :].to(torch.float32)
                shift_labels = labels[:, 1:]
                token_losses = F.cross_entropy(
                    shift_logits.transpose(1, 2),
                    shift_labels,
                    reduction="none",
                    ignore_index=-100,
                )
                valid_mask = (shift_labels != -100).to(token_losses.dtype)
                per_sample_sums = (token_losses * valid_mask).sum(dim=1)
                per_sample_counts = valid_mask.sum(dim=1).clamp_min(1)
                per_sample_losses = per_sample_sums / per_sample_counts
                subset_losses.extend(per_sample_losses.detach().cpu().tolist())
                if is_positive is not None:
                    is_pos = is_positive.detach().cpu().numpy().tolist()
                    for loss_val, flag in zip(per_sample_losses.detach().cpu().tolist(), is_pos):
                        if flag == 1:
                            subset_pos_losses.append(loss_val)
                        else:
                            subset_neg_losses.append(loss_val)

            if was_training:
                trainer.model.train()

            if len(subset_losses) > 0:
                subset_losses_np = np.array(subset_losses, dtype=np.float32)
                percentiles = np.percentile(subset_losses_np, np.arange(0, 101, 1))
                percentile_logs = {f"subset_loss/p{p}": float(val) for p, val in zip(range(0, 101, 1), percentiles)}
                # Basic stats as well
                percentile_logs.update({
                    "subset_loss/mean": float(subset_losses_np.mean()),
                    "subset_loss/max": float(subset_losses_np.max()),
                    "subset_loss/min": float(subset_losses_np.min()),
                    "subset_loss/std": float(subset_losses_np.std(ddof=0)),
                    "subset_loss/median": float(np.median(subset_losses_np)),
                    "subset_loss/iqr": float(np.percentile(subset_losses_np, 75) - np.percentile(subset_losses_np, 25)),
                })
                trainer.log(percentile_logs)

            # Split subset percentiles
            if len(subset_pos_losses) > 0:
                pos_np = np.array(subset_pos_losses, dtype=np.float32)
                p = np.percentile(pos_np, np.arange(0, 101, 1))
                logs = {f"subset_loss_pos/p{pp}": float(val) for pp, val in zip(range(0, 101, 1), p)}
                logs.update({
                    "subset_loss_pos/mean": float(pos_np.mean()),
                    "subset_loss_pos/max": float(pos_np.max()),
                    "subset_loss_pos/min": float(pos_np.min()),
                    "subset_loss_pos/std": float(pos_np.std(ddof=0)),
                    "subset_loss_pos/median": float(np.median(pos_np)),
                    "subset_loss_pos/iqr": float(np.percentile(pos_np, 75) - np.percentile(pos_np, 25)),
                })
                trainer.log(logs)
            if len(subset_neg_losses) > 0:
                neg_np = np.array(subset_neg_losses, dtype=np.float32)
                p = np.percentile(neg_np, np.arange(0, 101, 1))
                logs = {f"subset_loss_neg/p{pp}": float(val) for pp, val in zip(range(0, 101, 1), p)}
                logs.update({
                    "subset_loss_neg/mean": float(neg_np.mean()),
                    "subset_loss_neg/max": float(neg_np.max()),
                    "subset_loss_neg/min": float(neg_np.min()),
                    "subset_loss_neg/std": float(neg_np.std(ddof=0)),
                    "subset_loss_neg/median": float(np.median(neg_np)),
                    "subset_loss_neg/iqr": float(np.percentile(neg_np, 75) - np.percentile(neg_np, 25)),
                })
                trainer.log(logs)


def train():
    parser = transformers.HfArgumentParser(TrainingArguments)
    args = parser.parse_args_into_dataclasses()[0]

    # Seed everything for reproducibility
    transformers.set_seed(args.seed)

    # data_list = load_data("data/AgentInstruct.json")
    # Use same data ratio as the original paper
    # data_list = load_agenttuning_data()[:args.num_data]
    # data_list = load_data(args.data_path)[:args.num_data]
    data_list = load_pos_neg_data_with_prompts(
        task_name=args.task_name,
        pos_path=args.pos_path,
        neg_path=args.neg_path,
        prompt_path=args.prompt_path,
        template=args.template,
        question_path=args.question_path,
        pos_num=args.pos_num,
        neg_num=args.neg_num,
        seed=args.seed,
    )

    print(f"Data length: {len(data_list)} Neg num: {args.neg_num}")

    tokenizer = transformers.LlamaTokenizer.from_pretrained(
        args.model_name_or_path,
        cache_dir=args.cache_dir,
        max_length=args.model_max_length,
        truncation=True,
    )
    tokenizer.pad_token_id = tokenizer.eos_token_id

    dataset = ConversationDataset(
        tokenizer=tokenizer,
        organized_data=data_list,
        conv_template_name="llama-2",
        task_name=args.task_name,
        max_length=args.model_max_length,
        positive_only=False,
    )

    collator = CollatorWithPadding(tokenizer=tokenizer)

    model = transformers.LlamaForCausalLM.from_pretrained(
        args.model_name_or_path,
        cache_dir=args.cache_dir,
        torch_dtype=torch.bfloat16,
        use_flash_attention_2=False,
        attn_implementation="sdpa",
        use_cache=False if args.gradient_checkpointing else True,  # this is needed for gradient checkpointing
    )
    # model.resize_token_embeddings(len(tokenizer))
    # model.config.pad_token_id = tokenizer.pad_token_id

    # Enable LoRA (adapter-only training) with r=32
    lora_config = LoraConfig(
        r=32,
        task_type=TaskType.CAUSAL_LM,
        bias="none",
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
    )
    model = get_peft_model(model, lora_config)

    trainer = NATTrainer(
        model,
        tokenizer=tokenizer,
        args=args,
        train_dataset=dataset,
        data_collator=collator,
    )

    # Register callback for epoch-end logging and fixed subset percentiles
    trainer.add_callback(LossLoggingCallback(subset_m=args.subset_m, subset_seed=args.subset_seed, trainer=trainer))

    trainer.train()
    tokenizer.save_pretrained(args.output_dir)
    trainer.save_model(args.output_dir)


if __name__ == "__main__":
    train()