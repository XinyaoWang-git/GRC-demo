"""Training, evaluation, and locked-test entry point.

The run root is a directory that holds the configuration, the teacher backbone
code, and the data layout below. Nothing in this file depends on the dataset
name, so the same entry point serves Twitter-2015 and Twitter-2017.

    <run-root>/
        config.json
        source/                     # teacher backbone code, cloned separately
        assets/
            model_best/             # tokenizer and encoder for the text branch
            bert-base-uncased/      # tokenizer for the query branch
            official_checkpoint/    # frozen teacher checkpoint
            finetune_dataset/<dataset_dir>/{train,dev,test}/*.pkl
        runs/                       # written by this script

Usage, from anywhere::

    python -m tce_utility.train --root /path/to/run --stage smoke
    python -m tce_utility.train --root /path/to/run --stage run
    python -m tce_utility.train --root /path/to/run --stage eval \
        --checkpoint runs/seed1200/best.pt --split test

The three stages are ordered. ``smoke`` checks the interface on one batch and
records the checkpoint and code hashes. ``run`` trains the seeds named in the
config, selects on the development split, and only then opens the test split.
``eval`` scores an existing checkpoint on one split.
"""

import argparse
import gc
import hashlib
import json
import os
import random
import sys
from contextlib import nullcontext
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch.utils.data import DataLoader

from .adapter import TeacherPreservingEvidenceAdapter, utility_targets

PACKAGE_DIR = Path(__file__).resolve().parent
ROOT = Path(".").resolve()
CFG = {}

# Populated by _bootstrap(). The teacher repository is not redistributed here,
# so these names cannot be imported at module scope.
twitter_dataset = None
collate_fn = None
DASCO = None
IE_TOKENIZER = None
PQ_TOKENIZER = None


# --------------------------------------------------------------------------- #
# bookkeeping
# --------------------------------------------------------------------------- #


def dump(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False))
    tmp.replace(path)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def code_hashes():
    """Hash every Python file the run depends on, so the lock pins code too."""
    digest = {}
    for base in (PACKAGE_DIR, ROOT / "source"):
        if not base.is_dir():
            continue
        for path in sorted(base.rglob("*.py")):
            try:
                key = str(path.relative_to(ROOT))
            except ValueError:
                key = "tce_utility/" + str(path.relative_to(PACKAGE_DIR))
            digest[key] = sha256(path)
    return digest


def status(state, **kwargs):
    record = dict(status=state, time=datetime.now().astimezone().isoformat(), **kwargs)
    dump(ROOT / "status.json", record)
    print(json.dumps(record), flush=True)


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def metrics(labels, preds):
    labels = np.asarray(labels)
    preds = np.asarray(preds)
    assert len(labels) == len(preds) > 0
    f1 = []
    for c in range(3):
        tp = int(((labels == c) & (preds == c)).sum())
        fp = int(((labels != c) & (preds == c)).sum())
        fn = int(((labels == c) & (preds != c)).sum())
        f1.append(2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0)
    return dict(acc=float((labels == preds).mean()), macro_f1=float(np.mean(f1)), n=len(labels))


# --------------------------------------------------------------------------- #
# data and model
# --------------------------------------------------------------------------- #


def dataset(split):
    # The official test partition is deserialized only after the development
    # selection has been written to evaluation_lock.json.
    if split == "test":
        assert (ROOT / "evaluation_lock.json").exists(), "test split is locked"
    ds = twitter_dataset(
        IE_tokenizer=IE_TOKENIZER,
        PQ_former_tokenizer=PQ_TOKENIZER,
        data_path=str(ROOT / "assets/finetune_dataset" / CFG.get("dataset_dir", "twitter17") / split),
        max_seq_len=512,
        num_query_token=32,
        SEP_token_id=2,
        split_token_id=187284,
        set_size=9999,
        task="MASC",
    )
    ds.data_path.sort()
    ds.update_data()
    assert ds.is_end()
    count = sum(len(x["parse_info"]["aspects"]) for x in ds.data)
    expected = CFG["expected_aspects"][split]
    assert count == expected, (split, "aspect count", count, expected)
    return ds


def move(value):
    if torch.is_tensor(value):
        return value.cuda()
    if isinstance(value, dict):
        return {k: move(v) for k, v in value.items()}
    if isinstance(value, list):
        return [move(v) for v in value]
    return value


def _remap_teacher_head(state):
    """Move teacher head weights under ``classifier.base`` when they are bare.

    The teacher checkpoint stores ``classifier.weight``. The adapter keeps the
    teacher head as a submodule, so those tensors have to be renamed before the
    state dict can be read. Adapter checkpoints already use the nested names
    and pass through unchanged.
    """
    if "classifier.weight" in state and "classifier.base.weight" not in state:
        state = dict(state)
        state["classifier.base.weight"] = state.pop("classifier.weight")
        state["classifier.base.bias"] = state.pop("classifier.bias")
    return state


def check_state_dict(model, missing, extra):
    """Fail unless the only unfilled tensors are the zero-initialized adapter.

    A teacher checkpoint carries no adapter tensors, and the adapter is zero
    initialized by construction, so those names are the only ones that may stay
    unfilled. Anything else means the checkpoint is incomplete.
    """
    # ``missing`` arrives with the full module path, so the adapter names have
    # to be prefixed the same way.
    adapter_owned = {
        "classifier." + name
        for name, _ in model.classifier.named_parameters()
        if not name.startswith("base.")
    }
    allowed_extra = {"text_encoder.encoder.embeddings.position_ids"}
    assert set(missing) <= adapter_owned, ("checkpoint is incomplete", sorted(set(missing) - adapter_owned))
    assert set(extra) <= allowed_extra, ("unexpected checkpoint keys", sorted(set(extra) - allowed_extra))


def load_model(checkpoint, audit_path):
    """Build the teacher backbone, wrap its head, and load a checkpoint into it."""
    args = SimpleNamespace(task="MASC", hyper1=0.2, hyper2=0.2, hyper3=0.2, gcn_layers=4)
    cfg = {
        "text_model": {
            "model_path": str(ROOT / "assets/model_best"),
            "tokenizer_path": str(ROOT / "assets/model_best"),
            "hidden_size": 768,
        },
        "pdq": {"hidden_size": 768},
        "loss_weights": {"itc": 0.0, "itm": 0.0, "lm": 0.0, "cl": 1.0},
    }
    model = DASCO(args, cfg)
    model.classifier = TeacherPreservingEvidenceAdapter(
        model.classifier,
        model.hidden_size * 2,
        hidden_dim=int(CFG.get("adapter_hidden", 96)),
        gate_bias=float(CFG.get("gate_bias", -1.5)),
        ablation=CFG.get("ablation", "full"),
        repair_bias=float(CFG.get("repair_bias", 0.0)),
    )
    state = _remap_teacher_head(torch.load(checkpoint, map_location="cpu", weights_only=True))
    missing, extra = model.load_state_dict(state, strict=False)
    check_state_dict(model, missing, extra)
    dump(
        audit_path,
        dict(
            checkpoint=str(checkpoint),
            sha256=sha256(checkpoint),
            initialization="frozen_teacher_plus_zero_initialized_adapter",
            missing=list(missing),
            unexpected=list(extra),
        ),
    )
    del state

    for param in model.parameters():
        param.requires_grad = False
    for param in model.classifier.adapter_parameters():
        param.requires_grad = True

    # The official fine-tuning sets the three auxiliary pretraining weights to
    # zero. Only those discarded computations are skipped; the query branch is
    # identical to the released model.
    original = model.pdq.forward
    model.pdq.forward = lambda samples, no_its_and_itm=False: original(samples, no_its_and_itm=True)
    model.itc_weight = model.itm_weight = model.lm_weight = 0.0
    model.cl_weight = 1.0
    return model.cuda()


# --------------------------------------------------------------------------- #
# evaluation
# --------------------------------------------------------------------------- #


def evaluate(model, ds, output):
    model.eval()
    labels, preds, logits, captured = [], [], [], []
    reference_correct = reference_n = 0
    hook = model.classifier.register_forward_hook(
        lambda module, args, out: captured.append(out.detach().float().cpu())
    )
    try:
        with torch.inference_mode():
            for batch in DataLoader(ds, batch_size=CFG["microbatch"], shuffle=False, collate_fn=collate_fn, num_workers=0):
                captured.clear()
                batch = move(batch)
                with amp_context():
                    out = model(batch, no_its_and_itm=True)
                y = torch.cat(batch["aspect_targets"]).cpu().tolist()
                z = torch.cat(captured)
                assert z.shape == (len(y), 3) and torch.isfinite(z).all()
                labels.extend(y)
                preds.extend(z.argmax(-1).tolist())
                logits.extend(z.tolist())
                reference_correct += int(out.n_correct)
                reference_n += int(out.n_label)
    finally:
        hook.remove()
    result = metrics(labels, preds)
    # The model's own forward pass and the hooked head must agree.
    assert reference_n == len(labels)
    assert reference_correct == sum(a == b for a, b in zip(labels, preds))
    dump(output, dict(**result, labels=labels, predictions=preds, logits=logits))
    model.train()
    return result


def eval_checkpoint(checkpoint, split):
    ds = dataset(split)
    model = load_model(Path(checkpoint), ROOT / "eval_loading.json")
    result = evaluate(model, ds, ROOT / f"eval_{split}_predictions.json")
    result["checkpoint"] = str(checkpoint)
    result["split"] = split
    dump(ROOT / f"eval_{split}_result.json", result)
    return result


# --------------------------------------------------------------------------- #
# optimization helpers
# --------------------------------------------------------------------------- #


def save_torch(path, obj):
    tmp = Path(path).with_suffix(".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def rng_state():
    return dict(
        python=random.getstate(),
        numpy=np.random.get_state(),
        torch=torch.get_rng_state(),
        cuda=torch.cuda.get_rng_state_all(),
    )


def set_rng(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    torch.cuda.set_rng_state_all(state["cuda"])


def make_scaler():
    enabled = CFG.get("amp_dtype", "float16") != "float32"
    return torch.amp.GradScaler("cuda", enabled=enabled, init_scale=float(CFG.get("grad_scaler_init_scale", 1024.0)))


def amp_context():
    dtype = CFG.get("amp_dtype", "float16")
    if dtype == "float32":
        return nullcontext()
    return torch.autocast("cuda", dtype=getattr(torch, dtype))


def total_loss(out, model, batch):
    """Classification loss plus the utility, anchoring, and correction terms."""
    teacher = torch.cat(model.classifier.teacher_logits)
    student = torch.cat(model.classifier.student_logits)
    labels = torch.cat(batch["aspect_targets"]).to(teacher.device)
    loss = out.total_loss
    if model.classifier.utility_logits:
        utility = torch.cat(model.classifier.utility_logits)
        utility_loss = torch.nn.functional.cross_entropy(
            utility, utility_targets(teacher, labels, CFG.get("uncertain_margin", 0.20))
        )
        loss = loss + CFG.get("utility_loss_weight", 0.15) * utility_loss
    else:
        utility_loss = torch.zeros((), device=teacher.device)
    # Teacher is the reference distribution, so the cost of removing mass from a
    # confident teacher prediction scales with that confidence.
    kl = torch.nn.functional.kl_div(
        torch.log_softmax(student, dim=-1), torch.softmax(teacher, dim=-1), reduction="batchmean"
    )
    drift = (student - teacher).pow(2).mean()
    loss = (
        loss
        + CFG.get("teacher_kl_weight", 0.25) * kl
        + CFG.get("delta_l2_weight", 1e-4) * drift
    )
    return loss, utility_loss


# --------------------------------------------------------------------------- #
# stages
# --------------------------------------------------------------------------- #


def smoke():
    """One batch, checking the zero-initialization property before any training."""
    seed_all(CFG["seeds"][0])
    train = dataset("train")
    model = load_model(ROOT / CFG["teacher_checkpoint"], ROOT / "gpu_smoke/loading.json")
    assert len(train) >= CFG["microbatch"]
    batch = move(collate_fn([train[i] for i in range(CFG["microbatch"])]))
    model.train()
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=CFG["lr"], betas=(0.9, 0.98), weight_decay=0.05
    )
    scaler = make_scaler()
    optimizer.zero_grad(set_to_none=True)
    model.classifier.begin_capture()
    with amp_context():
        out = model(batch)
    assert torch.isfinite(out.total_loss)
    teacher = torch.cat(model.classifier.teacher_logits)
    student = torch.cat(model.classifier.student_logits)
    # Zero-initialized correction direction: the student reproduces the teacher.
    assert torch.equal(teacher, student), "zero initialized adapter changed teacher logits"

    loss, utility_loss = total_loss(out, model, batch)
    scaler.scale(loss).backward()
    scaler.unscale_(optimizer)
    groups = {}
    for name, param in model.named_parameters():
        if param.requires_grad and param.grad is not None:
            assert torch.isfinite(param.grad).all(), name
            key = name.split(".")[0]
            groups[key] = groups.get(key, 0.0) + param.grad.float().norm().item()
    assert groups.get("classifier", 0) > 0, "adapter received no gradient"
    for name, param in model.named_parameters():
        if not name.startswith("classifier.") and param.grad is not None:
            raise AssertionError("frozen parameter has gradient: " + name)
    scaler.step(optimizer)
    scaler.update()

    # The prediction must not depend on the labels of the batch.
    model.eval()
    captured = []
    hook = model.classifier.register_forward_hook(lambda m, a, o: captured.append(o.detach().cpu().clone()))
    with torch.inference_mode(), amp_context():
        model(batch, no_its_and_itm=True)
    first = torch.cat(captured)
    captured.clear()
    shuffled = dict(batch, aspect_targets=[(x + 1) % 3 for x in batch["aspect_targets"]])
    with torch.inference_mode(), amp_context():
        model(shuffled, no_its_and_itm=True)
    second = torch.cat(captured)
    hook.remove()
    assert torch.equal(first, second), "logits depend on batch labels"

    dump(
        ROOT / "gpu_smoke/smoke_result.json",
        dict(
            passed=True,
            device=torch.cuda.get_device_name(),
            train_batch=CFG["microbatch"],
            loss=float(loss.detach()),
            utility_loss=float(utility_loss.detach()),
            gradient_norms=groups,
            label_independent_logits=True,
            peak_memory_bytes=torch.cuda.max_memory_allocated(),
            config_sha256=sha256(ROOT / "config.json"),
            code_sha256=code_hashes(),
        ),
    )
    status("gpu_smoke_passed")


def train_one(seed, train, dev):
    run = ROOT / "runs" / f"seed{seed}"
    run.mkdir(parents=True, exist_ok=True)
    if (run / "dev_result.json").exists():
        return json.loads((run / "dev_result.json").read_text())

    seed_all(seed)
    model = load_model(ROOT / CFG["teacher_checkpoint"], run / "loading.json")
    optimizer = torch.optim.AdamW(
        model.classifier.adapter_parameters(), lr=CFG["lr"], betas=(0.9, 0.98), weight_decay=0.01
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=2000, eta_min=5e-5)
    scaler = make_scaler()
    history, best, best_at, step, start_epoch, position, order = [], -1.0, None, 0, 0, 0, None
    checkpoint = run / "resume.pt"

    if checkpoint.exists():
        # resume.pt carries RNG states and therefore numpy objects; it is a file
        # this script produced, so full deserialization is intended.
        resume = torch.load(checkpoint, map_location="cpu", weights_only=False)
        assert resume["config_hash"] == sha256(ROOT / "config.json")
        assert resume["code_hash"] == code_hashes()
        model.load_state_dict(resume["model"])
        optimizer.load_state_dict(resume["optimizer"])
        scheduler.load_state_dict(resume["scheduler"])
        scaler.load_state_dict(resume["scaler"])
        start_epoch, position, order = resume["epoch"], resume["position"], resume["order"]
        step, best, best_at, history = resume["step"], resume["best"], resume["best_at"], resume["history"]
        set_rng(resume["rng"])
        del resume

    def save_resume(epoch, pos, order):
        save_torch(
            checkpoint,
            dict(
                model=model.state_dict(),
                optimizer=optimizer.state_dict(),
                scheduler=scheduler.state_dict(),
                scaler=scaler.state_dict(),
                epoch=epoch,
                position=pos,
                order=order,
                step=step,
                best=best,
                best_at=best_at,
                history=history,
                rng=rng_state(),
                config_hash=sha256(ROOT / "config.json"),
                code_hash=code_hashes(),
            ),
        )

    for epoch in range(start_epoch, CFG["epochs"]):
        if order is None:
            order = torch.randperm(len(train)).tolist()
            position = 0
        model.train()
        while position < len(order):
            end = min(len(order), position + CFG["effective_batch"])
            indices = order[position:end]
            optimizer.zero_grad(set_to_none=True)
            loss_total = 0.0
            # Keep the teacher's batch-summed classification loss scale while
            # emulating the original multi-worker batch on a single device.
            for offset in range(0, len(indices), CFG["microbatch"]):
                chosen = indices[offset : offset + CFG["microbatch"]]
                batch = move(collate_fn([train[i] for i in chosen]))
                model.classifier.begin_capture()
                with amp_context():
                    out = model(batch)
                    loss, _ = total_loss(out, model, batch)
                    loss = loss * (CFG["microbatch"] / len(indices))
                if not torch.isfinite(loss):
                    raise RuntimeError("nonfinite loss")
                scaler.scale(loss).backward()
                loss_total += float(loss.detach())
            scaler.unscale_(optimizer)
            for name, param in model.named_parameters():
                if param.grad is not None and not torch.isfinite(param.grad).all():
                    raise RuntimeError("nonfinite gradient: " + name)
            scaler.step(optimizer)
            scaler.update()
            model.text_encoder.sparse_attn_layer.attn.attn.adaptive_span.clamp_param()
            position = end
            step += 1
            status("training", seed=seed, epoch=epoch + 1, optimizer_step=step, position=position, records=len(train), loss=loss_total)

            if step % CFG["eval_every_optimizer_steps"] == 0 or position == len(order):
                value = evaluate(model, dev, run / "dev_latest_predictions.json")
                record = dict(epoch=epoch + 1, step=step, **value)
                history.append(record)
                dump(run / "history.json", history)
                # Selection is by accuracy, then macro-F1; exact ties retain the
                # earlier checkpoint because the comparison is strict.
                if best_at is None or (value["acc"], value["macro_f1"]) > (best_at["acc"], best_at["macro_f1"]):
                    best = value["acc"]
                    best_at = record
                    save_torch(run / "best.pt", model.state_dict())
                    dump(run / "best_selection.json", record)
                save_resume(epoch, position, order)
            elif step % 10 == 0:
                save_resume(epoch, position, order)
        scheduler.step()
        order, position = None, 0
        save_resume(epoch + 1, 0, None)

    model.load_state_dict(torch.load(run / "best.pt", map_location="cpu", weights_only=True))
    result = evaluate(model, dev, run / "dev_predictions.json")
    result.update(seed=seed, selection=best_at, checkpoint_sha256=sha256(run / "best.pt"))
    dump(run / "dev_result.json", result)
    del model, optimizer, scheduler, scaler
    gc.collect()
    torch.cuda.empty_cache()
    return result


def run():
    smoke_record = json.loads((ROOT / "gpu_smoke/smoke_result.json").read_text())
    assert smoke_record["passed"]
    assert smoke_record["config_sha256"] == sha256(ROOT / "config.json")
    assert smoke_record["code_sha256"] == code_hashes()

    train = dataset("train")
    dev = dataset("dev")
    dev_results = [train_one(seed, train, dev) for seed in CFG["seeds"]]

    lock = dict(
        config_sha256=sha256(ROOT / "config.json"),
        code_sha256=code_hashes(),
        inputs=json.loads((ROOT / "input_manifest.json").read_text()),
        dev_results=dev_results,
        checkpoints={str(s): sha256(ROOT / "runs" / f"seed{s}" / "best.pt") for s in CFG["seeds"]},
    )
    if (ROOT / "evaluation_lock.json").exists():
        assert json.loads((ROOT / "evaluation_lock.json").read_text()) == lock, "development selection changed"
    else:
        dump(ROOT / "evaluation_lock.json", lock)

    if not CFG.get("allow_test", False):
        dump(ROOT / "development_lock.json", dict(protocol=CFG["experiment"], test_opened=False, **{
            "config_sha256": lock["config_sha256"],
            "code_sha256": lock["code_sha256"],
            "dev_results": dev_results,
            "checkpoints": lock["checkpoints"],
        }))
        status("dev_completed", test_opened=False, dev_results=dev_results)
        return

    del train, dev
    gc.collect()
    test = dataset("test")
    results = []
    for seed in CFG["seeds"]:
        run_dir = ROOT / "runs" / f"seed{seed}"
        path = run_dir / "test_result.json"
        if path.exists():
            value = json.loads(path.read_text())
        else:
            seed_all(seed)
            model = load_model(run_dir / "best.pt", run_dir / "test_loading.json")
            value = evaluate(model, test, run_dir / "test_predictions.json")
            value["seed"] = seed
            dump(path, value)
            del model
            gc.collect()
            torch.cuda.empty_cache()
        results.append(value)

    seed_all(1000)
    teacher = load_model(ROOT / CFG["teacher_checkpoint"], ROOT / "official_checkpoint_loading.json")
    teacher_result = evaluate(teacher, test, ROOT / "official_checkpoint_predictions.json")
    dump(ROOT / "official_checkpoint_result.json", teacher_result)

    aggregate = {
        key: dict(
            mean=float(np.mean([r[key] for r in results])),
            sample_sd=float(np.std([r[key] for r in results], ddof=1)),
        )
        for key in ("acc", "macro_f1")
    }
    dump(
        ROOT / "summary.json",
        dict(
            dataset=CFG.get("dataset"),
            task="MASC",
            split="test",
            ablation=CFG.get("ablation", "full"),
            runs=results,
            aggregate=aggregate,
            frozen_teacher=teacher_result,
            paper_report=CFG.get("paper_report"),
            selection="dev Acc then Macro-F1; exact ties retain earlier",
        ),
    )
    # Inputs and code are verified again after the fact. No test-driven
    # selection happens at any point.
    for rel, record in lock["inputs"]["files"].items():
        assert sha256(ROOT / rel) == record["sha256"], rel
    assert code_hashes() == lock["code_sha256"]
    dump(ROOT / "final_lock_verification.json", dict(passed=True, files=len(lock["inputs"]["files"])))
    status("completed")


# --------------------------------------------------------------------------- #
# entry point
# --------------------------------------------------------------------------- #


def _bootstrap(root):
    global ROOT, CFG, twitter_dataset, collate_fn, DASCO, IE_TOKENIZER, PQ_TOKENIZER
    ROOT = Path(root).resolve()
    CFG = json.loads((ROOT / "config.json").read_text())
    os.environ.update(
        OMP_NUM_THREADS="2",
        MKL_NUM_THREADS="2",
        OPENBLAS_NUM_THREADS="2",
        TOKENIZERS_PARALLELISM="false",
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
    )
    os.chdir(ROOT / "source")
    sys.path.insert(0, str(ROOT / "source"))
    torch.set_num_threads(2)
    assert torch.cuda.is_available(), "GPU required; CPU inference is forbidden"
    from transformers import BertTokenizer

    from dataset import twitter_dataset as dataset_class
    from dataset import collate_fn as collate
    from model import DASCO as model_class

    twitter_dataset, collate_fn, DASCO = dataset_class, collate, model_class
    IE_TOKENIZER = BertTokenizer.from_pretrained(ROOT / "assets/model_best")
    PQ_TOKENIZER = BertTokenizer.from_pretrained(ROOT / "assets/bert-base-uncased")


def main():
    parser = argparse.ArgumentParser(description="Teacher-preserving adapter for MASC")
    parser.add_argument("--root", required=True, help="run root holding config.json, source/ and assets/")
    parser.add_argument("--stage", choices=["smoke", "run", "eval"], required=True)
    parser.add_argument("--checkpoint", help="stage eval only")
    parser.add_argument("--split", default="test", choices=["train", "dev", "test"], help="stage eval only")
    args = parser.parse_args()
    _bootstrap(args.root)
    try:
        if args.stage == "smoke":
            smoke()
        elif args.stage == "run":
            run()
        else:
            if not args.checkpoint:
                parser.error("--checkpoint is required for stage eval")
            print(json.dumps(eval_checkpoint(args.checkpoint, args.split), indent=2))
    except Exception as error:  # noqa: BLE001 - record the failure for the run log
        status("failed", stage=args.stage, error=repr(error))
        raise


if __name__ == "__main__":
    main()
