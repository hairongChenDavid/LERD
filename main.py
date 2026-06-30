import os, random, argparse
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from sklearn.metrics import confusion_matrix, f1_score, roc_auc_score
from sklearn.preprocessing import label_binarize
from sklearn.model_selection import StratifiedGroupKFold
from collections import Counter
from tqdm import tqdm
import pandas as pd

from utils.dataloader import EEGDataset
from model.lerd import LERD

# ------------------- Global hyperparameters -------------------
SEED = 112
NUM_FOLDS = 5
BATCH_SIZE = 64
EPOCHS = 30
LR = 5e-4
PATIENCE = 50
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


# ------------------------------------------------
def set_seed(seed=42):
    random.seed(seed);
    np.random.seed(seed);
    torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)


set_seed(SEED)


# ----------------------- Metrics --------------------
def safe_macro_auc(y_true, y_pred_onehot):
    # y_true: (n_samples,), y_pred_onehot: (n_samples, n_classes)
    if len(np.unique(y_true)) < y_pred_onehot.shape[1]:
        print(f"Warning: Only classes {np.unique(y_true)} present in y_true, AUC undefined.")
        return float('nan')
    return roc_auc_score(label_binarize(y_true, classes=range(y_pred_onehot.shape[1])), y_pred_onehot, average='macro',
                         multi_class='ovr')


def acc_sen_spe(pred, labels, num_cls=3):
    cm = confusion_matrix(labels, pred, labels=range(num_cls))
    sens, spes = [], []
    for c in range(num_cls):
        tp = cm[c, c];
        fn = cm[c, :].sum() - tp
        tn = cm.sum() - cm[c, :].sum() - cm[:, c].sum() + tp
        fp = cm[:, c].sum() - tp
        sens.append(tp / (tp + fn + 1e-8))
        spes.append(tn / (tn + fp + 1e-8))
    return cm.trace() / cm.sum(), np.mean(sens), np.mean(spes)


def majority_vote_by_subject(preds, labels, subjects):
    subject_ids = np.unique(subjects)
    final_preds = []
    final_labels = []
    for sid in subject_ids:
        idx = (subjects == sid)
        pred_for_subj = preds[idx]
        label_for_subj = labels[idx][0]  # Labels should be consistent within each subject.
        most_common = Counter(pred_for_subj).most_common(1)[0][0]
        final_preds.append(most_common)
        final_labels.append(label_for_subj)
    return np.array(final_preds), np.array(final_labels)


def normalize_eeg_data(x):
    mean = x.mean(dim=-1, keepdim=True)
    std = x.std(dim=-1, keepdim=True) + 1e-8
    return (x - mean) / std


def calculate_class_weights(labels):
    unique, counts = np.unique(labels, return_counts=True)
    total_samples = len(labels)
    weights = total_samples / (len(unique) * counts)
    return torch.FloatTensor(weights)


def load_participant_info(tsv_path):
    df = pd.read_csv(tsv_path, sep='\t')
    pid2group = dict(zip(df['participant_id'], df['Group']))
    return pid2group


def create_eeg_adjacency_matrix(num_electrodes=19):
    """
    Create a simple adjacency matrix for EEG electrodes.
    This is a simplified version - you should replace with actual electrode positions.
    """
    adj = torch.zeros(num_electrodes, num_electrodes)
    # Simple ring topology as example - replace with actual EEG montage
    for i in range(num_electrodes):
        if i > 0:
            adj[i, i - 1] = 1.0
        if i < num_electrodes - 1:
            adj[i, i + 1] = 1.0
    return adj


# --------- Ensure each fold contains all classes at window and subject levels -----------
def get_valid_folds(labels, groups, n_splits=5, random_state=112, max_attempts=100):
    n_classes = len(np.unique(labels))
    for attempt in range(max_attempts):
        gkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=random_state + attempt)
        valid = True
        folds = []
        for tr, te in gkf.split(np.zeros(len(labels)), labels, groups):
            # Window-level class coverage.
            train_labels = labels[tr]
            val_labels = labels[te]
            if len(np.unique(train_labels)) < n_classes or len(np.unique(val_labels)) < n_classes:
                valid = False
                break
            # Subject-level class coverage.
            val_subjects = groups[te]
            subj_to_label = {}
            for idx, sid in enumerate(val_subjects):
                if sid not in subj_to_label:
                    subj_to_label[sid] = val_labels[idx]
            subj_labels = np.array(list(subj_to_label.values()))
            if len(np.unique(subj_labels)) < n_classes:
                valid = False
                break
            folds.append((tr, te))
        if valid:
            print(f"Found valid fold split after {attempt + 1} attempts.")
            return folds
    raise RuntimeError(
        "Couldn't find valid folds with all classes present in train/test sets (window and subject level).")


# ------------------ Training / evaluation -------------------
def train_epoch(model, loader, cri, opt, kl_weight=1.0, spk_weight=1.0, graph_weight=1.0):
    model.train()
    tot_loss = tot_ce_loss = tot_kl_loss = tot_spk_loss = tot_got_loss = 0

    for x, y, _ in loader:
        x = normalize_eeg_data(x.to(DEVICE).float())
        y = y.to(DEVICE)

        opt.zero_grad()

        logit, kl, G, node_feat, edge_w, loss_spk, loss_got, _ = model(x, labels=y)

        # Main losses
        ce_loss = cri(logit, y)
        kl_loss = kl if kl is not None else 0

        # Total loss
        total_loss = ce_loss + kl_weight * kl_loss + spk_weight*loss_spk + graph_weight*loss_got

        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        opt.step()

        # Accumulate losses
        tot_loss += total_loss.item() * y.size(0)
        tot_ce_loss += ce_loss.item() * y.size(0)
        if isinstance(kl_loss, torch.Tensor):
            tot_kl_loss += kl_loss.item() * y.size(0)
        tot_spk_loss += loss_spk.item() * y.size(0)
        tot_got_loss += loss_got.item() * y.size(0)

    return tot_loss / len(loader.dataset), tot_ce_loss / len(loader.dataset), tot_kl_loss / len(loader.dataset), tot_spk_loss / len(loader.dataset), tot_got_loss / len(loader.dataset)


@torch.no_grad()
def evaluate(model, loader, cri, kl_weight=1.0):
    model.eval()
    tot_loss = tot_ce_loss = tot_kl_loss = tot_spk_loss = tot_got_loss = 0
    plist, llist, predlist, subjlist = [], [], [], []

    for x, y, subj in loader:
        x = normalize_eeg_data(x.to(DEVICE).float())
        y = y.to(DEVICE)

        logit, kl, G, node_feat, edge_w, loss_spk, loss_got, _ = model(x, mode="eval")

        # Main losses
        ce_loss = cri(logit, y)
        kl_loss = kl if kl is not None else 0

        total_loss = ce_loss + kl_weight * kl_loss + 0.01*loss_spk + loss_got

        # Accumulate losses
        tot_loss += total_loss.item() * y.size(0)
        tot_ce_loss += ce_loss.item() * y.size(0)
        if isinstance(kl_loss, torch.Tensor):
            tot_kl_loss += kl_loss.item() * y.size(0)
        tot_spk_loss += loss_spk.item() * y.size(0)
        tot_got_loss += loss_got.item() * y.size(0)

        # Collect predictions
        prob = torch.softmax(logit, 1)
        plist.append(prob.cpu())
        llist.append(y.cpu())
        predlist.append(prob.argmax(1).cpu())
        subjlist.extend(subj)

    p = torch.cat(plist).numpy()
    y = torch.cat(llist).numpy()
    pred = torch.cat(predlist).numpy()
    subj_all = np.array(subjlist)

    return (tot_loss / len(loader.dataset), pred, y, p, subj_all,
            tot_ce_loss / len(loader.dataset),
            tot_kl_loss / len(loader.dataset),
            tot_spk_loss / len(loader.dataset),
            tot_got_loss / len(loader.dataset))


# -------------------------- main --------------------------
def main(args):
    set_seed(args.seed)
    ds = EEGDataset(args.cache_dir, args.tsv, window_size=args.window_size, overlap=0.0)
    if len(ds) == 0:
        raise RuntimeError("No EEG windows were indexed. Check --cache_dir, --tsv, and --window_size.")
    pid2group = load_participant_info(args.tsv)
    labels, groups, group_labels = [], [], []
    for _, lab, subj in ds:
        labels.append(lab);
        groups.append(subj);
        group_labels.append(pid2group.get(subj, 'Unknown'))
    labels = np.array(labels);
    groups = np.array(groups);
    group_labels = np.array(group_labels)

    unique, counts = np.unique(labels, return_counts=True)
    print(f"Class distribution: {dict(zip(unique, counts))}")
    print(f"Total subjects: {len(np.unique(groups))}")

    # Use fold splits with full class coverage in train/test partitions.
    fold_indices = get_valid_folds(labels, groups, n_splits=args.num_folds, random_state=args.seed)
    metrics, all_train_losses, all_val_losses = [], [], []
    dropout = float(args.dropout)
    ckpt_dir = os.path.join(args.output_dir, "ckpt")
    os.makedirs(ckpt_dir, exist_ok=True)

    for fold, (tr, te) in enumerate(fold_indices, 1):
        print(f"\n=== Fold {fold} ===")
        tr_ds, vl_ds = Subset(ds, tr), Subset(ds, te)
        tr_ld = DataLoader(tr_ds, args.batch_size, shuffle=True, drop_last=False, num_workers=args.num_workers)
        vl_ld = DataLoader(vl_ds, args.batch_size, shuffle=False, num_workers=args.num_workers)

        model = LERD(chunk_size=args.window_size, num_electrodes=19,
                     strode_h_dim=16, graph_node_dim=1024,
                     encoder_dropout=dropout,
                     graph_dropout=0.1, num_classes=args.num_classes).to(DEVICE)
        weights = calculate_class_weights(labels[tr]).to(DEVICE)
        cri = nn.CrossEntropyLoss(weight=weights)
        opt = optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(opt, mode='max', factor=0.5, patience=15)

        best_auc, no_imp, best_saved = float("-inf"), 0, False
        fold_train_losses, fold_val_losses = [], []
        kl_weight = 1.0
        spk_weight = float(args.spk_weight)
        graph_weight = float(args.graph_weight)

        for ep in tqdm(range(1, args.epochs + 1), desc=f"Fold {fold}", leave=False):
            train_loss, train_ce_loss, train_kl_loss, train_spk_loss, train_got_loss = train_epoch(
                model, tr_ld, cri, opt, kl_weight, spk_weight, graph_weight)

            vl_loss, pred, y, p, subj_all, val_ce_loss, val_kl_loss, val_spk_loss, val_got_loss = evaluate(
                model, vl_ld, cri, kl_weight)

            # Aggregate window-level predictions by subject-level majority vote.
            subject_preds, subject_labels = majority_vote_by_subject(pred, y, subj_all)
            acc, sen, spe = acc_sen_spe(subject_preds, subject_labels, num_cls=args.num_classes)
            f1 = f1_score(subject_labels, subject_preds, average='macro')
            auc = safe_macro_auc(subject_labels, np.eye(p.shape[1])[subject_preds])

            old_lr = opt.param_groups[0]['lr'];
            scheduler.step(auc);
            new_lr = opt.param_groups[0]['lr']
            fold_train_losses.append(train_loss);
            fold_val_losses.append(vl_loss)

            score = float("-inf") if np.isnan(auc) else float(auc)
            if (not best_saved) or score > best_auc:
                best_auc, no_imp, best_saved = score, 0, True
                lr_change = " (LR reduced)" if new_lr < old_lr else ""
                print(
                    f"[Fold {fold:02d}] Epoch {ep:03d} | Train Loss {train_loss:.4f} (CE: {train_ce_loss:.4f}, KL: {train_kl_loss:.4f}, SPK: {train_spk_loss:.4f}, GOT: {train_got_loss:.4f}) | Val Loss {vl_loss:.4f} (CE: {val_ce_loss:.4f}, KL: {val_kl_loss:.4f}, SPK: {val_spk_loss:.4f}, GOT: {val_got_loss:.4f}) | ACC {acc:.4f} | SEN {sen:.4f} | SPE {spe:.4f} | F1 {f1:.4f} | AUC {auc if not np.isnan(auc) else 'nan'} | LR {new_lr:.6f}{lr_change}")
                torch.save(model.state_dict(), os.path.join(ckpt_dir, f"lerd_best_fold{fold}.pt"))
            else:
                no_imp += 1
            if no_imp >= args.patience:
                print(f"Early stopping at epoch {ep}");
                break

        model.load_state_dict(torch.load(os.path.join(ckpt_dir, f"lerd_best_fold{fold}.pt")))
        vl_loss, pred, y, p, subj_all, _, _, _, _ = evaluate(model, vl_ld, cri, kl_weight)
        subject_preds, subject_labels = majority_vote_by_subject(pred, y, subj_all)
        acc, sen, spe = acc_sen_spe(subject_preds, subject_labels, num_cls=args.num_classes)
        f1 = f1_score(subject_labels, subject_preds, average='macro')
        auc = safe_macro_auc(subject_labels, np.eye(p.shape[1])[subject_preds])
        metrics.append((acc, sen, spe, f1, auc))
        all_train_losses.append(fold_train_losses);
        all_val_losses.append(fold_val_losses)
        print(
            f"[Fold {fold:02d} Final] ACC={acc:.4f} SEN={sen:.4f} SPE={spe:.4f} F1={f1:.4f} AUC={auc if not np.isnan(auc) else 'nan'}")

    m = np.array(metrics)
    accs = m[:, 0]
    sens = m[:, 1]
    spes = m[:, 2]
    f1s = m[:, 3]
    aucs = m[:, 4]
    mean_auc = np.nanmean(aucs)
    std_auc = np.nanstd(aucs)
    print(f"\n=== Cross-Subject {args.num_folds}-Fold Summary ===")
    print(
        f"ACC {accs.mean():.4f}±{accs.std():.4f}  SEN {sens.mean():.4f}±{sens.std():.4f}  SPE {spes.mean():.4f}±{spes.std():.4f}  F1 {f1s.mean():.4f}±{f1s.std():.4f}  AUC {mean_auc:.4f}±{std_auc:.4f}")
    results = {'fold_metrics': metrics, 'train_losses': all_train_losses, 'val_losses': all_val_losses}
    results_path = os.path.join(args.output_dir, "lerd_cross_subject_results.pt")
    torch.save(results, results_path)
    print(f"Results saved to '{results_path}'")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache_dir", required=True, help="Directory containing per-subject .npy EEG cache files.")
    ap.add_argument("--tsv", required=True, help="participants.tsv with participant_id and Group columns.")
    ap.add_argument("--output_dir", default="runs/lerd", help="Directory for checkpoints and result files.")
    ap.add_argument("--window_size", type=int, default=1000)
    ap.add_argument("--num_classes", type=int, default=3)
    ap.add_argument("--num_folds", type=int, default=NUM_FOLDS)
    ap.add_argument("--batch_size", type=int, default=BATCH_SIZE)
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--lr", type=float, default=LR)
    ap.add_argument("--patience", type=int, default=PATIENCE)
    ap.add_argument("--num_workers", type=int, default=0)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--spk_weight", default=1)
    ap.add_argument("--graph_weight", default=0.0)
    ap.add_argument("--dropout", default=0.1)

    args = ap.parse_args()
    main(args)
