import numpy as np
import random
import torch
import torch.nn as nn
from torch.utils.data import ConcatDataset, Dataset, DataLoader
import segmentation_models_pytorch as smp
import matplotlib.pyplot as plt
import torch.backends.cudnn as cudnn
from pathlib import Path

# ==========================================
# 1. DATASET - ŁADUJE Z GOTOWYCH PLIKÓW .npy
# ==========================================
class PrecomputedDataset(Dataset):
    def __init__(self, nmt_path, mask_path, augment=True):
        print(f"  Ładowanie {nmt_path} do RAM...")
        self.nmt    = np.load(nmt_path)
        self.mask   = np.load(mask_path)
        self.augment = augment

    def __len__(self):
        return len(self.nmt)

    def __getitem__(self, idx):
        nmt_p  = self.nmt[idx].copy().astype(np.float32)
        mask_p = self.mask[idx].copy().astype(np.float32)

        if self.augment:
            if random.random() > 0.5:
                nmt_p  = np.flip(nmt_p,  axis=0).copy()
                mask_p = np.flip(mask_p, axis=0).copy()
            if random.random() > 0.5:
                nmt_p  = np.flip(nmt_p,  axis=1).copy()
                mask_p = np.flip(mask_p, axis=1).copy()
            k = random.randint(0, 3)
            nmt_p  = np.rot90(nmt_p,  k).copy()
            mask_p = np.rot90(mask_p, k).copy()

        return torch.tensor(nmt_p).unsqueeze(0), torch.tensor(mask_p).unsqueeze(0)


# ==========================================
# 2. LOSS
# ==========================================
criterion_bce  = nn.BCEWithLogitsLoss()
criterion_dice = smp.losses.DiceLoss(mode='binary')

def hybrid_loss(y_pred, y_true):
    return criterion_bce(y_pred, y_true) + criterion_dice(y_pred, y_true)


# ==========================================
# 3. WALIDACJA DANYCH WEJŚCIOWYCH
# ==========================================
def validate_inputs(nmt_path, mask_path, prefix=""):
    print(f"  🔍 Sprawdzam {prefix}...")
    nmt  = np.load(nmt_path)
    mask = np.load(mask_path)

    errors   = []
    warnings = []

    if nmt.ndim != 3:
        errors.append(f"NMT ma {nmt.ndim} wymiary, oczekiwano 3 (N, H, W)")
    if mask.ndim != 3:
        errors.append(f"Maska ma {mask.ndim} wymiary, oczekiwano 3 (N, H, W)")
    if nmt.shape != mask.shape:
        errors.append(f"Różne kształty: NMT={nmt.shape} vs Maska={mask.shape}")

    if errors:
        for e in errors:
            print(f"    ❌ {e}")
        raise ValueError(f"Błędy w {prefix} — przerwano.")

    N, H, W = nmt.shape

    if H != 256 or W != 256:
        errors.append(f"Kafelki mają rozmiar {H}x{W}, oczekiwano 256x256")
    if np.isnan(nmt).any():
        errors.append("NMT zawiera NaN")
    if np.isinf(nmt).any():
        errors.append("NMT zawiera Inf")

    nmt_min, nmt_max = nmt.min(), nmt.max()
    if nmt_min < -0.1 or nmt_max > 1.1:
        warnings.append(f"NMT poza zakresem [0,1]: min={nmt_min:.3f}, max={nmt_max:.3f} — czy precompute.py był uruchomiony?")

    unique_vals = np.unique(mask)
    invalid_mask_vals = unique_vals[(unique_vals != 0) & (unique_vals != 1)]
    if len(invalid_mask_vals) > 0:
        errors.append(f"Maska zawiera niedozwolone wartości: {invalid_mask_vals} — oczekiwano tylko 0 i 1")
    if np.isnan(mask).any():
        errors.append("Maska zawiera NaN")

    coverage = mask.mean()
    if coverage < 0.001:
        warnings.append(f"Bardzo mało budynków w masce: {coverage:.2%} — czy to właściwy plik?")
    if coverage > 0.8:
        warnings.append(f"Bardzo dużo budynków w masce: {coverage:.2%} — czy maska nie jest odwrócona?")
    if N < 10:
        warnings.append(f"Tylko {N} kafelków — bardzo mało danych")

    for e in errors:
        print(f"    ❌ {e}")
    for w in warnings:
        print(f"    ⚠️  {w}")

    if errors:
        raise ValueError(f"Błędy w {prefix} — przerwano.")

    print(f"    ✅ OK — {N} kafelków | pokrycie maski: {coverage:.2%} | NMT: [{nmt_min:.3f}, {nmt_max:.3f}]")


# ==========================================
# 4. GŁÓWNA LOGIKA
# ==========================================
if __name__ == '__main__':

    print("--- DIAGNOSTYKA SPRZĘTOWA ---")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        vram = torch.cuda.get_device_properties(0).total_memory / 1024**2
        print(f"✅ GPU: {torch.cuda.get_device_name(0)} ({vram:.0f} MB VRAM)")
        BATCH_SIZE = 8
    else:
        print("❌ CPU Mode - Trening będzie bardzo wolny!")
        BATCH_SIZE = 4
    print(f"   Batch size: {BATCH_SIZE}")
    print("------------------------------\n")

    cudnn.benchmark = True

    # --- FIX: Walidacja WSZYSTKICH 4 miast przed ładowaniem ---
    print("Walidacja danych wejściowych...")
    validate_inputs("patches_poznan_nmt.npy",    "patches_poznan_mask.npy",    "Poznań (trening)")
    validate_inputs("patches_bydgoszcz_nmt.npy", "patches_bydgoszcz_mask.npy", "Bydgoszcz (trening)")
    validate_inputs("patches_wroclaw_nmt.npy",   "patches_wroclaw_mask.npy",   "Wrocław (trening)")
    validate_inputs("patches_warszawa_nmt.npy",  "patches_warszawa_mask.npy",  "Warszawa (walidacja)")
    print()

    print("Ładowanie danych z plików .npy...")
    train_ds = ConcatDataset([
        PrecomputedDataset("patches_poznan_nmt.npy",    "patches_poznan_mask.npy",    augment=True),
        PrecomputedDataset("patches_bydgoszcz_nmt.npy", "patches_bydgoszcz_mask.npy", augment=True),
        PrecomputedDataset("patches_wroclaw_nmt.npy",   "patches_wroclaw_mask.npy",   augment=True),
    ])
    val_ds = PrecomputedDataset("patches_warszawa_nmt.npy", "patches_warszawa_mask.npy", augment=False)

    print(f"Dane Treningowe:  {len(train_ds)} kafelków")
    print(f"Dane Walidacyjne: {len(val_ds)} kafelków\n")

    NUM_WORKERS = 0
    train_loader = DataLoader(
        train_ds, batch_size=BATCH_SIZE, shuffle=True,
        num_workers=NUM_WORKERS, pin_memory=(device.type == "cuda"),
    )
    val_loader = DataLoader(
        val_ds, batch_size=BATCH_SIZE, shuffle=False,
        num_workers=NUM_WORKERS, pin_memory=(device.type == "cuda"),
    )

    model     = smp.Unet(encoder_name="resnet34", in_channels=1, classes=1).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-4)

    EPOCHS  = 100
    WARMUP  = 10      # dłuższy warmup dla 4x więcej danych
    LR_MAX  = 3e-4
    LR_MIN  = 1e-6

    def lr_lambda(epoch):
        if epoch < WARMUP:
            return (LR_MIN + (LR_MAX - LR_MIN) * (epoch + 1) / WARMUP) / LR_MAX
        progress = (epoch - WARMUP) / max(EPOCHS - WARMUP, 1)
        return (LR_MIN + 0.5 * (LR_MAX - LR_MIN) * (1 + np.cos(np.pi * progress))) / LR_MAX

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    best_val_loss = float('inf')
    patience      = 25
    no_improve    = 0

    use_amp = device.type == "cuda"
    scaler  = torch.amp.GradScaler('cuda', enabled=use_amp)

    history_train_loss = []
    history_val_loss   = []
    history_train_iou  = []
    history_val_iou    = []

    # ==========================================
    # 5. WZNAWIANIE Z CHECKPOINTU
    # ==========================================
    RESUME_FROM = "last_checkpoint.pth"  # ustaw None aby zacząć od nowa

    start_epoch = 0
    if RESUME_FROM and Path(RESUME_FROM).exists():
        print(f"▶ Wznawianie z {RESUME_FROM}...")
        ckpt = torch.load(RESUME_FROM, map_location=device, weights_only=False)
        model.load_state_dict(ckpt['model_state_dict'])
        optimizer.load_state_dict(ckpt['optimizer_state_dict'])
        scheduler.load_state_dict(ckpt['scheduler_state_dict'])
        scaler.load_state_dict(ckpt['scaler_state_dict'])
        best_val_loss      = ckpt['best_val_loss']
        history_train_loss = ckpt['history_train_loss']
        history_val_loss   = ckpt['history_val_loss']
        history_train_iou  = ckpt['history_train_iou']
        history_val_iou    = ckpt['history_val_iou']
        start_epoch        = ckpt['epoch'] + 1
        no_improve         = ckpt.get('no_improve', 0)
        print(f"   Kontynuacja od epoki {start_epoch} | Best Val Loss: {best_val_loss:.4f}\n")
    else:
        print("🆕 Trening od zera.\n")

    # ==========================================
    # 6. TRENING
    # ==========================================
    print(f"🚀 Start! {EPOCHS} epok | batch={BATCH_SIZE} | {len(train_ds)} kafelków treningowych")
    print(f"   (Ctrl+C aby zatrzymać i wznowić później)\n")

    for epoch in range(start_epoch, EPOCHS):

        # ---------- TRENING ----------
        model.train()
        epoch_loss = 0
        train_tp = train_fp = train_fn = 0.0

        for b_nmt, b_mask in train_loader:
            b_nmt  = b_nmt.to(device,  non_blocking=True)
            b_mask = b_mask.to(device, non_blocking=True)

            optimizer.zero_grad()

            with torch.amp.autocast('cuda', enabled=use_amp):
                outputs = model(b_nmt)
                loss    = hybrid_loss(outputs, b_mask)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()

            if not torch.isnan(loss):
                epoch_loss += loss.item()

            with torch.no_grad():
                preds = (torch.sigmoid(outputs) > 0.5).float()
                train_tp += (preds * b_mask).sum().item()
                train_fp += (preds * (1 - b_mask)).sum().item()
                train_fn += ((1 - preds) * b_mask).sum().item()

        avg_train_loss = epoch_loss / len(train_loader)
        avg_train_iou  = train_tp / (train_tp + train_fp + train_fn + 1e-6)

        # ---------- WALIDACJA ----------
        model.eval()
        val_loss    = 0
        val_batches = 0
        val_tp = val_fp = val_fn = 0.0

        with torch.no_grad():
            for b_nmt, b_mask in val_loader:
                b_nmt  = b_nmt.to(device,  non_blocking=True)
                b_mask = b_mask.to(device, non_blocking=True)

                with torch.amp.autocast('cuda', enabled=use_amp):
                    outputs    = model(b_nmt)
                    batch_loss = hybrid_loss(outputs, b_mask)

                if not torch.isnan(batch_loss):
                    val_loss    += batch_loss.item()
                    val_batches += 1

                preds = (torch.sigmoid(outputs) > 0.5).float()
                val_tp += (preds * b_mask).sum().item()
                val_fp += (preds * (1 - b_mask)).sum().item()
                val_fn += ((1 - preds) * b_mask).sum().item()

        avg_val_loss = val_loss / max(val_batches, 1)
        avg_val_iou  = val_tp / (val_tp + val_fp + val_fn + 1e-6)

        history_train_loss.append(avg_train_loss)
        history_val_loss.append(avg_val_loss)
        history_train_iou.append(avg_train_iou)
        history_val_iou.append(avg_val_iou)

        # --- Zapisz najlepszy model ---
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            no_improve    = 0
            torch.save({
                'epoch':                epoch,
                'model_state_dict':     model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'scaler_state_dict':    scaler.state_dict(),
                'best_val_loss':        best_val_loss,
                'history_train_loss':   history_train_loss,
                'history_val_loss':     history_val_loss,
                'history_train_iou':    history_train_iou,
                'history_val_iou':      history_val_iou,
                'no_improve':           no_improve,
            }, "best_model.pth")
            print(f"  💾 Nowy najlepszy! Val Loss: {avg_val_loss:.4f} | Val IoU: {avg_val_iou:.2%}")
        else:
            no_improve += 1

        print(
            f"Epoka {epoch+1:03d}/{EPOCHS} | "
            f"Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f} | "
            f"Train IoU: {avg_train_iou:.2%} | Val IoU: {avg_val_iou:.2%} | "
            f"LR: {optimizer.param_groups[0]['lr']:.6f}"
        )

        # --- Zapisz ostatni checkpoint po każdej epoce ---
        torch.save({
            'epoch':                epoch,
            'model_state_dict':     model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scheduler_state_dict': scheduler.state_dict(),
            'scaler_state_dict':    scaler.state_dict(),
            'best_val_loss':        best_val_loss,
            'history_train_loss':   history_train_loss,
            'history_val_loss':     history_val_loss,
            'history_train_iou':    history_train_iou,
            'history_val_iou':      history_val_iou,
            'no_improve':           no_improve,
        }, "last_checkpoint.pth")

        # --- Early stopping ---
        if no_improve >= patience:
            print(f"\n⏹ Early stopping po {epoch+1} epokach (brak poprawy przez {patience} epok).")
            break

        # --- Scheduler krok NA KOŃCU epoki, po optimizer.step() ---
        scheduler.step()

    # ==========================================
    # 7. WYKRESY
    # ==========================================
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].plot(history_train_loss, label='Train Loss')
    axes[0].plot(history_val_loss,   label='Val Loss')
    axes[0].set_title('Historia Loss'); axes[0].set_xlabel('Epoka')
    axes[0].legend(); axes[0].grid(True)

    axes[1].plot(history_train_iou, label='Train IoU')
    axes[1].plot(history_val_iou,   label='Val IoU')
    axes[1].set_title('Historia IoU'); axes[1].set_xlabel('Epoka')
    axes[1].legend(); axes[1].grid(True)

    plt.tight_layout()
    plt.savefig("training_history.png", dpi=150)
    plt.show()

    # ==========================================
    # 8. WIZUALIZACJA PREDYKCJI
    # ==========================================
    best_ckpt = torch.load("best_model.pth", map_location=device, weights_only=False)
    model.load_state_dict(best_ckpt['model_state_dict'])
    model.eval()
    with torch.no_grad():
        t_nmt, t_mask = next(iter(val_loader))
        pred        = torch.sigmoid(model(t_nmt.to(device)))
        pred_binary = (pred > 0.5).float()

    plt.figure(figsize=(15, 5))
    plt.subplot(1, 3, 1); plt.imshow(t_nmt[0].squeeze().cpu(),       cmap='viridis'); plt.title("NMPT (Bydgoszcz)")
    plt.subplot(1, 3, 2); plt.imshow(t_mask[0].squeeze().cpu(),      cmap='gray');    plt.title("Urzędowe BDOT10k")
    plt.subplot(1, 3, 3); plt.imshow(pred_binary[0].cpu().squeeze(), cmap='gray');    plt.title("Predykcja AI")
    plt.tight_layout()
    plt.show()