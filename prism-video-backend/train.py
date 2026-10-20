# train.py — REPLACE ENTIRE FILE

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import transforms, datasets
import timm
import os
from tqdm import tqdm
from sklearn.metrics import roc_auc_score
import numpy as np

def main():
    DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"[PRISM] Training on: {DEVICE.upper()}")

    BASE       = 'data/processed/Celeb_V2'
    TRAIN_PATH = os.path.join(BASE, 'Train')
    VAL_PATH   = os.path.join(BASE, 'Val')
    TEST_PATH  = os.path.join(BASE, 'Test')

    TRAIN_TRANSFORM = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225])
    ])
    VAL_TRANSFORM = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225])
    ])

    train_ds = datasets.ImageFolder(TRAIN_PATH, transform=TRAIN_TRANSFORM)
    val_ds   = datasets.ImageFolder(VAL_PATH,   transform=VAL_TRANSFORM)
    test_ds  = datasets.ImageFolder(TEST_PATH,  transform=VAL_TRANSFORM)

    print(f"[PRISM] Class mapping: {train_ds.class_to_idx}")
    FAKE_IDX = train_ds.class_to_idx.get('fake', train_ds.class_to_idx.get('Fake', 1))
    print(f"[PRISM] Fake class index: {FAKE_IDX}")
    print(f"[PRISM] Train: {len(train_ds)} | Val: {len(val_ds)} | Test: {len(test_ds)}")

    # num_workers=0 fixes Windows multiprocessing crash
    train_loader = DataLoader(train_ds, batch_size=64, shuffle=True,
                          num_workers=0, pin_memory=True)
    val_loader   = DataLoader(val_ds,   batch_size=64, shuffle=False,
                          num_workers=0, pin_memory=True)
    test_loader  = DataLoader(test_ds,  batch_size=64, shuffle=False,
                          num_workers=0, pin_memory=True)

    class DeepfakeDetector(nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone = timm.create_model(
                'efficientnet_b4',
                pretrained=True,
                num_classes=0,
                global_pool='avg'
            )
            self.head = nn.Sequential(
                nn.Dropout(0.4),
                nn.Linear(self.backbone.num_features, 1)
            )
        def forward(self, x):
            return self.head(self.backbone(x)).squeeze(1)

    model     = DeepfakeDetector().to(DEVICE)
    criterion = nn.BCEWithLogitsLoss()

    scaler = torch.amp.GradScaler('cuda')

    def run_epoch(loader, train=True, optimizer=None):
        model.train() if train else model.eval()
        total_loss, all_preds, all_labels = 0, [], []
        ctx = torch.enable_grad() if train else torch.no_grad()
        with ctx:
            for imgs, labels in tqdm(loader, leave=False):
                imgs   = imgs.to(DEVICE)
                binary = (labels == FAKE_IDX).float().to(DEVICE)
                if train:
                    optimizer.zero_grad()
                    with torch.amp.autocast('cuda'):
                        out  = model(imgs)
                        loss = criterion(out, binary)
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    with torch.amp.autocast('cuda'):
                        out  = model(imgs)
                        loss = criterion(out, binary)
                total_loss += loss.item()
                all_preds.extend(torch.sigmoid(out).detach().float().cpu().numpy())
                all_labels.extend(binary.detach().cpu().numpy())        
        auc = roc_auc_score(all_labels, all_preds)
        acc = ((np.array(all_preds) >= 0.5) == np.array(all_labels)).mean()
        return total_loss / len(loader), auc, acc

    # ── Phase 1: head only ───────────────────────────────────────────────
    print("\n── Phase 1: Training head only (5 epochs) ──")
    for p in model.backbone.parameters():
        p.requires_grad = False

    optimizer = torch.optim.Adam(model.head.parameters(), lr=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=5)

    for epoch in range(5):
        tr_loss, tr_auc, tr_acc = run_epoch(train_loader, train=True,  optimizer=optimizer)
        vl_loss, vl_auc, vl_acc = run_epoch(val_loader,   train=False)
        scheduler.step()
        print(f"Epoch {epoch+1}/5  | "
              f"Train loss={tr_loss:.4f} acc={tr_acc*100:.1f}% auc={tr_auc:.4f} | "
              f"Val   loss={vl_loss:.4f} acc={vl_acc*100:.1f}% auc={vl_auc:.4f}")

    # ── Phase 2: fine-tune last blocks ───────────────────────────────────
    print("\n── Phase 2: Fine-tuning full model (10 epochs) ──")
    for name, p in model.backbone.named_parameters():
        if any(x in name for x in ['blocks.6', 'blocks.7', 'conv_head', 'bn2']):
            p.requires_grad = True

    optimizer = torch.optim.Adam([
        {'params': model.head.parameters(),                                      'lr': 1e-4},
        {'params': filter(lambda p: p.requires_grad,
                   model.backbone.parameters()),                                 'lr': 1e-5}
    ])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=10)

    best_auc = 0
    for epoch in range(10):
        tr_loss, tr_auc, tr_acc = run_epoch(train_loader, train=True,  optimizer=optimizer)
        vl_loss, vl_auc, vl_acc = run_epoch(val_loader,   train=False)
        scheduler.step()
        print(f"Epoch {epoch+1}/10 | "
              f"Train loss={tr_loss:.4f} acc={tr_acc*100:.1f}% auc={tr_auc:.4f} | "
              f"Val   loss={vl_loss:.4f} acc={vl_acc*100:.1f}% auc={vl_auc:.4f}")
        if vl_auc > best_auc:
            best_auc = vl_auc
            os.makedirs('models', exist_ok=True)
            torch.save(model.state_dict(), 'models/efficientnet_b4.pth')
            print(f"  ✓ Saved best model (AUC={best_auc:.4f})")

    # ── Test evaluation ──────────────────────────────────────────────────
    print("\n── Final Test Evaluation ──")
    ts_loss, ts_auc, ts_acc = run_epoch(test_loader, train=False)
    print(f"Test acc={ts_acc*100:.1f}%  auc={ts_auc:.4f}")
    print(f"\n[PRISM] Done. Best Val AUC: {best_auc:.4f}")
    print("[PRISM] Weights saved → models/efficientnet_b4.pth")


if __name__ == '__main__':
    main()