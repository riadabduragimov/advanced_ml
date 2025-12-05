import torch
import torch.nn.functional as F
from torch_geometric.loader import DataLoader
from model import GINModel
from data_processing import Tox21Dataset, load_sdf
from sklearn.model_selection import train_test_split
from tqdm import tqdm
import numpy as np

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Load dataset
df, tasks = load_sdf()
train_df, test_df = train_test_split(df, test_size=0.2, random_state=42)
train_df, val_df = train_test_split(train_df, test_size=0.1, random_state=42)

train_dataset = Tox21Dataset('./train', train_df, tasks)
val_dataset = Tox21Dataset('./val', val_df, tasks)
test_dataset = Tox21Dataset('./test', test_df, tasks)

train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)

model = GINModel(input_dim=11, edge_dim=6, hidden_dim=64, output_dim=len(tasks)).to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

def train():
    model.train()
    total_loss = 0
    for data in tqdm(train_loader, leave=False):
        data = data.to(device)
        optimizer.zero_grad()
        out = model(data.x, data.edge_index, data.edge_attr, data.batch)
        is_labeled = ~torch.isnan(data.y)
        target = torch.nan_to_num(data.y, nan=0.0)
        loss = F.binary_cross_entropy_with_logits(out, target, reduction='none')
        loss = (loss * is_labeled.float()).sum() / is_labeled.float().sum()
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    return total_loss / len(train_loader)

def evaluate(loader):
    model.eval()
    y_true, y_pred = [], []
    with torch.no_grad():
        for data in loader:
            data = data.to(device)
            out = model(data.x, data.edge_index, data.edge_attr, data.batch)
            y_true.append(data.y.cpu())
            y_pred.append(out.cpu())
    y_true = torch.cat(y_true, 0).numpy()
    y_pred = torch.cat(y_pred, 0).numpy()
    roc_scores = []
    from sklearn.metrics import roc_auc_score
    for i in range(y_true.shape[1]):
        mask = ~np.isnan(y_true[:, i])
        if mask.sum() > 0:
            try:
                roc_scores.append(roc_auc_score(y_true[mask, i], y_pred[mask, i]))
            except ValueError:
                pass
    return np.mean(roc_scores)

best_val_auc = 0
for epoch in range(1, 101):
    loss = train()
    val_auc = evaluate(val_loader)
    if val_auc > best_val_auc:
        best_val_auc = val_auc
        torch.save(model.state_dict(), 'tox21_gin_model.pth')
    print(f"Epoch {epoch}: Loss={loss:.4f}, Val AUC={val_auc:.4f}")
