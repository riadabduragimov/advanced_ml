import torch
from model import GINModel
from torch_geometric.data import Data, Batch
from rdkit import Chem

class Tox21Predictor:
    def __init__(self, model_path):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.tasks = ['NR-AR', 'SR-ARE', 'NR-Aromatase', 'NR-ER-LBD', 'NR-AhR', 'SR-MMP',
                      'NR-ER', 'NR-PPAR-gamma', 'SR-p53', 'SR-ATAD5', 'NR-AR-LBD', 'SR-HSE']
        self.model = GINModel(input_dim=11, edge_dim=6, hidden_dim=64, output_dim=12)
        self.model.load_state_dict(torch.load(model_path, map_location=self.device))
        self.model.to(self.device)
        self.model.eval()

    def _get_atom_features(self, mol):
        features = []
        for atom in mol.GetAtoms():
            symbol = [1 if atom.GetSymbol() == k else 0 
                     for k in ['C','N','O','S','F','Cl','Br','I']]
            if sum(symbol)==0: symbol=[0]*8
            features.append(symbol + [atom.GetDegree(), int(atom.GetTotalNumHs()), int(atom.GetIsAromatic())])
        return torch.tensor(features, dtype=torch.float)
    
    def _get_edge_features(self, mol):
        edge_features=[]
        for bond in mol.GetBonds():
            bt = bond.GetBondType()
            bond_feats=[int(bt==Chem.BondType.SINGLE), int(bt==Chem.BondType.DOUBLE),
                        int(bt==Chem.BondType.TRIPLE), int(bt==Chem.BondType.AROMATIC),
                        int(bond.GetIsConjugated()), int(bond.IsInRing())]
            edge_features.append(bond_feats)
            edge_features.append(bond_feats)
        if not edge_features: return torch.empty((0,6),dtype=torch.float)
        return torch.tensor(edge_features,dtype=torch.float)
    
    def preprocess(self, smiles):
        mol = Chem.MolFromSmiles(smiles)
        if mol is None: return None
        x = self._get_atom_features(mol)
        edge_indices=[]
        for bond in mol.GetBonds():
            i=j=bond.GetBeginAtomIdx()
            j=bond.GetEndAtomIdx()
            edge_indices.append((i,j))
            edge_indices.append((j,i))
        edge_index = torch.tensor(edge_indices,dtype=torch.long).t().contiguous() if edge_indices else torch.empty((2,0),dtype=torch.long)
        edge_attr = self._get_edge_features(mol)
        data = Data(x=x, edge_index=edge_index, edge_attr=edge_attr)
        return Batch.from_data_list([data])
    
    def predict(self, smiles):
        batch = self.preprocess(smiles)
        if batch is None: return {"error":"Invalid SMILES string"}
        batch = batch.to(self.device)
        with torch.no_grad():
            logits = self.model(batch.x,batch.edge_index,batch.edge_attr,batch.batch)
            probs = torch.sigmoid(logits).cpu().numpy()[0]
        return {task: float(f"{prob:.4f}") for task, prob in zip(self.tasks, probs)}
