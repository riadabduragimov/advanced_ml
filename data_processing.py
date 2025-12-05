import pandas as pd
import torch
from torch_geometric.data import InMemoryDataset, Data
from rdkit import Chem
from rdkit.Chem import PandasTools
from tqdm import tqdm

# Load SDF
def load_sdf(path="tox21_10k_data_all.sdf"):
    df = PandasTools.LoadSDF(path)
    df["smiles"] = df["ROMol"].apply(Chem.MolToSmiles)
    tasks = ['NR-AR', 'SR-ARE', 'NR-Aromatase', 'NR-ER-LBD', 'NR-AhR', 'SR-MMP',
             'NR-ER', 'NR-PPAR-gamma', 'SR-p53', 'SR-ATAD5', 'NR-AR-LBD', 'SR-HSE']
    df[tasks] = df[tasks].apply(pd.to_numeric, errors='coerce')
    return df, tasks

# Atom features
def get_atom_features(mol):
    features = []
    for atom in mol.GetAtoms():
        symbol = [1 if atom.GetSymbol() == k else 0 
                  for k in ['C', 'N', 'O', 'S', 'F', 'Cl', 'Br', 'I']]
        if sum(symbol) == 0: 
            symbol = [0]*8
        features.append(symbol + [
            atom.GetDegree(),
            int(atom.GetTotalNumHs()),
            int(atom.GetIsAromatic()),
        ])
    return torch.tensor(features, dtype=torch.float)

# Edge features
def get_edge_features(mol):
    edge_features = []
    for bond in mol.GetBonds():
        bt = bond.GetBondType()
        bond_feats = [
            int(bt == Chem.BondType.SINGLE),
            int(bt == Chem.BondType.DOUBLE),
            int(bt == Chem.BondType.TRIPLE),
            int(bt == Chem.BondType.AROMATIC),
            int(bond.GetIsConjugated()),
            int(bond.IsInRing()),
        ]
        edge_features.append(bond_feats)
        edge_features.append(bond_feats)  # Undirected graph
    
    if not edge_features:
        return torch.empty((0, 6), dtype=torch.float)
    
    return torch.tensor(edge_features, dtype=torch.float)

# Dataset class
class Tox21Dataset(InMemoryDataset):
    def __init__(self, root, df, tasks, transform=None):
        self.df = df
        self.tasks = tasks
        super().__init__(root, transform)
        self.data, self.slices = torch.load(self.processed_paths[0], weights_only=False)
    
    @property
    def processed_file_names(self):
        return ['tox21_data.pt']
    
    def process(self):
        data_list = []
        print("Featurizing molecules...")
        for idx, row in tqdm(self.df.iterrows(), total=self.df.shape[0]):
            mol = row['ROMol']
            if mol is None: continue
            
            x = get_atom_features(mol)
            
            edge_indices = []
            for bond in mol.GetBonds():
                i = bond.GetBeginAtomIdx()
                j = bond.GetEndAtomIdx()
                edge_indices.append((i, j))
                edge_indices.append((j, i))
            if not edge_indices: continue
            
            edge_index = torch.tensor(edge_indices, dtype=torch.long).t().contiguous()
            edge_attr = get_edge_features(mol)
            y = torch.tensor(row[self.tasks].values.astype(float), dtype=torch.float).view(1, -1)
            
            data = Data(x=x, edge_index=edge_index, edge_attr=edge_attr, y=y)
            data_list.append(data)
        
        data, slices = self.collate(data_list)
        torch.save((data, slices), self.processed_paths[0])
