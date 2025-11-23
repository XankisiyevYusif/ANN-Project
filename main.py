import torch
# x=torch.tensor([-2.0,-1.0,0,1,2,3,4])
# sigmo=torch.sigmoid(x)
# print(sigmo)

# x=torch.tensor([-3.1,-1,1,0,2.1,3.75])
# relu=torch.relu(x)
# print(relu)

# x=torch.tensor([2.0,1.0,0.1])  dds
# softmax=torch.softmax(x,dim=0)
# print(softmax)

# x=torch.tensor([
#     [1.0,2.0,3.0],
#     [0.0,5.0,6.0],
#     [2.0,1.0,3.0]
# ])
# softmax=torch.softmax(x,dim=1)
# print(softmax)

import torch
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import torch.nn as nn

df = pd.read_excel("fraud_dataset.xlsx")
X = df.drop("target", axis=1).values
y = df["target"].values

scaler = StandardScaler()
X = scaler.fit_transform(X)

X = torch.tensor(X, dtype=torch.float32)
y = torch.tensor(y, dtype=torch.float32).view(-1,1)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

class FraudNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(5, 16)
        self.fc2 = nn.Linear(16, 8)
        self.fc3 = nn.Linear(8, 1)

    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        x = torch.sigmoid(self.fc3(x))
        return x


model = FraudNet()
criterion = nn.BCELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

epochs = 3000

for epoch in range(epochs):
    y_pred = model(X)
    loss = criterion(y_pred, y)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    # if (epoch+0)%400==0:
    #     print(f"Epoch {epoch} Loss: {loss.item():.4f}")

test_patient = torch.tensor([[1137,0,8,0,1]], dtype=torch.float32)
test_patient = torch.tensor(scaler.transform(test_patient.numpy()), dtype=torch.float32)

with torch.no_grad():
    prob = model(test_patient).item()
    print("Fraud probability is:", prob)
