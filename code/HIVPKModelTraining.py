"""
固定β(A) = β0 / (1 + α0 * A(t)),
将k(V)表示为神经网络
"""

import math
import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt

torch.manual_seed(42)
np.random.seed(42)


# =========================
# 基本设置
# =========================
DTYPE = torch.float64
torch.set_default_dtype(DTYPE)

DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
print("Using device:", DEVICE)

EXCEL_PATH = r"D:/AI4Epidemic/AI4HIV/Data/Patient7190.xlsx"
OUT_DIR = r"D:/AI4Epidemic/AI4HIV/Model4_Result"
os.makedirs(OUT_DIR, exist_ok=True)

eps = 1e-12
iters = 10000

# 固定参数
d = 0.01
c = 23.0
V1 = 3.0
# lamda = 6495
# delta = 1.5



# 已知初值
T0 = 649500.0
# V0 = 23988.3291901949
# A0 = 512.861383991365
# V0 = 346.7368505 #ID 4236
# A0 = 660.693448

V0 = 2691.534804 #ID 7190
A0 = 602.5595861
# A20 = 0.0



# 参数范围
BOUNDS = {
    "k": (1e-5, 0.5),
    "k1": (0.1, 0.9),
    "k2": (0.01, 0.4),
    "w": (1.0, 5.0),
    "p": (1, 200),
    # "V2": (0.2, 20),
    "alpha0": (0.00001, 1),
    # "beta0": (1e-6, 1e-3)
}

# BOUNDS = {
#     "beta": (1e-11, 1e-5),
#     "k": (1e-5, 1.0),
#     "lambda": (6495, 6495),
#     "k1": (1.1015e-2, 1.1015e-2),
#     "k2": (1.0318e-2, 1.0318e-2),
#     "w": (1.0, 1.0),
#     "p": (8.8786e1, 8.8786e1),
#     "V2": (6.7844, 6.7844),
#     "delta": (1.5, 1.5),
# }


def log_bound(raw, low, high):
    low = torch.as_tensor(low, dtype=DTYPE, device=raw.device)
    high = torch.as_tensor(high, dtype=DTYPE, device=raw.device)
    return torch.exp(
        torch.log(low) + (torch.log(high) - torch.log(low)) * torch.sigmoid(raw)
    )


def inverse_log_bound(value, low, high):
    if not low < value < high:
        raise ValueError(
            f"Initial value {value} must be inside ({low}, {high})"
        )

    ratio = (
        math.log(value) - math.log(low)
    ) / (
        math.log(high) - math.log(low)
    )

    return math.log(ratio / (1.0 - ratio))

PRIORS = {
    "k1": 0.1112,
    "k2": 0.3264,
    "w": 1.1,
    "p": 16.3771,
    # "V2": 1.0221,
    "alpha0": 0.511491,
    # "beta0": 0.000100099, 
}


def grad(y, x):
    return torch.autograd.grad(
        y,
        x,
        grad_outputs=torch.ones_like(y),
        create_graph=True,
        retain_graph=True,
    )[0]


# =========================
# 1. 读取数据
# =========================
df = pd.read_excel(EXCEL_PATH, sheet_name="Sheet1")

time = torch.tensor(df["time"].values, device=DEVICE, dtype=DTYPE).view(-1, 1)

# HIVDNA 对应 V(t)，bNAbs 对应 A(t)
obs_V = torch.tensor(df["HIVDNA"].values, device=DEVICE, dtype=DTYPE).view(-1, 1)
obs_A = torch.tensor(df["bNAbs"].values, device=DEVICE, dtype=DTYPE).view(-1, 1)

# mask_V = torch.isfinite(obs_V)
# mask_A = torch.isfinite(obs_A)

# obs_V = torch.nan_to_num(obs_V, nan=1.0)
# obs_A = torch.nan_to_num(obs_A, nan=1.0)

# t_min = time.min()
# t_max = time.max()
# t_scale = t_max - t_min

# x_data = (time - t_min) / t_scale
# x0 = torch.zeros(1, 1, device=DEVICE, dtype=DTYPE)

mask_V = torch.isfinite(obs_V).view(-1)
mask_A = torch.isfinite(obs_A).view(-1)

t_min = time.min()
t_max = time.max()
t_scale = t_max - t_min

x_data = (time - t_min) / t_scale
# x_data = time

# 只保留真实观测点
x_V_data = x_data[mask_V]
y_V_data = obs_V[mask_V]

x_A_data = x_data[mask_A]
y_A_data = obs_A[mask_A]

x0 = torch.zeros(1, 1, device=DEVICE, dtype=DTYPE)


# =========================
# 定义多层感知机类
# =========================
class BuildMLP(nn.Module):
    
    '''
    Builds a standard multilayer perceptron (MLP) with options.
    
    Args:
        input_features: integer number of input features
        layers:         list of integer layer sizes
        activation:     instantiated activation function
        linear_output:  boolean indicator for linear output
    
    Inputs:
        x: torch float tensor of inputs
    
    Returns:
        y: torch float tensor of outputs
    '''
    
    def __init__(self, 
                 input_features, 
                 layers, 
                 activation=None, 
                 linear_output=True,
                 output_activation=None,
                 use_batchnorm=False,
                 dropout_rate=0.0):
        
        # initialization
        super().__init__()
        self.input_features = input_features
        self.layers = layers
        self.activation = activation if activation is not None else nn.Sigmoid()
        self.linear_output = linear_output
        if output_activation is not None:
            self.output_activation = output_activation
        else:
            self.output_activation = self.activation
        self.use_batchnorm = use_batchnorm
        self.dropout_rate = dropout_rate
        
        # hidden layers
        operations = []
        for i, layer in enumerate(layers[:-1]):
            
            # add linear activation
            operations.append(nn.Linear(
                in_features=self.input_features,
                out_features=layer,
                bias=True))
            self.input_features = layer
            
            # batch norm
            if self.use_batchnorm:
                operations.append(nn.BatchNorm1d(layer))
            
            # add nonlinear activation 
            operations.append(self.activation)
            
            # dropout
            if self.dropout_rate > 0:
                operations.append(nn.Dropout(p=self.dropout_rate))
            
        # output layer
        operations.append(nn.Linear(
                in_features=self.input_features,
                out_features=layers[-1],
                bias=True))
        if not self.linear_output:
            operations.append(self.output_activation)
                
        # convert module list to sequential model
        self.MLP = nn.Sequential(*operations)
        
    def forward(self, x):
        
        # run the model
        y = self.MLP(x)
        
        return y
        
        

class SoftplusReLU(nn.Module):
   
    '''
    Modified Softplus activation function where large values 
    are ReLU activated to prevent floating point blowup.
   
    Args:
        threshold: scalar float for Softplus/ReLU cutoff
   
    Inputs:
        x: torch float tensor of inputs
   
    Returns:
        x: torch float tensor of outputs
    '''
   
    def __init__(self, threshold=20.0):
       
        super().__init__()
        self.threshold = threshold
        self.softplus = nn.Softplus()
        self.relu = nn.ReLU()
       
    def forward(self, x):
       
        # Softplus for small values, ReLU for large
        x = torch.where(x < 20.0, 
                        self.softplus(x), 
                        self.relu(x))
       
        return x


class StateNet(nn.Module):
    """
    x=t_norm -> T,I,V,A,A2
    """
    def __init__(self, scale=1e4):
        super().__init__()
        self.scale = scale

        self.mlp = BuildMLP(
            input_features=1,
            layers=[64, 64, 64, 5],
            activation=nn.Sigmoid(),
            linear_output=False,
            output_activation=SoftplusReLU()
        )

    def forward(self, inputs):

        outputs = self.scale * self.mlp(inputs)

        return outputs

class k_MLP(nn.Module):
    '''
    Construct MLP surrogate model for the unknown diffusivity function. 
    Includes three hidden layers with 32 sigmoid-activated neurons. Output
    is softplus-activated to keep predicted diffusivities non-negative.
    
    Inputs:
        input_features (int): number of input features
        scale        (float): input scaling factor
    
    Args:
        V (torch tensor): predicted A values with shape (N, 1)
        t (torch tensor): optional time values with shape (N, 1)
        
    Returns:
        k (torch tensor): predicted drug elimination rate with shape (N, 1)
    '''
    def __init__(self, input_features=1, scale=1e4):

        super().__init__()
        self.inputs = input_features
        self.scale = scale
        self.low, self.high = BOUNDS["k"]

        self.mlp = BuildMLP(
            input_features=input_features,
            layers=[32, 32, 32, 1],
            activation=nn.Sigmoid(),
            linear_output=False,
            output_activation=nn.Sigmoid()
        )

    def forward(self, V, t=None):

        if t is None:
            k = self.mlp(V)
        else:
            k = self.mlp(torch.cat([V, t], dim=1))

        return k    #log_bound(k, self.low, self.high)
    

class HIV_BINN(nn.Module):
    def __init__(self):
        super().__init__()

        self.surface_fitter = StateNet()

        # coupling function 
        self.k_net = k_MLP()


        # model parameters
        # self.raw_lambda = nn.Parameter(torch.tensor(0.0, dtype=DTYPE))
        # self.raw_k1 = nn.Parameter(torch.tensor(0.0, dtype=DTYPE))
        # self.raw_k2 = nn.Parameter(torch.tensor(0.0, dtype=DTYPE))
        # self.raw_w = nn.Parameter(torch.tensor(0.0, dtype=DTYPE))
        # self.raw_p = nn.Parameter(torch.tensor(0.0, dtype=DTYPE))
        # self.raw_V2 = nn.Parameter(torch.tensor(0.0, dtype=DTYPE))
        # self.raw_delta = nn.Parameter(torch.tensor(0.0, dtype=DTYPE))
        # self.raw_alpha0 = nn.Parameter(torch.tensor(0.0, dtype=DTYPE))
        # self.raw_beta0 = nn.Parameter(torch.tensor(0.0, dtype=DTYPE))

        # self.raw_lambda = nn.Parameter(torch.tensor(
        #     inverse_log_bound(PRIORS["lambda"],*BOUNDS["lambda"],), dtype=DTYPE,))

        self.raw_k1 = nn.Parameter(torch.tensor(
            inverse_log_bound(PRIORS["k1"],*BOUNDS["k1"],), dtype=DTYPE,))

        self.raw_k2 = nn.Parameter(torch.tensor(
            inverse_log_bound(PRIORS["k2"],*BOUNDS["k2"],), dtype=DTYPE,))
        
        self.raw_w = nn.Parameter(torch.tensor(
            inverse_log_bound(PRIORS["w"],*BOUNDS["w"],), dtype=DTYPE,))

        self.raw_p = nn.Parameter(torch.tensor(
            inverse_log_bound(PRIORS["p"],*BOUNDS["p"],), dtype=DTYPE,))
        
        # self.raw_V2 = nn.Parameter(torch.tensor(
        #     inverse_log_bound(PRIORS["V2"],*BOUNDS["V2"],), dtype=DTYPE,))

        # self.raw_delta = nn.Parameter(torch.tensor(
        #     inverse_log_bound(PRIORS["delta"],*BOUNDS["delta"],), dtype=DTYPE,))
        
        self.raw_alpha0 = nn.Parameter(torch.tensor(
            inverse_log_bound(PRIORS["alpha0"],*BOUNDS["alpha0"],), dtype=DTYPE,))

        # self.raw_beta0 = nn.Parameter(torch.tensor(
        #     inverse_log_bound(PRIORS["beta0"],*BOUNDS["beta0"],), dtype=DTYPE,))
        


        self.t_min = 0.0
        self.t_max = 1.0

        # loss weight
        self.IC_weight = 1e1
        self.data_weight = 1e0
        self.ode_weight = 1e0
        self.dkdV_weight = 1e16
        self.gamma = 0.0

        # number of samples for ode loss
        self.num_samples = 1000

    def forward(self, inputs):

        # cache input batch for ode loss
        self.inputs = inputs

        return self.surface_fitter(self.inputs)
    
    def states(self, x):
        return self.surface_fitter(x)

    def k_fun(self, V):
        return self.k_net(V)
    
    def scalar_params(self):
        return {
            # "lambda": log_bound(self.raw_lambda, *BOUNDS["lambda"]),
            "k1": log_bound(self.raw_k1, *BOUNDS["k1"]),
            "k2": log_bound(self.raw_k2, *BOUNDS["k2"]),
            "w": log_bound(self.raw_w, *BOUNDS["w"]),
            "p": log_bound(self.raw_p, *BOUNDS["p"]),
            # "V2": log_bound(self.raw_V2, *BOUNDS["V2"]),
            # "delta": log_bound(self.raw_delta, *BOUNDS["delta"]),
            "alpha0": log_bound(self.raw_alpha0, *BOUNDS["alpha0"]),
            # "beta0": log_bound(self.raw_alpha0, *BOUNDS["beta0"]),
        }
    
    def gls_data_loss(self):
        """
        数据损失和初值损失
        """
        S = self.states(x_data)
        pred_V = S[:, 2:3]
        pred_A = S[:, 3:4]

        loss_V = (
            torch.log(pred_V[mask_V] + eps)
            - torch.log(obs_V[mask_V] + eps)
        ) ** 2

        loss_A = (
            torch.log(pred_A[mask_A] + eps)
            - torch.log(obs_A[mask_A] + eps)
        ) ** 2

        loss_V = loss_V * pred_V[mask_V].abs().clamp(min=1.0) ** (-self.gamma)
        loss_A = loss_A * pred_A[mask_A].abs().clamp(min=1.0) ** (-self.gamma)

       
        pred_T0 = S[0, 0:1]
        pred_I0 = S[0, 1:2]
        pred_V0 = S[0, 2:3]
        pred_A0 = S[0, 3:4]
        # pred_A20 = S[0, 4:5]

        target_T0 = torch.tensor([[T0]], device=DEVICE, dtype=DTYPE)
        target_V0 = torch.tensor([[V0]], device=DEVICE, dtype=DTYPE)
        target_A0 = torch.tensor([[A0]], device=DEVICE, dtype=DTYPE)
        # target_A20 = torch.tensor([[A20]], device=DEVICE, dtype=DTYPE)

        par = self.scalar_params()

        target_I0 = c * target_V0 / par["p"]

        ic_log_loss = (
            (torch.log(pred_T0 + eps) - torch.log(target_T0 + eps)) ** 2
            + (torch.log(pred_I0 + eps) - torch.log(target_I0 + eps)) ** 2
            + (torch.log(pred_V0 + eps) - torch.log(target_V0 + eps)) ** 2
            + (torch.log(pred_A0 + eps) - torch.log(target_A0 + eps)) ** 2
        ).mean()

        return (
            torch.mean(loss_V)
            + torch.mean(loss_A)
            + self.IC_weight * ic_log_loss
        )

        # ic_A20_loss = ((pred_A20 - target_A20) / 1.0) ** 2

        # return (
        #     torch.mean(loss_V)
        #     + torch.mean(loss_A)
        #     + self.IC_weight * ic_log_loss
        #     + self.IC_weight * ic_A20_loss.mean()
        # )
    

    def ode_loss(self, x):

        x = x.clone().detach().requires_grad_(True)
        par = self.scalar_params()

        S = self.states(x)

        T = S[:, 0:1]
        I = S[:, 1:2]
        V = S[:, 2:3]
        A = S[:, 3:4]
        A2 = S[:, 4:5]

        pred_I0 = S[0, 1:2]
        target_V0 = torch.tensor([[V0]], device=DEVICE, dtype=DTYPE)
        target_I0 = c * target_V0 / par["p"]


        dT_dt = grad(T, x) / t_scale
        dI_dt = grad(I, x) / t_scale
        dV_dt = grad(V, x) / t_scale
        dA_dt = grad(A, x) / t_scale
        dA2_dt = grad(A2, x) / t_scale

        # 约束参数
        beta0 = 1.5 * target_I0 / T0 / V0
        lamda = d * T0 + beta0 * T0 * V0
        
        V2 = par["k1"]* V1 / par["k2"]
        delta = 1.5 / (target_I0 ** (par["w"] - 1))

        # infection rate
        beta_A = beta0 / (1 + par["alpha0"] * A)

        # drug elimination rate
        k_V = self.k_fun(torch.log10(V))

        rT = dT_dt - (lamda - d * T - beta_A * T * V)
        rI = dI_dt - (beta_A * T * V -delta * torch.pow(I + eps, par["w"]))
        rV = dV_dt - (par["p"] * I - c * V)
        rA = dA_dt - (-par["k1"] * A + par["k2"] * V2 / V1 * A2 - k_V * A)
        rA2 = dA2_dt - (par["k1"] * V1 / V2 * A - par["k2"] * A2)

        R = torch.cat([rT, rI, rV, rA, rA2], dim=1)

        scale = torch.cat([T, I, V, A, A2 + 1.0], dim=1).detach().clamp_min(1.0)

        # derivative constraints on eligible parameter terms
        self.k_loss = 0

      
        # dbetadA = grad(beta_A, A)
        # self.beta_loss += self.dbetadA_weight * torch.where(
        #     dbetadA > 0.0, dbetadA**2, torch.zeros_like(dbetadA))
    
        # dkdV = grad(k_V, V)
        # self.k_loss += self.dkdV_weight * torch.where(
        #     dkdV < 0.0, dkdV**2, torch.zeros_like(dkdV))
        
        try:
            dkdV = grad(k_V, V)
            self.k_loss += self.dkdV_weight * torch.where(
                dkdV < 0.0, dkdV**2, torch.zeros_like(dkdV))
        except:
            pass

        return torch.mean((R / scale) ** 2 + self.k_loss)
    

    def loss(self):
        t_rand = torch.rand(
            self.num_samples,
            1,
            device=DEVICE,
            dtype=DTYPE,
            requires_grad=True,
        )

        t = t_rand *(self.t_max - self.t_min) + self.t_min

        data = self.data_weight * self.gls_data_loss()
        ode = self.ode_weight * self.ode_loss(t)

        self.data_loss_val = data
        self.ode_loss_val = ode

        return data + ode
    
# =========================
# 训练
# =========================
model = HIV_BINN().to(DEVICE)

optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
loss_history = []

for epoch in range(iters):
    optimizer.zero_grad()

    loss = model.loss()
    loss.backward()

    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)
    optimizer.step()

    loss_history.append([
        epoch,
        loss.item(),
        model.data_loss_val.item(),
        model.ode_loss_val.item(),
    ])

    if epoch % 100 == 0:
        print(
            f"epoch={epoch:05d}, "
            f"loss={loss.item():.4e}, "
            f"data={model.data_loss_val.item():.4e}, "
            f"ode={model.ode_loss_val.item():.4e}"
        )


# LBFGS
lbfgs = torch.optim.LBFGS(
    model.parameters(),
    lr=0.3,
    max_iter=1000,
    history_size=50,
    line_search_fn="strong_wolfe",
)


def closure():
    lbfgs.zero_grad()
    loss = model.loss()
    loss.backward()
    return loss


lbfgs.step(closure)


# =========================
# 保存结果
# =========================
with torch.no_grad():
    x_plot = torch.linspace(0, 1, 500, device=DEVICE, dtype=DTYPE).view(-1, 1)
    t_plot = x_plot * t_scale + t_min

    # t_plot = torch.linspace(0, 49, 500, device=DEVICE, dtype=DTYPE).view(-1, 1)
    # t_plot = x_plot * t_scale + t_min

    S = model.states(x_plot)

    T_hat = S[:, 0:1]
    I_hat = S[:, 1:2]
    V_hat = S[:, 2:3]
    A_hat = S[:, 3:4]
    A2_hat = S[:, 4:5]

    
    k1 = model.scalar_params()["k1"]
    k2 = model.scalar_params()["k2"]
    p = model.scalar_params()["p"]
    w = model.scalar_params()["w"]
    alpha0 = model.scalar_params()["alpha0"]

    I0 = c * V0 / p
    
    V2 = k1 * V1 / k2
    beta0 = 1.5 * I0 / T0 / V0
    lamda = d * T0 + beta0 * T0 * V0
    delta = 1.5 / (I0 ** (w - 1))
    

    beta_A_hat = beta0 / (1 + alpha0 * A_hat)
    k_hat = model.k_fun(torch.log10(V_hat))

    result_df = pd.DataFrame({
        "time": t_plot.cpu().numpy().ravel(),
        "T_hat": T_hat.cpu().numpy().ravel(),
        "I_hat": I_hat.cpu().numpy().ravel(),
        "V_hat": V_hat.cpu().numpy().ravel(),
        "A_hat": A_hat.cpu().numpy().ravel(),
        "A2_hat": A2_hat.cpu().numpy().ravel(),
        "beta_A_hat": beta_A_hat.cpu().numpy().ravel(),
        "k_V_hat": k_hat.cpu().numpy().ravel(),
    })

    param_df = pd.DataFrame([
        {
            "parameter": name,
            "estimate": value.item(),
            "lower": BOUNDS[name][0],
            "upper": BOUNDS[name][1],
        }
        for name, value in model.scalar_params().items()
    ])

    loss_df = pd.DataFrame(
        loss_history,
        columns=["epoch", "loss", "data_loss", "ode_loss"],
    )

    result_df.to_excel(os.path.join(OUT_DIR, "patient20_binn_states_and_functions.xlsx"), index=False)
    param_df.to_excel(os.path.join(OUT_DIR, "patient20_binn_parameters.xlsx"), index=False)
    loss_df.to_excel(os.path.join(OUT_DIR, "patient20_loss_history.xlsx"), index=False)

    torch.save(model.state_dict(), os.path.join(OUT_DIR, "patient20_binn_model.pt"))

# =========================
# 绘图
# =========================
plt.figure(figsize=(10, 4))

plt.subplot(1, 2, 1)
plt.plot(result_df["time"], result_df["V_hat"], label="BINN V(t)", color="tab:blue")
plt.scatter(
    time[mask_V].detach().cpu().numpy(),
    obs_V[mask_V].detach().cpu().numpy(),
    color="black",
    s=35,
    label="Observed HIVDNA = V",
)
plt.yscale("log")
plt.xlabel("time")
plt.ylabel("V")
plt.title("Fit of V(t)")
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(result_df["time"], result_df["A_hat"], label="BINN A(t)", color="tab:green")
plt.scatter(
    time[mask_A].detach().cpu().numpy(),
    obs_A[mask_A].detach().cpu().numpy(),
    color="black",
    s=35,
    label="Observed bNAbs = A",
)
# plt.yscale("log")
plt.xlabel("time")
plt.ylabel("A")
plt.title("Fit of A(t)")
plt.legend()

plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "fit_V_A.png"), dpi=300)
plt.close()


plt.figure(figsize=(10, 4))
plt.subplot(1, 2, 1)
plt.plot(result_df["A_hat"], result_df["beta_A_hat"], color="tab:red")
plt.xlabel("A")
plt.ylabel("beta(A)")
plt.title("Learned beta(A)")

plt.subplot(1, 2, 2)
plt.plot(np.log10(result_df["V_hat"]), result_df["k_V_hat"], color="tab:purple")
plt.xlabel("V")
plt.ylabel("k(V)")
plt.title("Learned k(V)")

plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "k_V_curves.png"), dpi=300)
plt.close()


plt.figure(figsize=(7, 4))
plt.plot(loss_df["epoch"], loss_df["loss"], label="total")
plt.plot(loss_df["epoch"], loss_df["data_loss"], label="data")
plt.plot(loss_df["epoch"], loss_df["ode_loss"], label="ode")
plt.xlabel("epoch")
plt.ylabel("loss")
plt.title("Training Loss")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "loss_history.png"), dpi=300)
plt.close()

print("\nSaved all results to:")
print(OUT_DIR)
