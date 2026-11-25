#import random
import torch as tc
import numpy as np
import qutip as qt
import pandas as pd
#import function as my
import random
from scipy.interpolate import CubicSpline
#from tqdm import tqdm
import torch.nn as nn


device = tc.device('cuda' if tc.cuda.is_available() else 'cpu')
print(f"Executando no dispositivo: {device}")

if device.type == 'cpu':
  num_threads = 10
  tc.set_num_threads(num_threads)
  tc.set_num_interop_threads(num_threads)
  print(f"Threads set to: {tc.get_num_threads()}")


def data_qubit(Js,dissipation,tlist,O_op,H_op,fields_array,psi0,device, sigma = 0.0):
    H = []
    for i in range(len(H_op)):
        H.append([0.5 * H_op[i], fields_array[i, :]])
    # for i in range(len(fields_array),len(O_op)):
    #     H.append(0.5 *Js[i-len(fields_array)]*O_op[i])        

    # Hamiltonian Lindbladian
    c_ops = [np.sqrt(dissipation[0])*qt.tensor(qt.sigmam(), qt.qeye(2)),
             np.sqrt(dissipation[1])*qt.tensor(qt.sigmaz(), qt.qeye(2)),
             np.sqrt(dissipation[2])*qt.tensor(qt.qeye(2) , qt.sigmam()),
             np.sqrt(dissipation[3])*qt.tensor(qt.qeye(2) , qt.sigmaz())]
    # Solução da equação de Schrödinger
    options = {"nsteps": 100000, "atol": 1e-14, "rtol": 1e-14}
    result  = qt.mesolve(H, psi0, tlist, c_ops=c_ops, e_ops=O_op,options=options)
    arrres = np.array(result.expect)
    arrres += np.random.normal(0, sigma, arrres.shape)
    expect  = tc.tensor( arrres,device = device).transpose(0, 1)
    return expect



def calcular_residuos_edo_15obs_full_time_dep(y_slice, dX_dt_slice, parametro, j_fields):
    IX, IY, IZ, XI, YI, ZI, XX, XY, XZ, YX, YY, YZ, ZX, ZY, ZZ = [y_slice[:, i:i+1] for i in range(15)]
    dIX, dIY, dIZ, dXI, dYI, dZI, dXX, dXY, dXZ, dYX, dYY, dYZ, dZX, dZY, dZZ = [dX_dt_slice[:, i:i+1] for i in range(15)]
    
    gamma1, gamma2, gamma3, gamma4 = parametro
    (J_IX, J_IY, J_IZ, 
     J_XI, J_YI, J_ZI, 
     J_XX, J_XY, J_XZ, 
     J_YX, J_YY, J_YZ, 
     J_ZX, J_ZY, J_ZZ) = j_fields

    loss_block = 0.0

    # Qubit 2 (Monobody Qubit 2)
    loss_block += (dIX - ( +IX*(-0.5*gamma3 - 2.0*gamma4) +IY*(-1.0*J_IZ) +IZ*(1.0*J_IY) +(-1.0*J_XZ)*XY +(1.0*J_XY)*XZ +(-1.0*J_YZ)*YY +(1.0*J_YY)*YZ +(-1.0*J_ZZ)*ZY +(1.0*J_ZY)*ZZ))**2
    loss_block += (dIY - ( +IX*(1.0*J_IZ) +IY*(-0.5*gamma3 - 2.0*gamma4) +IZ*(-1.0*J_IX) +(1.0*J_XZ)*XX +(-1.0*J_XX)*XZ +(1.0*J_YZ)*YX +(-1.0*J_YX)*YZ +(1.0*J_ZZ)*ZX +(-1.0*J_ZX)*ZZ))**2
    loss_block += (dIZ - ( +1.0*(-1.0*gamma3) +IX*(-1.0*J_IY) +IY*(1.0*J_IX) +IZ*(-1.0*gamma3) +(-1.0*J_XY)*XX +(1.0*J_XX)*XY +(-1.0*J_YY)*YX +(1.0*J_YX)*YY +(-1.0*J_ZY)*ZX +(1.0*J_ZX)*ZY))**2

    # Qubit 1 (Monobody Qubit 1)
    loss_block += (dXI - ( +XI*(-0.5*gamma1 - 2.0*gamma2) +(-1.0*J_ZI)*YI +(-1.0*J_ZX)*YX +(-1.0*J_ZY)*YY +(-1.0*J_ZZ)*YZ +(1.0*J_YI)*ZI +(1.0*J_YX)*ZX +(1.0*J_YY)*ZY +(1.0*J_YZ)*ZZ))**2
    loss_block += (dXX - ( +IY*(-1.0*J_XZ) +IZ*(1.0*J_XY) +XX*(-0.5*gamma1 - 2.0*gamma2 - 0.5*gamma3 - 2.0*gamma4) +(-1.0*J_IZ)*XY +(1.0*J_IY)*XZ +(-1.0*J_ZX)*YI +(-1.0*J_ZI)*YX +(1.0*J_YX)*ZI +(1.0*J_YI)*ZX))**2
    loss_block += (dXY  - ( +IX*(1.0*J_XZ) +IZ*(-1.0*J_XX) +(1.0*J_IZ)*XX +XY*(-0.5*gamma1 - 2.0*gamma2 - 0.5*gamma3 - 2.0*gamma4) +(-1.0*J_IX)*XZ +(-1.0*J_ZY)*YI +(-1.0*J_ZI)*YY +(1.0*J_YY)*ZI +(1.0*J_YI)*ZY))**2

    # Correlações
    loss_block += (dXZ - ( +IX*(-1.0*J_XY) +IY*(1.0*J_XX) +XI*(-1.0*gamma3) +(-1.0*J_IY)*XX +(1.0*J_IX)*XY +XZ*(-0.5*gamma1 - 2.0*gamma2 - 1.0*gamma3) +(-1.0*J_ZZ)*YI +(-1.0*J_ZI)*YZ +(1.0*J_YZ)*ZI +(1.0*J_YI)*ZZ))**2
    loss_block += (dYI - ( +(1.0*J_ZI)*XI +(1.0*J_ZX)*XX +(1.0*J_ZY)*XY +(1.0*J_ZZ)*XZ +YI*(-0.5*gamma1 - 2.0*gamma2) +(-1.0*J_XI)*ZI +(-1.0*J_XX)*ZX +(-1.0*J_XY)*ZY +(-1.0*J_XZ)*ZZ))**2
    loss_block += (dYX - ( +IY*(-1.0*J_YZ) +IZ*(1.0*J_YY) +(1.0*J_ZX)*XI +(1.0*J_ZI)*XX +YX*(-0.5*gamma1 - 2.0*gamma2 - 0.5*gamma3 - 2.0*gamma4) +(-1.0*J_IZ)*YY +(1.0*J_IY)*YZ +(-1.0*J_XX)*ZI +(-1.0*J_XI)*ZX))**2

    loss_block += (dYY - ( +IX*(1.0*J_YZ) +IZ*(-1.0*J_YX) +(1.0*J_ZY)*XI +(1.0*J_ZI)*XY +(1.0*J_IZ)*YX +YY*(-0.5*gamma1 - 2.0*gamma2 - 0.5*gamma3 - 2.0*gamma4) +(-1.0*J_IX)*YZ +(-1.0*J_XY)*ZI +(-1.0*J_XI)*ZY))**2
    loss_block += (dYZ - ( +IX*(-1.0*J_YY) +IY*(1.0*J_YX) +(1.0*J_ZZ)*XI +(1.0*J_ZI)*XZ +YI*(-1.0*gamma3) +(-1.0*J_IY)*YX +(1.0*J_IX)*YY +YZ*(-0.5*gamma1 - 2.0*gamma2 - 1.0*gamma3) +(-1.0*J_XZ)*ZI +(-1.0*J_XI)*ZZ))**2
    loss_block += (dZI - ( +1.0*(-1.0*gamma1) +(-1.0*J_YI)*XI +(-1.0*J_YX)*XX +(-1.0*J_YY)*XY +(-1.0*J_YZ)*XZ +(1.0*J_XI)*YI +(1.0*J_XX)*YX +(1.0*J_XY)*YY +(1.0*J_XZ)*YZ +ZI*(-1.0*gamma1)))**2

    loss_block += (dZX  - ( +IX*(-1.0*gamma1) +IY*(-1.0*J_ZZ) +IZ*(1.0*J_ZY) +(-1.0*J_YX)*XI +(-1.0*J_YI)*XX +(1.0*J_XX)*YI +(1.0*J_XI)*YX +ZX*(-1.0*gamma1 - 0.5*gamma3 - 2.0*gamma4) +(-1.0*J_IZ)*ZY +(1.0*J_IY)*ZZ))**2
    loss_block += (dZY- ( +IX*(1.0*J_ZZ) +IY*(-1.0*gamma1) +IZ*(-1.0*J_ZX) +(-1.0*J_YY)*XI +(-1.0*J_YI)*XY +(1.0*J_XY)*YI +(1.0*J_XI)*YY +(1.0*J_IZ)*ZX +ZY*(-1.0*gamma1 - 0.5*gamma3 - 2.0*gamma4) +(-1.0*J_IX)*ZZ))**2
    loss_block += (dZZ - ( +IX*(-1.0*J_ZY) +IY*(1.0*J_ZX) +IZ*(-1.0*gamma1) +(-1.0*J_YZ)*XI +(-1.0*J_YI)*XZ +(1.0*J_XZ)*YI +(1.0*J_XI)*YZ +ZI*(-1.0*gamma3) +(-1.0*J_IY)*ZX +(1.0*J_IX)*ZY +ZZ*(-1.0*gamma1 - 1.0*gamma3)))**2

    return loss_block



class FourierFeatures(nn.Module):
    def __init__(self, n_freq=16, f_max=3.0, trainable=False):
        super().__init__()
        # Frequências baixas e igualmente espaçadas (de 0.1*f_max até f_max)
        freqs = tc.linspace(0.1 * f_max, f_max, n_freq).unsqueeze(1) # Shape: (n_freq, 1)
        # Fixar trainable=False para impedir que o otimizador crie frequências espúrias
        self.B = nn.Parameter(freqs, requires_grad=trainable)

    def forward(self, t):
        if t.dim() == 1:
            t = t[:, None]
        # t: (N, 1), B: (n_freq, 1) -> x: (N, n_freq)
        x = t @ self.B.T
        return tc.cat([tc.sin(x), tc.cos(x)], dim=-1)
class Rede(nn.Module):
    def __init__(self, neuronio, activation, input_=1, output_=1,
                 creat_p=False, N_of_paramater=1, dropout_prob=0.0,
                 use_fourier=False, n_freq=32, f_max=10.0):
        super().__init__()

        self.neuronio = neuronio
        self.output = output_
        self.creat_p = creat_p
        self.N_of_paramater = N_of_paramater
        self.dropout_prob = dropout_prob
        self.use_fourier = use_fourier

        if use_fourier:
            # CHAMADA CORRIGIDA AQUI:
            self.ff = FourierFeatures(n_freq=n_freq, f_max=f_max, trainable=False)
            first_in = 2 * n_freq
        else:
            self.ff = None
            first_in = input_

        self.hidden_layers = nn.ModuleList([nn.Linear(first_in, neuronio[0])])
        self.hidden_layers.extend(
            [nn.Linear(neuronio[_], neuronio[_+1]) for _ in range(len(neuronio)-1)]
        )
        self.output_layer = nn.Linear(neuronio[-1], output_)

        self.activation_ = activation
        self.dropouts = nn.ModuleList([nn.Dropout(dropout_prob) for _ in range(len(neuronio))])

        if creat_p:
            self.parametro = nn.Parameter(tc.rand(N_of_paramater))

    def forward(self, x):
        if self.ff is not None:
            x = self.ff(x)

        for layer, activation, dropout in zip(self.hidden_layers, self.activation_, self.dropouts):
            x = activation(layer(x))
            x = dropout(x)

        x = self.output_layer(x)
        return x        
    
class SIN(tc.nn.Module):
    def __init__(self):
        super(SIN, self).__init__()
    def forward(self, x):
        return tc.sin(x)



def generate_random_fields(num_qubits=2, num_terms=3, seed=None):
    """
    Gera funções de campo para múltiplos qubits com amplitudes, frequências
    e fases sorteadas aleatoriamente.
    """
    if seed is not None:
        np.random.seed(seed)
        
    num_fields = 2**(2*num_qubits)-1
    
    # Sorteio aleatório dos parâmetros para os num_fields campos
    amplitudes = np.random.uniform(-2.0*np.pi, 2.0*np.pi, size=(num_fields, num_terms))
    frequencies = np.random.uniform(0.5, 6.0, size=(num_fields, num_terms))
    phases = np.random.uniform(0.0, 2 * np.pi, size=(num_fields, num_terms))
    funcs = [np.sin, np.cos]  # Alternância de funções trigonométricas

    def fields(t):
        t_arr = np.atleast_1d(t)
        field_values = np.zeros((num_fields, len(t_arr)))
        
        for idx in range(num_fields):
            field_sum = np.zeros(len(t_arr))
            for term in range(num_terms):
                # Seleciona sin ou cos de forma cíclica
                func = funcs[term % len(funcs)]
                amp = amplitudes[idx, term]
                freq = frequencies[idx, term]
                phase = phases[idx, term]
                
                field_sum += amp * func(freq * t_arr + phase)
            
            field_values[idx, :] = field_sum #*np.sin(2*np.pi*t)
            
        # Se a entrada foi um escalar, retorna array (6,) em vez de (6, 1)
        return field_values.squeeze()

    return fields

# Exemplo de uso:
fields_2qubits = generate_random_fields(num_qubits=2, num_terms=3, seed=22)

SWEEP = "Sig"# Put "Nt" or "Sig" to sweep over the number of collocation points or the standard deviation of the dataset

if (SWEEP == "Sig"):
    params_list = np.linspace(0.0, 0.2, 20)# Standard deviation of the Gaussian error for the observables
    Nt = 200
else:
    params_list = np.arange(50, 610, 20)
    sig = 0.025

init_guess_gammas = -5.*np.ones(4)
# Exemplo avaliando no tempo t = 0 ou em um array de tempos:
tfinal = 2.0
noise = True

NUM_OBSERVAVEIS = 15  
NUM_CAMPOS = 15  

ls_avr_fields = np.zeros(len(params_list), dtype=float)
ls_avr_gammas = np.zeros(len(params_list), dtype=float)

SEED = 14
np.random.seed(SEED)
tc.manual_seed(SEED) 
random.seed(SEED)


# Operadores de Pauli para cada qubit (15 Observáveis)
IX, IY, IZ = qt.tensor(qt.qeye(2), qt.sigmax()), qt.tensor(qt.qeye(2), qt.sigmay()), qt.tensor(qt.qeye(2), qt.sigmaz())
XI, YI, ZI = qt.tensor(qt.sigmax(), qt.qeye(2)), qt.tensor(qt.sigmay(), qt.qeye(2)), qt.tensor(qt.sigmaz(), qt.qeye(2))
XX, XY, XZ = qt.tensor(qt.sigmax(), qt.sigmax()), qt.tensor(qt.sigmax(), qt.sigmay()), qt.tensor(qt.sigmax(), qt.sigmaz())
YX, YY, YZ = qt.tensor(qt.sigmay(), qt.sigmax()), qt.tensor(qt.sigmay(), qt.sigmay()), qt.tensor(qt.sigmay(), qt.sigmaz())
ZX, ZY, ZZ = qt.tensor(qt.sigmaz(), qt.sigmax()), qt.tensor(qt.sigmaz(), qt.sigmay()), qt.tensor(qt.sigmaz(), qt.sigmaz())

O_op = [IX, IY, IZ, 
        XI, YI, ZI, 
        XX, XY, XZ, 
        YX, YY, YZ, 
        ZX, ZY, ZZ ]


H_op = [IX, IY, IZ, 
        XI, YI, ZI, 
        XX, XY, XZ, 
        YX, YY, YZ, 
        ZX, ZY, ZZ ]


Js = [2*np.pi*random.uniform(-1, 1) for _ in range(9)]
dissipation = [random.uniform(0, 1) for _ in range(4)]

# Base dos estados de 1 qubit: |0>, |1>, |+>, |->, |+i>, |-i>
q0 = qt.basis(2, 0)
q1 = qt.basis(2, 1)
qx_plus = (q0 + q1).unit()
qx_minus = (q0 - q1).unit()
qy_plus = (q0 + 1j * q1).unit()
qy_minus = (q0 - 1j * q1).unit()

# Conjunto de 16 Estados Iniciais (Produtos de Pauli + Estados Emaranhados de Bell)
psi_iniciais = [
    # Produtos da base computacional / superposições
    qt.tensor(q0, q0),            # |00>
    qt.tensor(q0, q1),            # |01>
    qt.tensor(q1, q0),            # |10>
    qt.tensor(q1, q1),            # |11>
    qt.tensor(qx_plus, q0),       # |+0>
    qt.tensor(qx_plus, q1),       # |+1>
    qt.tensor(qx_plus, qx_plus),  # |++>
    qt.tensor(qx_minus, qx_minus), #,# |-- >
    qt.tensor(qy_plus, q0),       # |+i, 0>
    qt.tensor(qy_plus, qy_plus),  # |+i, +i>
    qt.tensor(qy_minus, qy_minus),# |-i, -i>
    qt.tensor(qx_plus, qy_plus)  # |+, +i>
    
    # # Estados de Bell Emaranhados (Essenciais para termos de acoplamento J_ij)
    # (qt.tensor(q0, q0) + qt.tensor(q1, q1)).unit(), # |Phi+>
    # (qt.tensor(q0, q0) - qt.tensor(q1, q1)).unit(), # |Phi->
    # (qt.tensor(q0, q1) + qt.tensor(q1, q0)).unit(), # |Psi+>
    # (qt.tensor(q0, q1) - qt.tensor(q1, q0)).unit()  # |Psi->
]
for k, var in enumerate(params_list):
    if (SWEEP == "Nt"):
        N = var#Number of collocation points
    else:
        sig = var
        N = Nt

    tlist = np.linspace(0.0, tfinal, N)

    fields_array = fields_2qubits(tlist)  # Formato da saída: (6, 400)
    # Simulação e Armazenamento dos Resultados
    lista_valor_esperado_data = []

    for idx,psi0 in enumerate(psi_iniciais):
        val_data = data_qubit(Js, dissipation, tlist, O_op, H_op, fields_array, psi0, device, sig)
        lista_valor_esperado_data.append(val_data)

        
    dados_esperados = [d.to(device) for d in lista_valor_esperado_data] 
    NUM_ESTADOS = len(dados_esperados)             # 4 estados
    IDX_DIVISAO_CAMPOS = NUM_ESTADOS * NUM_OBSERVAVEIS  # Índice 16 (0 a 15 são observáveis)

    # Rede 1: Aprende as trajetórias dos observáveis
    Rede_Estados = Rede(
        neuronio=[128, 128, 128],
        input_=1,
        output_=NUM_ESTADOS * NUM_OBSERVAVEIS,
        activation=[SIN()]*3,
        creat_p=True,
        N_of_paramater=0,
        use_fourier=True,
        n_freq=16,
        f_max=6.0
    ).to(device)

    time =  tc.linspace(
            0,
            tfinal,
            N,
            dtype   = tc.float32,
            requires_grad = True).reshape((-1, 1))
    time = time.to(device)


    # Rede 2: Aprende apenas os 4 campos de controle
    Rede_Campos = Rede(
        neuronio=[128, 128, 128],
        input_=1,
        output_=NUM_CAMPOS,
        activation=[SIN()]*3,
        creat_p=False,    
        use_fourier=True,
        n_freq=32,
        f_max=3.0
    ).to(device)


    # ==============================================================================
    # ESTÁGIO 1 & 2: Derivadas Analíticas Ultra-Suaves via Splines Cúbicas ou outra rede neural se os dados tem ruido.
    # ==============================================================================

    if noise:
        
        opt_observables = tc.optim.Adam(Rede_Estados.parameters(), lr=1e-3)
        scheduler_obs = tc.optim.lr_scheduler.ReduceLROnPlateau(opt_observables, mode='min', factor=0.5, patience=500)

        best_val_loss = float("inf")
        best_state = None
        early_stop_patience = 500
        epochs_without_improvement = 0
        min_delta = 1e-8

        #Split into training and validation sets to avoid overfitting noisy data
        n_val = int(N * 0.3)
        n_train = N - n_val

        idx = np.arange(N)
        np.random.shuffle(idx)# This function shuffles the indices of the data points.

        idx_train = tc.as_tensor(idx[:n_train], dtype=tc.long, device=device)
        idx_val   = tc.as_tensor(idx[n_train:], dtype=tc.long, device=device)

        times_train = time[idx_train]
        times_val   = time[idx_val]

        times_train = times_train.detach()
        times_val = times_val.detach()

        LOSS_TRAIN = []
        LOSS_VAL = []

        #opt_ids = {id(p) for g in opt_observables.param_groups for p in g["params"]}
        #model_ids = {id(p) for p in Rede_Estados.parameters()}

        #print(len(opt_ids), len(model_ids), opt_ids == model_ids)
        #print(opt_observables.param_groups[0]["lr"])

        #common = opt_ids & model_ids
        #print("shared:", len(common))

        #for name, p in Rede_Estados.named_parameters():
        #    print(name, tuple(p.shape), id(p) in opt_ids)

        #opt_ids = {id(p) for g in opt_observables.param_groups for p in g["params"]}

        #for name, obj in list(globals().items()):
        #    if isinstance(obj, nn.Module):
        #        ids = {id(p) for p in obj.parameters()}
        #        print(name, len(ids), len(ids & opt_ids))

        for epoca in range(500):
            Rede_Estados.train()
            opt_observables.zero_grad()
            y_pred = Rede_Estados(times_train)
            loss_estados = 0.0

            for estado_idx in range(NUM_ESTADOS):
                idx_start = estado_idx * NUM_OBSERVAVEIS
                idx_end = idx_start + NUM_OBSERVAVEIS

                y_cond = dados_esperados[estado_idx][idx_train]
                y_pred_cond = y_pred[:, idx_start:idx_end]

                loss_estados += ((y_pred_cond - y_cond) ** 2).mean()

            loss_estados /= NUM_ESTADOS
            LOSS_TRAIN.append(loss_estados.item())
            loss_estados.backward()

            #grads = [
            #    p.grad.detach().flatten()
            #    for p in Rede_Estados.parameters()
            #    if p.grad is not None
            #]

            #grad_norm = tc.cat(grads).norm(p=2) if grads else tc.tensor(0.0)
            #print(grad_norm.item())

            #params_before = [
            #    p.detach().clone()
            #    for p in Rede_Estados.parameters()
            #]

            opt_observables.step()

            #max_update = max(
            #    (p.detach() - p0).abs().max().item()
            #    for p, p0 in zip(Rede_Estados.parameters(), params_before)
            #    if p.numel() > 0
            #)

            #print("loss:", loss_estados.item(), "max update:", max_update)

            Rede_Estados.eval()

            #Early stopping using validation loss.
            with tc.no_grad():
                y_val_pred = Rede_Estados(times_val)
                loss_val = 0.0

                for estado_idx in range(NUM_ESTADOS):
                    idx_start = estado_idx * NUM_OBSERVAVEIS
                    idx_end = idx_start + NUM_OBSERVAVEIS

                    y_val_cond = dados_esperados[estado_idx][idx_val]
                    y_val_pred_cond = y_val_pred[:, idx_start:idx_end]

                    loss_val += ((y_val_pred_cond - y_val_cond) ** 2).mean()

                loss_val /= NUM_ESTADOS

            val_value = loss_val.item()
            LOSS_VAL.append(val_value)

            if val_value < best_val_loss - min_delta:
                best_val_loss = val_value
                best_state = {
                    key: value.detach().cpu().clone()
                    for key, value in Rede_Estados.state_dict().items()
                }
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1

            if epochs_without_improvement >= early_stop_patience:
                print(f"Early stopping at epoch {epoca}; best validation loss = {best_val_loss:.3e}")
                break
            scheduler_obs.step(loss_val)
            #scheduler_obs.step(loss_estados)


        Rede_Estados.load_state_dict(best_state)
        Rede_Estados.train()

        time_grad = time.detach().clone().requires_grad_(True)
        y_fixo = Rede_Estados(time_grad)

        dX_dt_fixo = tc.cat([
            tc.autograd.grad(
                outputs=y_fixo[:, j],
                inputs=time_grad,
                grad_outputs=tc.ones_like(y_fixo[:, j]),
                create_graph=False,
                retain_graph=True
            )[0]
            for j in range(y_fixo.shape[1])
        ], dim=1)
        y_fixo_np = y_fixo.detach().cpu().numpy()
        dX_dt_fixo_np = dX_dt_fixo.detach().cpu().numpy()

    else:
        
        t_np = time.squeeze().detach().cpu().numpy()
        y_spline_list = []
        dY_dt_spline_list = []

        for s in range(NUM_ESTADOS):
            # Dados do QuTiP para o estado s
            y_real_np = dados_esperados[s].cpu().numpy() # Shape: (N, 15)
            
            # Ajusta Spline Cúbica ponto a ponto
            cs = CubicSpline(t_np, y_real_np, axis=0)
            
            # Avalia a spline e sua derivada analítica exata (nu=1)
            y_smooth = cs(t_np)
            dy_dt_smooth = cs(t_np, nu=1)
            
            y_spline_list.append(tc.tensor(y_smooth, dtype=tc.float32, device=device))
            dY_dt_spline_list.append(tc.tensor(dy_dt_smooth, dtype=tc.float32, device=device))

        y_fixo = tc.cat(y_spline_list, dim=1)        # Shape: (N, 240)
        dX_dt_fixo = tc.cat(dY_dt_spline_list, dim=1) # Shape: (N, 240)


    y_fixo = y_fixo.detach()
    time = time.detach()

    # ==============================================================================
    # ESTÁGIO 3: Otimizar APENAS a Rede_Campos com Derivadas da Spline ou da rede neural, mantendo os parâmetros de dissipação fixos.
    # ==============================================================================
    opt_campos = tc.optim.Adam(Rede_Campos.parameters(), lr=1e-3)
    scheduler_cam = tc.optim.lr_scheduler.ReduceLROnPlateau(opt_campos, mode='min', factor=0.5, patience=200)

    param_qutip = tc.tensor([0.0, 0.0, 0.0, 0.0], device=device) # Gammas fixos em 0

    #for n, t in [("y_fixo", y_fixo), ("dX_dt_fixo", dX_dt_fixo), ("time", time), ("param_qutip", param_qutip)]:
    #    print(n, t.requires_grad, t.grad_fn)

    for epoca in range(1500):
        opt_campos.zero_grad()
        
        # Rede de campos prevê J(t)
        z = Rede_Campos(time)
        j_fields = [z[:, i:i+1] for i in range(NUM_CAMPOS)]

        loss_edo = 0.0
        for estado_idx in range(NUM_ESTADOS):
            idx_start = estado_idx * NUM_OBSERVAVEIS
            idx_end = idx_start + NUM_OBSERVAVEIS

            # Usa os estados e derivadas SUAVES da Spline
            y_cond = y_fixo[:, idx_start:idx_end]
            dX_dt_cond = dX_dt_fixo[:, idx_start:idx_end]

            residuos = calcular_residuos_edo_15obs_full_time_dep(y_cond, dX_dt_cond, param_qutip, j_fields)
            loss_edo += residuos.mean()

        loss_edo /= NUM_ESTADOS

        loss_endpts = ((tc.from_numpy(fields_array[:, 0]) - z[0, :])**2).mean() + ((tc.from_numpy(fields_array[:, -1]) - z[-1, :])**2).mean()
        loss_total = loss_edo + 0.5*loss_endpts

        loss_total.backward()
        opt_campos.step()
        scheduler_cam.step(loss_total)


    # ==============================================================================
    # FASE 3A: Otimizar APENAS os Gammas (Rede_Campos CONGELADA)
    # ==============================================================================
    # param_gamma = -5.0 resulta em softplus(-5.0) ~ 0.0067 (próximo de zero)
    param_gamma = tc.nn.Parameter(tc.tensor(init_guess_gammas, device=device))

    opt_gamma = tc.optim.Adam([param_gamma], lr=1e-2)


    for epoca in range(1000):
        opt_gamma.zero_grad()
        
        gammas_positivos = tc.nn.functional.softplus(param_gamma)
        
        # Avalia a Rede_Campos sem calcular gradientes para ela
        with tc.no_grad():
            z = Rede_Campos(time)
            j_fields = [z[:, i:i+1] for i in range(15)]

        loss_edo = 0.0
        for estado_idx in range(NUM_ESTADOS):
            idx_start = estado_idx * NUM_OBSERVAVEIS
            idx_end = idx_start + NUM_OBSERVAVEIS

            y_cond = y_fixo[:, idx_start:idx_end]
            dX_dt_cond = dX_dt_fixo[:, idx_start:idx_end]

            residuos = calcular_residuos_edo_15obs_full_time_dep(y_cond, dX_dt_cond, gammas_positivos, j_fields)
            loss_edo += residuos.mean()

        loss_edo /= NUM_ESTADOS
        
        # Perda Total com Regularização L1 nos Gammas
        loss_total = loss_edo
        
        loss_total.backward()
        opt_gamma.step()



    # ==============================================================================
    # FASE 3B: Refinamento Concomitante Fino (Campos + Gammas)
    # ==============================================================================
    opt_conjunto = tc.optim.Adam([
        {'params': Rede_Campos.parameters(), 'lr': 1e-4}, # LR reduzido para proteger os campos
        {'params': [param_gamma],            'lr': 1e-3}
    ])


    for epoca in range(3000):
        opt_conjunto.zero_grad()
        
        gammas_positivos = tc.nn.functional.softplus(param_gamma)
        z = Rede_Campos(time)
        j_fields = [z[:, i:i+1] for i in range(15)]

        loss_edo = 0.0
        for estado_idx in range(NUM_ESTADOS):
            idx_start = estado_idx * NUM_OBSERVAVEIS
            idx_end = idx_start + NUM_OBSERVAVEIS

            y_cond = y_fixo[:, idx_start:idx_end]
            dX_dt_cond = dX_dt_fixo[:, idx_start:idx_end]

            residuos = calcular_residuos_edo_15obs_full_time_dep(y_cond, dX_dt_cond, gammas_positivos, j_fields)
            loss_edo += residuos.mean()

        loss_edo /= NUM_ESTADOS

        loss_endpts = ((tc.from_numpy(fields_array[:, 0]) - z[0, :])**2).mean() + ((tc.from_numpy(fields_array[:, -1]) - z[-1, :])**2).mean()
        loss_osc = (((z[0:25,:] - z[1:26,:])/time[1])**2 + ((z[-25:,:] - z[-26:-1,:])/time[1])**2).mean()
        
        loss_total = loss_edo + 0.01*loss_endpts + 0.02*loss_osc#lambda_l1 * tc.sum(gammas_positivos)
        
        loss_total.backward()
        opt_conjunto.step()


    X_=Rede_Campos(time).cpu().detach().numpy()
    g_est = tc.nn.functional.softplus(param_gamma).detach().cpu().numpy()

    ls_avr_fields[k] = np.mean(np.abs(np.transpose(fields_array[0:16,:]) - X_))
    ls_avr_gammas[k] = np.mean(np.abs(dissipation - g_est))

merged = np.vstack((params_list, ls_avr_gammas, ls_avr_fields))    
df_from_numpy = pd.DataFrame(merged.T)

header = [SWEEP] + [f"MAE_Gams"] + [f"MAE_Fields"]

# Exporting the NumPy-based DataFrame
df_from_numpy.to_csv('../data/Two-qubit_sweep_sig.csv', index=False, header=header)