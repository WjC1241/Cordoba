import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
import numpy as np
import rk4 as rk
import random

def Read_Two_Column_File(file_name):
    with open(file_name, 'r') as data:
        x = []
        y = []
        for line in data:
            p = line.split()
            x.append(float(p[0]))
            y.append(float(p[1]))

    return x, y

x, y = Read_Two_Column_File("Izhikevich/Spikes1000.dat") 


def intSpike(m, f, x0, a, b, k, p, u, c, d):
    """
    Integra numéricamente la ODE

        dx/dt = f(x,t)

    sobre el intervalo t:[a,b] usando k pasos de integración y el método m, bajo condicion inicial x(a)=x0.
    No es necesario que a<b.

    Argumentos de entrada:

        m = metodo de integracion (ej. euler, rk2, etc.)
        f : R^n -> R^n
        x0 = condicion inicial : R
        a = tiempo inicial : R
        b = tiempo final : R
        k = num. pasos de integracion : N
        p = parametros : R^q

    Retorna:

        t : R^{k+1} , t_j = a+j*dt para j=0,1,...,k
        x : R^{k+1,n} , x_ij = x_i(t_j) para i=0,1,...,n-1 y j=0,1,...,k

    donde a+k*dt = b.
    """
    assert k > 0
    n = len(x0)
    dt = (b - a) / k
    x = np.zeros((n, k + 1))
    t = np.zeros(k + 1)
    x[:, 0] = x0
    t[0] = a
    l = 0
    for j in range(k):
        t[j + 1] = t[j] + dt
        x[:, j + 1] = m(f, x[:, j], t[j], dt, p)
        if x[0, j + 1] >= u:
            x[0, j + 1] = c
            x[1, j + 1] = x[1, j + 1] + d
            l = l + 1
    return t, x

def ic(t):
    if t < 50.0:
        return 0.0
    return 10.0


def fp(x, t, p):
    '''
    x[0] = v
    x[1] = u
    p[0] = a
    p[1] = b
    '''
    return np.array([
        0.04*x[0]*x[0] + 5.0*x[0] + 140.0 - x[1] + ic(t) *np.random.random_sample() ,
         p[0]*( p[1]*x[0] - x[1] )
        ])

# Constant values.
a = 0.02
b = 0.19
c = -65. #mV
d = 2.#*np.random.random_sample()
#i = 10.

# Intervals [ms]
anfang = 0.
ende = 1000.
dt = 0.1 #ms
k = int((ende - anfang) / dt)

# Evolution 
vum = -45.0 #mV
v0 = -70.9 #mV
u0 = b*v0

# 1 Regular Spiking (RS)

p1 = np.array([ a, b])
x01 = np.array([v0, u0])

c1 = -65 #mV
d1 = 8

t1, x1 = intSpike(rk.rk4, fp, x01, anfang, ende, k, p1, vum, c1, d1)




fig,axes = plt.subplots(2,1, gridspec_kw = {'height_ratios':[3, 1]})
#plt.subplots_adjust(wspace=0, hspace=0)
fig.set_size_inches(6,9)

ar = 0
axes[ar].scatter(x, y, s = 1, color='darkblue')
axes[ar].plot(x,800.0*np.ones(len(x)),color='darkred',linestyle='-')
axes[ar].set_ylabel('Número de neuronas')
axes[ar].text(750, 50, 'Excitatorias', style='italic',
        bbox={'facecolor': 'white', 'alpha': 0.9, 'pad': 5})
axes[ar].text(750, 850, 'Inhibitorias', style='italic',
        bbox={'facecolor': 'white', 'alpha': 0.9, 'pad': 5})
axes[ar].tick_params(axis='x', which='both', bottom=False, top=False, labelbottom=False)
ar = 1
axes[ar].plot(t1, x1[0,:], color = 'darkblue', linestyle = '-')
#axes[ar].set_ylim([-80, -20])
#axes[ar].set_yticks(np.arange(-80, -30, step=30))
axes[ar].set_ylabel('V(t) [mV]')
axes[ar].set_xlabel('t [ms]')

plt.subplots_adjust(left=0.1,
                    bottom=0.1, 
                    right=0.9, 
                    top=0.9, 
                    wspace=0.2, 
                    hspace=0)
plt.show()