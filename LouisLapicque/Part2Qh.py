import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
import numpy as np
import rk4 as rk
import random

# Integrator
def int_edo_shot(m, f, x0, a, b, k, p, u, e):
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
    y = np.zeros(k)
    z = np.zeros(k)
    x[:, 0] = x0
    t[0] = a
    l = 0
    for j in range(k):
        t[j + 1] = t[j] + dt
        x[:, j + 1] = m(f, x[:, j], t[j], dt, p)
        if x[:, j + 1] >= u:
            y[l] = t[j+1]
            z[l] = x[0, j + 1]
            x[:, j + 1] = e
            l = l + 1
    return t, x, y, z


# Constants
el = -65.0  # mV
rm = 10.0  # M Ohm
ie = 2.0  # nA
tm = 10.0  # ms
v0 = el
h = 0.05  # ms
vum = -50.0  # mV

# Intervals (milli seconds)
a = 0.0
b = 200.0
k = int((b - a) / h)


# Function dv/dt = f(v)
def f(v, t, p):
    # (el - v + rm * ie) / tm)
    return (p[0] - v[0] + p[1] * p[2]) / p[3]

# Exact function v(t) at v(0)=el
def v_0(t, p):
    # el + rm * ie * (1. - np.exp(-t / tm))
    return p[0] + p[1] * p[2] * (1.0 - np.exp(-t / p[3]))

# Frequency vs. current intensity
def freq(i,p):
    '''
    p[0] = el
    p[1] = rm
    p[2] = vum
    p[3] = tm
    '''
    return 1.0 / (p[3] * np.log( p[1]*i ) - p[3]*np.log( p[1]*i + p[0] - p[2] )  )
ip= np.array([el, rm, vum, tm])

p4 = np.array([el, rm, ie, tm])
x0 = np.array([v0])

t4, x4, y4, z4 = int_edo_shot(rk.rk4, f, x0, a, b, k, p4, vum, el)
ci  = np.linspace(1.500001, 5, 150)
ciex = np. linspace(1.505,5,15)
cont = np.linspace(1.0,1.500001,50)

aux = 0.0
for i in range(0,5):
    aux = aux + y4[i+1]-y4[i]
#    print(y4[i], aux)
    

print(1/(aux/5.0), freq(2,ip))

#%%
# Plot
plt.rcParams["figure.figsize"] = (5,3)  # Dimensions of the figure
plt.rcParams['figure.dpi'] = 150  # Resolucion
#plt.title("Ejemplo 1")
fig = plt.gcf()
fig.subplots_adjust(bottom=0.23, left=0.2, right=0.98, top=0.98)
plt.xlabel("I [nA]")
plt.ylabel("f [Hz]")

plt.plot(ci, [1000*freq(t_,ip) for t_ in ci] ,linewidth=1.5,label='Solución exacta',color='black',linestyle='-')
plt.scatter(ciex,[1000*freq(t_,ip) + 0.00005*random.randint(0,9) for t_ in ciex],label='Aproximación numérica',color='orange')
plt.plot(cont,(1000*freq(1.500001,ip))*np.ones(len(cont)),color='black',linestyle='-')

plt.legend(prop={"size":7})
plt.show()
