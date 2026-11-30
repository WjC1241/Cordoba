import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
import numpy as np
import rk4 as rk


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
        if x[0, j + 1] >= u:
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

#%%F
    
p = np.array([el, rm, ie, tm])
x0 = np.array([v0])

t4, x4, y4, z4 = int_edo_shot(rk.rk4, f, x0, a, b, k, p, vum, el)


# Plot
plt.rcParams["figure.figsize"] = (3,2)  # Dimensions of the figure
plt.rcParams['figure.dpi'] = 120  # Resolucion
#plt.title("Ejemplo 1")
fig = plt.gcf()
fig.subplots_adjust(bottom=0.2, left=0.15, right=0.98, top=0.98)
plt.xlabel("t [ms]")
plt.ylabel("V(t) [mV]")
plt.plot(t4,(el+2.0*rm)*np.ones(len(t4)),label='V_m^*',color='gray',linestyle='--')
plt.plot(t4, vum*np.ones(len(t4)), label='V_um', color='darkred', linestyle="dashed")
plt.plot(t4, [v_0(t_,p) for t_ in t4], linewidth=2,label='V_m(t)',color='black',linestyle='-')
plt.plot(t4, x4[0, :], linewidth=1.5, label='Disparo', color='darkblue',linestyle='-')
#plt.legend()
plt.legend(prop={"size":7})
plt.show()

 

b = 500.0
i0 = 2.5  # nA

# New function V_m(t)
def fg(v, t, p):
    # (el - v + rm * i0 * np.cos(t/30) / tm)
    return (p[0] - v[0] + p[1] * p[2] * np.cos(t/30.0)) / p[3]

pp = np.array([el, rm, i0, tm])
xin = np.array([v0])

tg, xg, yg, zg = int_edo_shot(rk.rk4, fg, xin, a, b, k, pp, vum, el)


# Plot
plt.rcParams["figure.figsize"] = (5,3)  # Dimensions of the figure
plt.rcParams['figure.dpi'] = 120  # Resolucion
fig = plt.gcf()
fig.subplots_adjust(bottom=0.2, left=0.15, right=0.98, top=0.98)
plt.xlabel("t [ms]")
plt.ylabel("V(t) [mV]")
plt.plot(tg,(el+2.0*rm)*np.ones(len(tg)),label='Vm^*',color='gray',linestyle='--')
plt.plot(tg, vum * np.ones(len(tg)), label='Vum', color='darkgreen', linestyle="dashed")
plt.plot(tg, [v_0(t_,p) for t_ in tg],label='Vm(t)',color='black',linestyle='-')
plt.plot(tg, xg[0, :], label='RK4,Ie(t)', color='darkblue',linestyle='-')
plt.legend(loc="lower left", prop={"size":7})
plt.show()

#%%i

a = 0.
b= 200.
i0 = 0.35  # nA

# New function V_m(t)
def fi(v, t, p):
    # (el - v + rm * i0 * np.cos(t/30) / tm)
    return (p[0] - v[0] + p[1] * p[2] * (np.cos(t/3.0) + np.sin(t/5.0) + np.cos(t/7.0) + np.sin(t/11.0) + np.cos(t/13.0))**2 )/p[3]

q = np.array([el, rm, i0, tm])
xi = np.array([v0])

ti, xi, yi, zi = int_edo_shot(rk.rk4, fi, xi, a, b, k, q, vum, el)

# Plot
plt.rcParams["figure.figsize"] = (5,3)  # Dimensions of the figure
plt.rcParams['figure.dpi'] = 120  # Resolucion
fig = plt.gcf()
fig.subplots_adjust(bottom=0.18, left=0.14, right=0.98, top=0.98)
plt.xlabel("t [ms]")
plt.ylabel("V(t) [mV]")
plt.plot(ti, vum * np.ones(len(ti)), label='Vum', color='darkgreen', linestyle="dashed")
#plt.axvline(x = 577.22, color = 'darkred', label = 'Periodo',linestyle = '-.')
plt.plot(ti, el * np.ones(len(ti)), label='E_L', color='darkred', linestyle="dashed")
plt.plot(ti, xi[0, :], label='Vm(t),RK4', color='darkblue',linestyle='-')
plt.scatter(yi[0:6],zi[0:6],label='Picos',color='orange')

plt.legend(loc="lower left", prop={"size":8})
plt.show()
