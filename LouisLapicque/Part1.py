import matplotlib

matplotlib.use('TkAgg')

import matplotlib.pyplot as plt
import numpy as np
import rk4 as rk


# Constants
el = -65.  # mV
rm = 10.  # M Ohm
ie = 2.  # nA
tm = 10.  # ms
v0 = el
h = 0.05  # ms

# Intervals (milli seconds)
a = 0.
b = 200.
k = int((b - a) / h)


# Function dv/dt = f(v)
def f(v, t, p):
    # (el - v + rm * ie) / tm)
    return (p[0] - v[0] + p[1] * p[2]) / p[3]


# Exact function v(t) at v(0)=el
def v_0(t, p):
    # el + rm * ie * (1. - np.exp(-t / tm))
    return p[0] + p[1] * p[2] * (1.0 - np.exp(-t / p[3]))

#%%
# D
tp = np.linspace(a,b,100)

# E
p = np.array([el, rm, ie, tm])
x0 = np.array([v0])

t_4, x_4 = rk.integrador_ode(rk.rk4, f, x0, a, b, k, p)

# Plot
plt.rcParams["figure.figsize"] = (3,2)  # Dimensions of the figure
plt.rcParams['figure.dpi'] = 150  # Resolucion
fig = plt.gcf()
fig.subplots_adjust(bottom=0.2, left=0.2, right=0.98, top=0.98)
#plt.title("Ejemplo 1")
plt.xlabel("t [ms]")
plt.ylabel("V(t) [mV]")
plt.plot(t_4,(el+2.0*rm)*np.ones(len(t_4)),label='V_m^*=-45',color='gray',linestyle='--')
plt.plot(t_4, el * np.ones(len(t_4)), label='E_L=-65', color='darkblue', linestyle="dashed")
plt.plot(tp, [v_0(t_,p) for t_ in tp],linewidth=2,label='V_m(t) (Exacta)',color='black',linestyle='-')
plt.plot(t_4, x_4[0, :],linewidth=2, label='RK4,h={0}'.format(str(h)), color='red',linestyle='-.')
plt.legend(prop={"size":8})
plt.show()
#%% Lineal plot
def flin(v,p):
    ''' 
    p[0] = el 
    p[1] = rm
    p[2] = ie
    p[3] = tm
    '''
    return  (p[0] - v + p[1] * p[2]) / p[3]
ran  = np.linspace(-65, -25)

# Plot
plt.rcParams["figure.figsize"] = (3,2)  # Dimensions of the figure
plt.rcParams['figure.dpi'] = 150  # Resolucion
fig = plt.gcf()
fig.subplots_adjust(bottom=0.15, left=0.15, right=0.98, top=0.98)
#plt.title("Ejemplo 1")
plt.xlabel("Vm")
plt.ylabel("f(Vm,t)")
plt.axhline(0.0, color='grey',linestyle='-',linewidth=0.51)
#plt.axvline(0.0, color='blue',linestyle='-',linewidth=0.51)
for i in range(0,2):
    plt.arrow(-65 + 10*i, 0, 7-i+1, 0, width = 0.05,  head_width = 1/(i+1), color = 'orange')       
for i in range(0,2):
    plt.arrow( -45 + 10*(i), 0, 7-(i+1), 0, width = 0.05,  head_width = 0.5*(i+1), color = 'orange')    
plt.plot(ran, [flin(t_,p) for t_ in ran],linewidth=1, color='black',linestyle='-')
plt.scatter(el+2.0*rm,0,color ='blue', linewidth =2, label = 'Vm^*,Punto de silla') 
plt.plot(el+2.0*rm,0,'bo')
plt.legend(loc="lower left")
plt.show()
