import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
import numpy as np
import rk4 as rk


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
        0.04*x[0]*x[0] + 5.0*x[0] + 140.0 - x[1] + ic(t),
         p[0]*( p[1]*x[0] - x[1] )
        ])

# Constant values.
a = 0.02
b = 0.2
c = -65. #mV
d = 2.
#i = 10.

# Intervals [ms]
anfang = 0.
ende = 200.
dt = 0.1 #ms
k = int((ende - anfang) / dt)

# Evolution 
vum = 30.0 #mV
v0 = -70. #mV
u0 = b*v0

#%% 1 Regular Spiking (RS)

p1 = np.array([ a, b])
x01 = np.array([v0, u0])

c1 = -65 #mV
d1 = 8

t1, x1 = intSpike(rk.rk4, fp, x01, anfang, ende, k, p1, vum, c1, d1)
                 

# Plot
#plt.rcParams["figure.figsize"] = (6,4)  # Dimensions of the figure
#plt.rcParams['figure.dpi'] = 150  # Resolucion
#plt.xlabel("t [ms]")
#plt.ylabel("V(t) [mV]")
#plt.plot(t1, x1[0, :], label='RS', color='darkblue',linestyle='-')
#plt.legend(loc="lower left")
#plt.show()

#%% 2 Intrinsically bursting IB

c2 = -55.0 #mV
d2 = 4

t2, x2 = intSpike(rk.rk4, fp, x01, anfang, ende, k, p1, vum, c2, d2)


#%% 3 Chattering CH

c3 = -50.0 #mV
d3 = 2.0

t3, x3 = intSpike(rk.rk4, fp, x01, anfang, 280.0, k, p1, vum, c3, d3)

#%% 4 Fast spiking FS

a4 = 0.1
b4 = 0.2
c4 = -65.0
d4 = 2

p4 = np.array([a4, b4])

t4, x4 = intSpike(rk.rk4, fp, x01, anfang, 150.0, k, p4, vum, c4, d4)


#%% 5 Thalamo-cortical TC

def i5(t):
    if t < 20.0:
        return 0.0
    return 1.50


def fp5(x, t, p):
    '''
    x[0] = v
    x[1] = u
    p[0] = a
    p[1] = b
    '''
    return np.array([
        0.04*x[0]*x[0] + 5.0*x[0] + 140.0 - x[1] + i5(t),
         p[0]*( p[1]*x[0] - x[1] )
        ])

a5 = 0.02
b5 = 0.25
c5 = -64.0 #mV
d5 = 0.05

v05 = -64.0 #mV
u05 = b5*v05

p5 = np.array([a5, b5])
x05 = np.array([v05, u05])

t5, x5 = intSpike(rk.rk4, fp5, x05, anfang, 80.0, k, p5, vum, c5, d5)

#%% 6 Negative thalamo-cortical NTC

def i6(t):
    if t < 30.0:
        return -15.0
    return 0.0


def fp6(x, t, p):
    '''
    x[0] = v
    x[1] = u
    p[0] = a
    p[1] = b
    '''
    return np.array([
        0.04*x[0]*x[0] + 5.0*x[0] + 140.0 - x[1] + i6(t),
         p[0]*( p[1]*x[0] - x[1] )
        ])

v06 = -80.0 #mV
u06 = b5*v06

x06 = np.array([v06, u06])

t6, x6 = intSpike(rk.rk4, fp6, x06, anfang, 120.0, k, p5, vum, c5, d5)


#%% 7 Resonator  RZ

def i7(t):
    if t < 30.0:
        return 0.0
    elif t > 100.0 and t < 110.0:
        return 0.3
    return 0.2


def fp7(x, t, p):
    '''
    x[0] = v
    x[1] = u
    p[0] = a
    p[1] = b
    '''
    return np.array([
        0.04*x[0]*x[0] + 5.0*x[0] + 140.0 - x[1] + i7(t),
         p[0]*( p[1]*x[0] - x[1] )
        ])

# Matlab: a=0.1;  b=0.26; c=-60;  d=-1;
a7 = 0.1
b7 = 0.26
c7 = -65.0 #mV
d7 = -2.

v07 = -62.0 #mV
u07 = b7*v07


p7 = np.array([a7, b7])
x07 = np.array([v07, u07])

t7, x7 = intSpike(rk.rk4, fp7, x07, anfang, ende, k, p7, vum, c7, d7)


#%% 8 low-threshold spiking LTS

a8 = 0.02
b8 = 0.25 
c8 = c4
d8 = d4

v08 = -64.50 #mV
u08 = b8*v08

p8 = np.array([a5,b5])
x08 = np.array([v08, u08])

t8, x8 = intSpike(rk.rk4, fp, x08, anfang, ende, k, p8, vum, c8, d8)



#%% Final plot 
fig,axes = plt.subplots(4,4, gridspec_kw = {'height_ratios':[3, 1, 3, 1]})
#plt.subplots_adjust(wspace=0, hspace=0)
fig.set_size_inches(13.0,9.0)
#1
ar, ac = 0, 0
axes[ar,ac].plot(t1, x1[0,:], color = 'darkblue', linestyle = '-')
axes[ar,ac].set_title("1. Regular Spiking (RS)")
axes[ar,ac].set_ylabel('V(t)')
#axes[ar,ac].tick_params(axis='x', which='both', bottom=False, top=False, labelbottom=False)
#axes[ar,ac].set_hspace('0') 
#gridspec_kw = {'hspace':8} #, 'hspace':0
ar, ac = 1, 0
axes[ar,ac].plot(t1, [ic(t_) for t_ in t1],color='red',linestyle='-')
axes[ar,ac].set_ylabel('I(t)')
axes[ar,ac].set_xlabel('t [ms]')

#2
ar, ac = 0, 1
axes[ar,ac].plot(t2, x2[0,:], color = 'darkblue', linestyle = '-')
axes[ar,ac].set_title("2. Intrinsically bursting (IB)")
#axes[ar,ac].tick_params(axis='x', which='both', bottom=False, top=False, labelbottom=False)
#axes[ar,ac].set_hspace = 0 
ar, ac = 1, 1
axes[ar,ac].plot(t3, [ic(t_) for t_ in t2],color='red',linestyle='-')
axes[ar,ac].set_xlabel('t [ms]')

#3
ar, ac = 0, 2
axes[ar,ac].plot(t3, x3[0,:], color = 'darkblue', linestyle = '-')
axes[ar,ac].set_title("3. Chattering (CH)")
#axes[ar,ac].tick_params(axis='x', which='both', bottom=False, top=False, labelbottom=False)
#axes[ar,ac].hspace = 0
ar, ac = 1, 2
axes[ar,ac].plot(t3, [ic(t_) for t_ in t3],color='red',linestyle='-')
axes[ar,ac].set_xlabel('t [ms]')

#4
ar, ac = 0, 3
axes[ar,ac].plot(t4, x4[0,:], color = 'darkblue', linestyle = '-')
axes[ar,ac].set_title("4. Fast spiking (FS)")
#axes[ar,ac].tick_params(axis='x', which='both', bottom=False, top=False, labelbottom=False)
#axes[ar,ac].hspace = 0
ar, ac = 1, 3
axes[ar,ac].plot(t4, [ic(t_) for t_ in t4],color='red',linestyle='-')
axes[ar,ac].set_xlabel('t [ms]')

#5
ar, ac = 2, 0
axes[ar,ac].plot(t5, x5[0,:], color = 'darkblue', linestyle = '-')
axes[ar,ac].set_title("5. Thalamo-cortical (TC)")
axes[ar,ac].set_ylabel('V(t)')
#axes[ar,ac].tick_params(axis='x', which='both', bottom=False, top=False, labelbottom=False)
ar, ac = 3, 0
axes[ar,ac].plot(t5, [i5(t_) for t_ in t5],color='red',linestyle='-')
axes[ar,ac].set_ylabel('I(t)')
axes[ar,ac].set_xlabel('t [ms]')

#6
ar, ac = 2, 1
axes[ar,ac].plot(t6, x6[0,:], color = 'darkblue', linestyle = '-')
axes[ar,ac].set_title("6. Thalamo-cortical (TC)")
#axes[ar,ac].tick_params(axis='x', which='both', bottom=False, top=False, labelbottom=False)
ar, ac = 3, 1
axes[ar,ac].plot(t6, [i6(t_) for t_ in t6],color='red',linestyle='-')
axes[ar,ac].set_xlabel('t [ms]')

#7
ar, ac = 2, 2
axes[ar,ac].plot(t7, x7[0,:], color = 'darkblue', linestyle = '-')
axes[ar,ac].set_title("7. Resonator  (RZ)")
#axes[ar,ac].tick_params(axis='x', which='both', bottom=False, top=False, labelbottom=False)
ar, ac = 3, 2
axes[ar,ac].plot(t7, [i7(t_) for t_ in t7],color='red',linestyle='-')
axes[ar,ac].set_xlabel('t [ms]')

#8
ar, ac = 2, 3
axes[ar,ac].plot(t8, x8[0,:], color = 'darkblue', linestyle = '-')
axes[ar,ac].set_title("8. Low-threshold spiking (LTS)")
#axes[ar,ac].tick_params(axis='x', which='both', bottom=False, top=False, labelbottom=False)
ar, ac = 3, 3
axes[ar,ac].plot(t8, [ic(t_) for t_ in t8],color='red',linestyle='-')
axes[ar,ac].set_xlabel('t [ms]')

#plt.subplots_adjust(pad=-5.0)
#fig.tight_layout(rect=[0, 0.001, 1, 0.99])
#fig.tight_layout()
plt.subplots_adjust(left=0.1,
                    bottom=0.1, 
                    right=0.9, 
                    top=0.9, 
                    wspace=0.2, 
                    hspace=0.7)
plt.show()
#%%

fig,axes = plt.subplots(2,4, gridspec_kw = {'height_ratios':[3, 1]})
#plt.subplots_adjust(wspace=0, hspace=0)
fig.set_size_inches(13.0,4.0)
#1
ar, ac = 0, 0
axes[ar,ac].plot(t1, x1[0,:], color = 'darkblue', linestyle = '-')
axes[ar,ac].set_title("1. Regular Spiking (RS)")
axes[ar,ac].set_ylabel('V(t) [mV]')
axes[ar,ac].tick_params(axis='x', which='both', bottom=False, top=False, labelbottom=False)
ar, ac = 1, 0
axes[ar,ac].plot(t1, [ic(t_) for t_ in t1],color='red',linestyle='-')
axes[ar,ac].set_ylabel('I(t) [nA]')
axes[ar,ac].set_xlabel('t [ms]')

#2
ar, ac = 0, 1
axes[ar,ac].plot(t2, x2[0,:], color = 'darkblue', linestyle = '-')
axes[ar,ac].set_title("2. Intrinsically bursting (IB)")
axes[ar,ac].tick_params(axis='x', which='both', bottom=False, top=False, labelbottom=False)
ar, ac = 1, 1
axes[ar,ac].plot(t3, [ic(t_) for t_ in t2],color='red',linestyle='-')
axes[ar,ac].set_xlabel('t [ms]')

#3
ar, ac = 0, 2
axes[ar,ac].plot(t3, x3[0,:], color = 'darkblue', linestyle = '-')
axes[ar,ac].set_title("3. Chattering (CH)")
axes[ar,ac].tick_params(axis='x', which='both', bottom=False, top=False, labelbottom=False)
ar, ac = 1, 2
axes[ar,ac].plot(t3, [ic(t_) for t_ in t3],color='red',linestyle='-')
axes[ar,ac].set_xlabel('t [ms]')

#4
ar, ac = 0, 3
axes[ar,ac].plot(t4, x4[0,:], color = 'darkblue', linestyle = '-')
axes[ar,ac].set_title("4. Fast spiking (FS)")
axes[ar,ac].tick_params(axis='x', which='both', bottom=False, top=False, labelbottom=False)
ar, ac = 1, 3
axes[ar,ac].plot(t4, [ic(t_) for t_ in t4],color='red',linestyle='-')
axes[ar,ac].set_xlabel('t [ms]')

plt.subplots_adjust(left=0.1,
                    bottom=0.1, 
                    right=0.9, 
                    top=0.9, 
                    wspace=0.2, 
                    hspace=0)
plt.show()

fig,axes = plt.subplots(2,4, gridspec_kw = {'height_ratios':[3, 1]})
#plt.subplots_adjust(wspace=0, hspace=0)
fig.set_size_inches(13.0,4.0)

#5
ar, ac = 0, 0
axes[ar,ac].plot(t5, x5[0,:], color = 'darkblue', linestyle = '-')
axes[ar,ac].set_title("5. Thalamo-cortical (TC)")
axes[ar,ac].set_ylabel('V(t) [mV]')
#axes[ar,ac].tick_params(axis='x', which='both', bottom=False, top=False, labelbottom=False)
ar, ac = 1, 0
axes[ar,ac].plot(t5, [i5(t_) for t_ in t5],color='red',linestyle='-')
axes[ar,ac].set_ylabel('I(t) [nA]')
axes[ar,ac].set_xlabel('t [ms]')

#6
ar, ac = 0, 1
axes[ar,ac].plot(t6, x6[0,:], color = 'darkblue', linestyle = '-')
axes[ar,ac].set_title("6. Thalamo-cortical (TC)")
#axes[ar,ac].tick_params(axis='x', which='both', bottom=False, top=False, labelbottom=False)
ar, ac = 1, 1
axes[ar,ac].plot(t6, [i6(t_) for t_ in t6],color='red',linestyle='-')
axes[ar,ac].set_xlabel('t [ms]')

#7
ar, ac = 0, 2
axes[ar,ac].plot(t7, x7[0,:], color = 'darkblue', linestyle = '-')
axes[ar,ac].set_title("7. Resonator  (RZ)")
#axes[ar,ac].tick_params(axis='x', which='both', bottom=False, top=False, labelbottom=False)
ar, ac = 1, 2
axes[ar,ac].plot(t7, [i7(t_) for t_ in t7],color='red',linestyle='-')
axes[ar,ac].set_xlabel('t [ms]')

#8
ar, ac = 0, 3
axes[ar,ac].plot(t8, x8[0,:], color = 'darkblue', linestyle = '-')
axes[ar,ac].set_title("8. Low-threshold spiking (LTS)")
#axes[ar,ac].tick_params(axis='x', which='both', bottom=False, top=False, labelbottom=False)
ar, ac = 1, 3
axes[ar,ac].plot(t8, [ic(t_) for t_ in t8],color='red',linestyle='-')
axes[ar,ac].set_xlabel('t [ms]')

plt.subplots_adjust(left=0.1,
                    bottom=0.1, 
                    right=0.9, 
                    top=0.9, 
                    wspace=0.2, 
                    hspace=0)
plt.show()
