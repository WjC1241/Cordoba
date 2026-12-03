import numpy as np

# Euler method
def euler(f, x, t, dt):
    """
    Calcula un paso de integración del método de Euler.

    Argumentos de entrada:

        f : R^n -> R^n
        x = x(t) : R^n
        t = tiempo : R
        dt = paso de tiempo : R

    Retorna aproximacion numérica de

        x(t+dt) : R^n

    # Ejemplos:
    """
    return x + dt * f(x, t)

# RK2
def rk2(f, x, t, dt):
    """
    Calcula un paso de integración del método de Runge Kutta orden 2.

    Argumentos de entrada:

        f : R^n -> R^n
        x = x(t) : R^n
        t = tiempo : R
        dt = paso de tiempo : R

    Retorna aproximacion numérica de

        x(t+dt) : R^n

    # Ejemplos:
    """
    x1 = x + 0.5 * dt * f(x, t)
    return x + dt * f(x1, t + 0.5 * dt)

# RK4
def rk4(f, x, t, dt, p):
    """
    Calcula un paso de integración del método de Runge Kutta orden 4.

    Argumentos de entrada:

        f : R^n -> R^n
        x = x(t) : R^n
        t = tiempo : R
        dt = paso de tiempo : R
        p = parametros : R^q

    Retorna aproximacion numérica de

        x(t+dt) : R^n

    # Ejemplos:
    """
    k1 = f(x, t, p)
    k2 = f(x + 0.5 * dt * k1, t + 0.5 * dt, p)
    k3 = f(x + 0.5 * dt * k2, t + 0.5 * dt, p)
    k4 = f(x + dt * k3, t + dt, p)
    return x + dt * (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0

# Integrator
def integrador_ode(m, f, x0, a, b, k, p):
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
    assert k>0
    n = len(x0)
    dt = (b-a)/k
    x = np.zeros((n,k+1))
    t = np.zeros(k+1)
    x[:,0] = x0
    t[0] = a
    for j in range(k):
        t[j+1] = t[j] + dt
        x[:,j+1] = m(f,x[:,j],t[j],dt,p)
    return t,x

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
