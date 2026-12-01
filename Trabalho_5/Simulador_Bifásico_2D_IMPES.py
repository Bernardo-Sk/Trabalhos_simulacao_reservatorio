import matplotlib.pyplot as plt
import numpy as np

# Dados da rocha e dos fluidos:
phi = 0.20                      # porosidade
h = 10.0                        # espessura do reservatório (m)
k = 100.0 * 9.869233e-16        # permeabilidade: 100 mD (m²)
mu_w = 1.0e-3                   # viscosidade da água (Pa.s)
mu_o = 5.0e-3                   # viscosidade do óleo (Pa.s)
p_inicial = 25.0e6              # pressão inicial (Pa)

sw_irredutivel = 0.20           # saturação irredutível de água
so_irredutivel = 0.20           # saturação irredutível de óleo
sw_injetada = 1.0 - so_irredutivel
sw_maxima = sw_injetada
delta_sw = sw_maxima - sw_irredutivel

# Dados de Corey: 
krw_max = 0.30
kro_max = 1.00
nw = 2.0
no = 2.0

# Dados de reservatório Casos 1 e 2:
comprimento_1d = 100.0         # m
largura_1d = 10.0              # m
numero_celulas_1d = 100
vazao_injetada_1d = 20.0       # m³/dia
pressao_produtor_1d = 20.0e6   # Pa
tempo_final_1d = 120.0         # dias
passo_maximo_1d = 0.5          # dias

# Dados de reservatório Caso 3:
lado_2d = 500.0                # m
numero_celulas_x = 20
numero_celulas_y = 20
vazao_injetada_2d = 100.0      # m³/dia
pressao_produtor_2d = 23.0e6   # Pa
tempo_final_2d = 2500.0        # dias
passo_maximo_2d = 5.0          # dias
raio_poco = 0.10               # m

fator_cfl = 0.50
segundos_por_dia = 86400.0

# Propriedades dos fluidos:
def permeabilidades_relativas(sw, modelo):
    if np.isscalar(sw):
        sw = min(max(float(sw), sw_irredutivel), sw_maxima)
        if modelo == "pistao":
            if sw > sw_irredutivel + 1.0e-12:
                return 1.0, 0.0
            return 0.0, 1.0

        se = (sw - sw_irredutivel) / delta_sw
        krw = krw_max * se**nw
        kro = kro_max * (1.0 - se)**no
        return krw, kro

    sw = np.clip(sw, sw_irredutivel, sw_maxima)

    if modelo == "pistao":
        # Modelo idealizado: kr assume apenas os valores extremos 0 e 1.
        krw = np.zeros_like(sw, dtype=float)
        kro = np.ones_like(sw, dtype=float)
        agua_presente = sw > sw_irredutivel + 1.0e-12
        krw[agua_presente] = 1.0
        kro[agua_presente] = 0.0
        return krw, kro

    se = (sw - sw_irredutivel) / delta_sw
    krw = krw_max * se**nw
    kro = kro_max * (1.0 - se)**no
    return krw, kro


def fluxo_fracionario(sw, modelo):
    if modelo == "pistao":
        # Fração média de água na célula atravessada pela frente idealizada.
        return np.clip((sw - sw_irredutivel) / delta_sw, 0.0, 1.0)

    krw, kro = permeabilidades_relativas(sw, modelo)
    mobilidade_agua = krw / mu_w
    mobilidade_oleo = kro / mu_o
    mobilidade_total = mobilidade_agua + mobilidade_oleo
    return mobilidade_agua / np.maximum(mobilidade_total, 1.0e-30)


def derivada_fluxo_corey():
    saturacoes = np.linspace(sw_irredutivel + 1.0e-5, sw_maxima - 1.0e-5, 6001)
    fluxos = fluxo_fracionario(saturacoes, "corey")
    derivadas = np.gradient(fluxos, saturacoes)
    return saturacoes, derivadas

# Soluções analíticas para os casos 1D:
def solucao_analitica_pistao(x, tempo, area):
    velocidade_frente = vazao_injetada_1d / (phi * area * delta_sw)
    posicao_frente = velocidade_frente * tempo
    saturacao = np.full(len(x), sw_irredutivel)
    saturacao[x < posicao_frente] = sw_maxima
    return saturacao

def dados_choque_buckley_leverett():
    saturacoes = np.linspace(sw_irredutivel + 1.0e-5, sw_maxima - 1.0e-5, 20001)
    fw = fluxo_fracionario(saturacoes, "corey")
    fw_inicial = float(fluxo_fracionario(sw_irredutivel, "corey"))

    inclinacoes = (fw - fw_inicial) / (saturacoes - sw_irredutivel)
    indice_choque = int(np.argmax(inclinacoes))
    sw_choque = float(saturacoes[indice_choque])
    inclinacao_choque = float(inclinacoes[indice_choque])

    saturacoes_rarefacao = np.linspace(sw_maxima, sw_choque, 5000)
    fw_rarefacao = fluxo_fracionario(saturacoes_rarefacao, "corey")
    velocidade = np.gradient(fw_rarefacao, saturacoes_rarefacao)
    velocidade = np.maximum.accumulate(np.maximum(velocidade, 0.0))

    velocidades_unicas, indices = np.unique(velocidade, return_index=True)
    saturacoes_unicas = saturacoes_rarefacao[indices]
    return sw_choque, inclinacao_choque, velocidades_unicas, saturacoes_unicas


def solucao_analitica_corey(x, tempo, area, dados_choque):
    sw_choque, inclinacao_choque, velocidades, saturacoes_rarefacao = dados_choque
    perfil = np.full(len(x), sw_irredutivel)

    if tempo <= 0.0:
        return perfil

    velocidade_total = vazao_injetada_1d / area
    velocidade_choque = velocidade_total * inclinacao_choque / phi
    posicao_choque = velocidade_choque * tempo

    for i in range(len(x)):
        if x[i] < posicao_choque:
            caracteristica = phi * x[i] / (velocidade_total * tempo)
            perfil[i] = np.interp(
                caracteristica,
                velocidades,
                saturacoes_rarefacao,
                left=sw_maxima,
                right=sw_choque,
            )

    return np.clip(perfil, sw_irredutivel, sw_maxima)

# Caso 1 e Caso 2:
def resolver_pressao_1d(sw, modelo, dx, area):
    n = len(sw)
    krw, kro = permeabilidades_relativas(sw, modelo)
    mobilidade = krw / mu_w + kro / mu_o

    matriz = np.zeros((n, n))
    lado_direito = np.zeros(n)

    # Vazão prescrita no volume de controle de entrada.
    lado_direito[0] = vazao_injetada_1d / segundos_por_dia

    # Fluxos entre células vizinhas.
    for i in range(n - 1):
        mobilidade_face = 0.5 * (mobilidade[i] + mobilidade[i + 1])
        transmissibilidade = k * mobilidade_face * area / dx
        matriz[i, i] += transmissibilidade
        matriz[i, i + 1] -= transmissibilidade
        matriz[i + 1, i + 1] += transmissibilidade
        matriz[i + 1, i] -= transmissibilidade

    # Pressão prescrita na saída, a meia célula do último centro.
    transmissibilidade_saida = k * mobilidade[-1] * area / (dx / 2.0)
    matriz[n - 1, n - 1] += transmissibilidade_saida
    lado_direito[n - 1] += transmissibilidade_saida * pressao_produtor_1d

    pressao = np.linalg.solve(matriz, lado_direito)

    # Vazões totais nas faces. O sentido positivo é da entrada para a saída.
    vazao_faces = np.zeros(n + 1)
    vazao_faces[0] = vazao_injetada_1d

    for i in range(1, n):
        mobilidade_face = 0.5 * (mobilidade[i - 1] + mobilidade[i])
        transmissibilidade = k * mobilidade_face * area / dx
        vazao_faces[i] = (transmissibilidade * (pressao[i - 1] - pressao[i]) * segundos_por_dia)

    vazao_faces[n] = (transmissibilidade_saida * (pressao[n - 1] - pressao_produtor_1d) * segundos_por_dia)
    return pressao, vazao_faces


def atualizar_saturacao_1d(sw, vazao_faces, modelo, dt, volume_poroso):
    n = len(sw)
    fw = fluxo_fracionario(sw, modelo)
    fluxo_agua = np.zeros(n + 1)

    # Entrada: água injetada.
    fluxo_agua[0] = vazao_faces[0]

    # Faces internas: a água vem da célula de montante (upwind).
    for i in range(1, n):
        if vazao_faces[i] >= 0.0:
            fluxo_agua[i] = vazao_faces[i] * fw[i - 1]
        else:
            fluxo_agua[i] = vazao_faces[i] * fw[i]

    # Saída: a água produzida vem da última célula.
    fluxo_agua[n] = vazao_faces[n] * fw[n - 1]

    novo_sw = np.zeros(n)
    for i in range(n):
        fluxo_liquido = fluxo_agua[i] - fluxo_agua[i + 1]
        novo_sw[i] = sw[i] + dt * fluxo_liquido / volume_poroso

    novo_sw = np.clip(novo_sw, sw_irredutivel, sw_maxima)
    return novo_sw


def simular_caso_1d(modelo, nome):
    dx = comprimento_1d / numero_celulas_1d
    area = largura_1d * h
    volume_poroso = phi * dx * largura_1d * h
    x = (np.arange(numero_celulas_1d) + 0.5) * dx
    sw = np.full(numero_celulas_1d, sw_irredutivel)

    if modelo == "corey":
        dados_choque = dados_choque_buckley_leverett()
        print(nome, "Sw de choque:", round(dados_choque[0], 4))
        saturacoes, derivadas = derivada_fluxo_corey()
        derivada_maxima = max(abs(derivadas))
    else:
        dados_choque = None
        derivada_maxima = 1.0 / delta_sw

    tempos = [0.0]
    pressoes = [np.full(numero_celulas_1d, p_inicial)]
    saturacoes = [sw.copy()]
    vazao_total = [vazao_injetada_1d]
    vazao_agua = [0.0]
    vazao_oleo = [vazao_injetada_1d]
    acumulada_total = [0.0]
    acumulada_agua = [0.0]
    acumulada_oleo = [0.0]

    tempo = 0.0
    velocidade_total = vazao_injetada_1d / area
    velocidade_frente = velocidade_total * derivada_maxima / phi

    while tempo < tempo_final_1d:
        pressao, vazao_faces = resolver_pressao_1d(sw, modelo, dx, area)

        dt_cfl = fator_cfl * dx / velocidade_frente
        dt = min(passo_maximo_1d, dt_cfl, tempo_final_1d - tempo)

        # Guarda as vazões no começo do passo para integrar os volumes.
        q_produtor_inicio = vazao_faces[-1]
        fw_produtor_inicio = float(fluxo_fracionario(sw[-1], modelo))
        qw_inicio = q_produtor_inicio * fw_produtor_inicio
        qo_inicio = q_produtor_inicio - qw_inicio

        sw = atualizar_saturacao_1d(sw, vazao_faces, modelo, dt, volume_poroso)
        tempo += dt

        # Recalcula pressão e vazões depois de atualizar a saturação.
        pressao, vazao_faces = resolver_pressao_1d(sw, modelo, dx, area)
        q_produtor = vazao_faces[-1]
        fw_produtor = float(fluxo_fracionario(sw[-1], modelo))
        qw_produtor = q_produtor * fw_produtor
        qo_produtor = q_produtor - qw_produtor

        tempos.append(tempo)
        pressoes.append(pressao.copy())
        saturacoes.append(sw.copy())
        vazao_total.append(q_produtor)
        vazao_agua.append(qw_produtor)
        vazao_oleo.append(qo_produtor)
        acumulada_total.append(acumulada_total[-1] + q_produtor_inicio * dt)
        acumulada_agua.append(acumulada_agua[-1] + qw_inicio * dt)
        acumulada_oleo.append(acumulada_oleo[-1] + qo_inicio * dt)

    resultado = {
        "nome": nome,
        "modelo": modelo,
        "x": x,
        "area": area,
        "tempos": np.array(tempos),
        "pressao": np.array(pressoes),
        "saturacao": np.array(saturacoes),
        "q_total": np.array(vazao_total),
        "q_agua": np.array(vazao_agua),
        "q_oleo": np.array(vazao_oleo),
        "np_total": np.array(acumulada_total),
        "np_agua": np.array(acumulada_agua),
        "np_oleo": np.array(acumulada_oleo),
        "dados_choque": dados_choque,
    }
    return resultado

# Caso 3:
def indice(i, j, nx):
    return i * nx + j


def resolver_pressao_2d(sw, dx, dy):
    ny, nx = sw.shape
    krw, kro = permeabilidades_relativas(sw, "corey")
    mobilidade = krw / mu_w + kro / mu_o

    matriz = np.zeros((nx * ny, nx * ny))
    lado_direito = np.zeros(nx * ny)
    area_x = dy * h
    area_y = dx * h

    # Transmissibilidades entre as células na direção x e y.
    for i in range(ny):
        for j in range(nx):
            p = indice(i, j, nx)

            if j < nx - 1:
                vizinho = indice(i, j + 1, nx)
                lam = 0.5 * (mobilidade[i, j] + mobilidade[i, j + 1])
                trans = k * lam * area_x / dx
                matriz[p, p] += trans
                matriz[p, vizinho] -= trans
                matriz[vizinho, vizinho] += trans
                matriz[vizinho, p] -= trans

            if i < ny - 1:
                vizinho = indice(i + 1, j, nx)
                lam = 0.5 * (mobilidade[i, j] + mobilidade[i + 1, j])
                trans = k * lam * area_y / dy
                matriz[p, p] += trans
                matriz[p, vizinho] -= trans
                matriz[vizinho, vizinho] += trans
                matriz[vizinho, p] -= trans

    # Poço de Peaceman: injetor embaixo à esquerda, produtor em cima à direita.
    injetor = (0, 0)
    produtor = (ny - 1, nx - 1)
    req = 0.140365 * np.sqrt(dx**2 + dy**2)
    wi = 2.0 * np.pi * k * h / np.log(req / raio_poco)

    p_injetor = indice(injetor[0], injetor[1], nx)
    p_produtor = indice(produtor[0], produtor[1], nx)
    lado_direito[p_injetor] += vazao_injetada_2d / segundos_por_dia

    coef_produtor = wi * mobilidade[produtor]
    matriz[p_produtor, p_produtor] += coef_produtor
    lado_direito[p_produtor] += coef_produtor * pressao_produtor_2d

    pressao = np.linalg.solve(matriz, lado_direito)
    pressao = pressao.reshape(ny, nx)

    # Calcula as vazões totais nas faces internas.
    qx = np.zeros((ny, nx + 1))
    qy = np.zeros((ny + 1, nx))

    for i in range(ny):
        for j in range(nx - 1):
            lam = 0.5 * (mobilidade[i, j] + mobilidade[i, j + 1])
            trans = k * lam * area_x / dx
            qx[i, j + 1] = (trans * (pressao[i, j] - pressao[i, j + 1]) * segundos_por_dia)

    for i in range(ny - 1):
        for j in range(nx):
            lam = 0.5 * (mobilidade[i, j] + mobilidade[i + 1, j])
            trans = k * lam * area_y / dy
            qy[i + 1, j] = (trans * (pressao[i, j] - pressao[i + 1, j]) * segundos_por_dia)

    q_produtor = (coef_produtor * (pressao[produtor] - pressao_produtor_2d) * segundos_por_dia)
    return pressao, qx, qy, float(q_produtor), injetor, produtor


def fluxos_de_agua_2d(sw, qx, qy):
    ny, nx = sw.shape
    fw = fluxo_fracionario(sw, "corey")
    fluxo_x = np.zeros_like(qx)
    fluxo_y = np.zeros_like(qy)
    divergencia = np.zeros_like(sw)

    for i in range(ny):
        for j in range(nx - 1):
            q = qx[i, j + 1]
            if q >= 0.0:
                fluxo_x[i, j + 1] = q * fw[i, j]
            else:
                fluxo_x[i, j + 1] = q * fw[i, j + 1]

            divergencia[i, j] += fluxo_x[i, j + 1]
            divergencia[i, j + 1] -= fluxo_x[i, j + 1]

    for i in range(ny - 1):
        for j in range(nx):
            q = qy[i + 1, j]
            if q >= 0.0:
                fluxo_y[i + 1, j] = q * fw[i, j]
            else:
                fluxo_y[i + 1, j] = q * fw[i + 1, j]

            divergencia[i, j] += fluxo_y[i + 1, j]
            divergencia[i + 1, j] -= fluxo_y[i + 1, j]

    return divergencia


def passo_cfl_2d(sw, qx, qy, q_produtor, dx, dy):
    ny, nx = sw.shape
    saida_por_celula = np.zeros_like(sw)

    # Soma o fluxo que sai de cada célula.
    for i in range(ny):
        for j in range(nx - 1):
            q = qx[i, j + 1]
            if q > 0.0:
                saida_por_celula[i, j] += q
            else:
                saida_por_celula[i, j + 1] -= q

    for i in range(ny - 1):
        for j in range(nx):
            q = qy[i + 1, j]
            if q > 0.0:
                saida_por_celula[i, j] += q
            else:
                saida_por_celula[i + 1, j] -= q

    saida_por_celula[-1, -1] += max(q_produtor, 0.0)
    maior_saida = np.max(saida_por_celula)

    if maior_saida <= 1.0e-12:
        return passo_maximo_2d

    saturacoes, derivadas = derivada_fluxo_corey()
    derivada_maxima = max(abs(derivadas))
    volume_poroso = phi * dx * dy * h
    dt = fator_cfl * volume_poroso / (derivada_maxima * maior_saida)
    return dt


def atualizar_saturacao_2d(sw, divergencia, injetor, produtor, q_produtor, dt, volume_poroso):
    fw_produtor = float(fluxo_fracionario(sw[produtor], "corey"))
    fonte_agua = np.zeros_like(sw)
    fonte_agua[injetor] += vazao_injetada_2d
    fonte_agua[produtor] -= max(q_produtor, 0.0) * fw_produtor

    novo_sw = sw + dt * (fonte_agua - divergencia) / volume_poroso
    return np.clip(novo_sw, sw_irredutivel, sw_maxima)


def simular_caso_3():
    dx = lado_2d / numero_celulas_x
    dy = lado_2d / numero_celulas_y
    volume_poroso = phi * dx * dy * h
    sw = np.full((numero_celulas_y, numero_celulas_x), sw_irredutivel)

    tempos = [0.0]
    pressoes = [np.full_like(sw, p_inicial)]
    saturacoes = [sw.copy()]
    q_total = [vazao_injetada_2d]
    q_agua = [0.0]
    q_oleo = [vazao_injetada_2d]
    np_total = [0.0]
    np_agua = [0.0]
    np_oleo = [0.0]

    tempo = 0.0
    while tempo < tempo_final_2d:
        pressao, qx, qy, q_produtor, injetor, produtor = resolver_pressao_2d(sw, dx, dy)
        dt_cfl = passo_cfl_2d(sw, qx, qy, q_produtor, dx, dy)
        dt = min(passo_maximo_2d, dt_cfl, tempo_final_2d - tempo)

        divergencia = fluxos_de_agua_2d(sw, qx, qy)
        fw_produtor_inicio = float(fluxo_fracionario(sw[produtor], "corey"))
        q_produtor_inicio = max(q_produtor, 0.0)
        q_agua_inicio = q_produtor_inicio * fw_produtor_inicio
        q_oleo_inicio = q_produtor_inicio - q_agua_inicio

        sw = atualizar_saturacao_2d(sw, divergencia, injetor, produtor, q_produtor, dt, volume_poroso)
        tempo += dt

        # Recalcula pressão e vazões para registrar o estado atualizado.
        pressao, qx, qy, q_produtor, injetor, produtor = resolver_pressao_2d(sw, dx, dy)
        q_produtor = max(q_produtor, 0.0)
        fw_produtor = float(fluxo_fracionario(sw[produtor], "corey"))
        q_agua_produtor = q_produtor * fw_produtor
        q_oleo_produtor = q_produtor - q_agua_produtor

        tempos.append(tempo)
        pressoes.append(pressao.copy())
        saturacoes.append(sw.copy())
        q_total.append(q_produtor)
        q_agua.append(q_agua_produtor)
        q_oleo.append(q_oleo_produtor)
        np_total.append(np_total[-1] + q_produtor_inicio * dt)
        np_agua.append(np_agua[-1] + q_agua_inicio * dt)
        np_oleo.append(np_oleo[-1] + q_oleo_inicio * dt)

    return {
        "nome": "Caso 3 - Meio domínio Five-Spot",
        "tempos": np.array(tempos),
        "pressao": np.array(pressoes),
        "saturacao": np.array(saturacoes),
        "q_total": np.array(q_total),
        "q_agua": np.array(q_agua),
        "q_oleo": np.array(q_oleo),
        "np_total": np.array(np_total),
        "np_agua": np.array(np_agua),
        "np_oleo": np.array(np_oleo),
        "dx": dx,
        "dy": dy,
        "injetor": injetor,
        "produtor": produtor,
    }

# Gráficos:
def indice_tempo(tempos, alvo):
    return int(np.argmin(np.abs(tempos - alvo)))


def plotar_producao(resultado):
    fig, ax = plt.subplots(figsize=(9, 5), constrained_layout=True)
    tempos = resultado["tempos"]

    ax.plot(tempos, resultado["q_total"], color="black", label="Vazão total")
    ax.plot(tempos, resultado["q_agua"], color="tab:blue", label="Vazão de água")
    ax.plot(tempos, resultado["q_oleo"], color="tab:orange", label="Vazão de óleo")
    ax.set_xlabel("Tempo (dias)")
    ax.set_ylabel("Vazão (m³/dia)")
    ax.grid(True, alpha=0.3)

    ax2 = ax.twinx()
    ax2.plot(tempos, resultado["np_total"], "--", color="tab:green", label="Produção acumulada total")
    ax2.plot(tempos, resultado["np_agua"], ":", color="tab:purple", label="Água acumulada")
    ax2.plot(tempos, resultado["np_oleo"], "-.", color="saddlebrown", label="Óleo acumulado")
    ax2.set_ylabel("Volume acumulado (m³)")

    linhas1, nomes1 = ax.get_legend_handles_labels()
    linhas2, nomes2 = ax2.get_legend_handles_labels()
    ax.legend(linhas1 + linhas2, nomes1 + nomes2, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.18), fontsize=8)
    ax.set_title(resultado["nome"] + " - Vazões e produção acumulada")


def plotar_caso_1d(resultado):
    tempos = resultado["tempos"]
    x = resultado["x"]
    nome = resultado["nome"]

    # Pressão em diferentes tempos.
    fig, ax = plt.subplots(figsize=(9, 5), constrained_layout=True)
    alvos_pressao = [0, 20, 40, 60, 80, 100, 120]
    for alvo in alvos_pressao:
        i = indice_tempo(tempos, alvo)
        ax.plot(x, resultado["pressao"][i] / 1.0e6, label="t = " + str(alvo) + " dias")
    ax.set_title(nome + " - Pressão ao longo do domínio")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("Pressão (MPa)")
    ax.grid(True, alpha=0.3)
    ax.legend(ncol=2, fontsize=8)

    # Saturações numéricas e analíticas.
    fig, ax = plt.subplots(figsize=(10, 5), constrained_layout=True)
    alvos_saturacao = [15, 30, 45, 75]
    for alvo in alvos_saturacao:
        i = indice_tempo(tempos, alvo)
        tempo_real = tempos[i]
        curva, = ax.plot(x, resultado["saturacao"][i], label="Numérica, " + str(alvo) + " dias")

        if resultado["modelo"] == "pistao":
            analitica = solucao_analitica_pistao(x, tempo_real, resultado["area"])
        else:
            analitica = solucao_analitica_corey(x, tempo_real, resultado["area"], resultado["dados_choque"])

        ax.plot(x, analitica, "--", color=curva.get_color(), label="Analítica, " + str(alvo) + " dias")

    ax.set_title(nome + " - Saturação numérica e analítica")
    ax.set_xlabel("Comprimento x (m)")
    ax.set_ylabel("Saturação de água, Sw")
    ax.set_ylim(sw_irredutivel - 0.03, sw_maxima + 0.03)
    ax.grid(True, alpha=0.3)
    ax.legend(ncol=2, fontsize=8)

    plotar_producao(resultado)


def plotar_caso_3(resultado):
    alvos = [0, 300, 750, 1250, 1800, 2500]
    tempos = resultado["tempos"]
    indices = []
    for alvo in alvos:
        indices.append(indice_tempo(tempos, alvo))

    pmin = min(np.min(resultado["pressao"][i]) for i in indices) / 1.0e6
    pmax = max(np.max(resultado["pressao"][i]) for i in indices) / 1.0e6
    if pmax - pmin < 0.1:
        pmax = pmin + 0.1

    fig, axes = plt.subplots(2, 6, figsize=(17, 7), constrained_layout=True)
    for col in range(6):
        i = indices[col]
        extent = [0, lado_2d, 0, lado_2d]

        imagem_p = axes[0, col].imshow(resultado["pressao"][i] / 1.0e6, origin="lower", extent=extent, vmin=pmin, vmax=pmax, cmap="viridis", aspect="equal")
        imagem_sw = axes[1, col].imshow(resultado["saturacao"][i], origin="lower", extent=extent, vmin=sw_irredutivel, vmax=sw_maxima, cmap="plasma", aspect="equal")

        axes[0, col].set_title("Pressão\nt = " + str(alvos[col]) + " dias", fontsize=12)
        axes[1, col].set_title("Saturação de água\nt = " + str(alvos[col]) + " dias", fontsize=12)

        inj = resultado["injetor"]
        prod = resultado["produtor"]
        x_inj = (inj[1] + 0.5) * resultado["dx"]
        y_inj = (inj[0] + 0.5) * resultado["dy"]
        x_prod = (prod[1] + 0.5) * resultado["dx"]
        y_prod = (prod[0] + 0.5) * resultado["dy"]

        for linha in range(2):
            axes[linha, col].plot(x_inj, y_inj, "^", color="deepskyblue", markeredgecolor="black")
            axes[linha, col].plot(x_prod, y_prod, "o", color="white", markeredgecolor="black")
            axes[linha, col].set_xlabel("x (m)")
            if col == 0:
                axes[linha, col].set_ylabel("y (m)")

    fig.colorbar(imagem_p, ax=axes[0, :], shrink=0.85, label="Pressão (MPa)")
    fig.colorbar(imagem_sw, ax=axes[1, :], shrink=0.85, label="Saturação de água")
    fig.suptitle("Caso 3 - Evolução da pressão e saturação")

    plotar_producao(resultado)


# Execução dos três casos:
def main():
    print("Simulando Caso 1: deslocamento pistão...")
    caso1 = simular_caso_1d("pistao", "Caso 1 - Deslocamento pistão")
    plotar_caso_1d(caso1)

    print("Simulando Caso 2: Buckley-Leverett com Corey...")
    caso2 = simular_caso_1d("corey", "Caso 2 - Buckley-Leverett Corey")
    plotar_caso_1d(caso2)

    print("Simulando Caso 3: meio domínio Five-Spot...")
    caso3 = simular_caso_3()
    plotar_caso_3(caso3)

    plt.show()
    
    print("Concluído.")


if __name__ == "__main__":
    main()
