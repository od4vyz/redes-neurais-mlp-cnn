# Davi Lima de Oliveira - 15648741

import numpy as np
from itertools import product
import os, time, string

# np.set_printoptions(threshold=1000, linewidth=75)
np.set_printoptions(threshold=np.inf, linewidth=np.inf, suppress=True)

# ======================================== FUNCOES METRICAS ========================================
# ------------------------- Etapa de Treinamento -------------------------
def tanh(y_in):
    """Funcao de ativacao. Encapsulamento da Tangente Hiperbolica."""
    # A Tangente Hiperbolica foi escolhida como funcao de ativacao devido ao carater do problema, que ja esta modelado em escala bipolar [-1, 1]. 
    # A utilizacao de metodo ja existente no NumPy foi considerada necessaria devido a protecao contra overflow numerico existente para a funcao
    return np.tanh(y_in)

def derivada_tanh(y):
    """Calculo da derivada da funcao de ativacao."""
    # A ser utilizada no algoritmo de backpropagation. Recebe a saida ja ativada do neuronio
    return 1 - (y**2)

def mse(t, y):
    """Calculo de Erro Quadratico Medio"""
    # A ser utilizada no algoritmo de treinamento e validacao da rede.
    # Recebe a saida esperada e a saida real dos neuronios
    return np.mean((t - y)**2)

# ------------------------- Etapa de Teste -------------------------
def calcular_acuracia(T_teste, Y):
    """Calcula a taxa de acerto global comparando as classes esperadas e previstas."""
    # Decisao competitiva: extrai o indice do neuronio de maior ativacao continua (escala [-1, 1]) como classe vencedora (0 a 25)
    T_classes = np.argmax(T_teste, axis=1)
    Y_classes = np.argmax(Y, axis=1)
    
    # Compara vetorizadamente as predicoes com o gabarito One-Hot bipolar e calcula a media global de acertos
    acertos = T_classes == Y_classes
    acuracia = np.mean(acertos)

    return acuracia

def matriz_confusao(T_teste, Y):
    """Gera a matriz de confusao cruzando as classes esperadas com as previstas."""
    # Converte as codificacoes One-Hot bipolares em indices discretos de classe (A=0 ... Z=25) via argmax
    T_classes = np.argmax(T_teste, axis=1)
    Y_classes = np.argmax(Y, axis=1)

    n_classes = T_teste.shape[1]
    matriz = np.zeros((n_classes, n_classes), dtype=int)

    # Mapeia a distribuicao de acertos (diagonal principal) e confusoes entre pares de caracteres (linhas = real, colunas = previsto)
    for i in range(T_classes.shape[0]):
        matriz[T_classes[i]][Y_classes[i]] += 1

    return matriz

# ======================================== FUNCOES AUXILIARES (I/O) ========================================
def carregar_dados(usar_autoral=False):
    """Carrega o dataset, embaralha as amostras e divide em treino, validacao e teste."""
    rng = np.random.default_rng(42)
    
    # Salva os caminhos dos arquivos a serem carregados
    base_entradas = os.path.join(os.path.dirname(os.path.abspath(__file__)), "entradas")
    path_entrada = os.path.join(base_entradas, "X.npy")
    path_classes = os.path.join(base_entradas, "Y_classe.npy")

    # Carrega todo o conjunto de dados em memoria
    dados_entrada_4d = np.load(path_entrada)
    dados_entrada = dados_entrada_4d.reshape(dados_entrada_4d.shape[0], -1) # remodela os dados de entrada para duas dimensões
    dados_classes = np.load(path_classes)

    # Divide o conjunto, mantendo apenas os dados a serem usados na etapa de treinamento
    entrada = dados_entrada[:-130, :]
    classes = dados_classes[:-130, :]

    # Redistribui os dados aleatoriamente para diminuir o fator de subrepresentacao de classes ao dividir o conjunto em treino e validacao
    permuta = rng.permutation(len(entrada))

    entrada = entrada[permuta]
    classes =  classes[permuta]

    # Delimita qual parte de cada conjunto sera utilizada em cada fase do algoritmo
    X_treino, T_treino = entrada[:-246, :], classes[:-246, :] # Aproximadamente 80% para treino
    X_validacao, T_validacao = entrada[-246:, :], classes[-246:, :] # Aproximadamente 20% para validação

    # Define o conjunto de teste (oficial ou autoral)
    if usar_autoral:
        path_autoral = os.path.join(base_entradas, "X_autoral.npy")
        dados_autoral_4d = np.load(path_autoral)
        dados_autoral = dados_autoral_4d.reshape(dados_autoral_4d.shape[0], -1)
        X_teste = dados_autoral[-130:, :] # Os 130 ultimos padroes autorais para teste cego
    else:
        X_teste = dados_entrada[-130:, :] # Os 130 ultimos padroes oficiais, contendo ruidos para teste

    T_teste = dados_classes[-130:, :]

    return X_treino, T_treino, X_validacao, T_validacao, X_teste, T_teste

def caminho_saida(tipo_saida, rede, sufixo=""):
    """Cria a pasta de saida e retorna o caminho completo do arquivo."""
    if rede.id is not None:
        # Direciona execucoes do Grid Search para subpasta numerada
        path_saida = os.path.join(os.path.dirname(os.path.abspath(__file__)), "saidas", "calibracao", f"{rede.id:03d}_z{rede.n_escondida}_a{str(rede.alpha).replace('.', '')}_p{rede.paciencia}_w{str(rede.high_pesos).replace('.', '')}{sufixo}")
    else:
        # Direciona testes avulsos para a raiz de saidas
        path_saida = os.path.join(os.path.dirname(os.path.abspath(__file__)), "saidas", f"z{rede.n_escondida}_a{str(rede.alpha).replace('.', '')}_p{rede.paciencia}_w{str(rede.high_pesos).replace('.', '')}{sufixo}")
    
    os.makedirs(path_saida, exist_ok=True)

    arquivo = os.path.join(path_saida, f"{tipo_saida}.txt")

    return arquivo

def escrever_txt(caminho_arquivo, conteudo):
    """Grava o texto formatado no arquivo de destino."""
    with open(caminho_arquivo, "w", encoding="utf-8") as f:
        f.write(conteudo)

def registrar_inicializacao(rede, sufixo=""):
    """Salva os hiperparametros e os pesos iniciais da rede em arquivos de texto."""
    # Define os arquivos
    caminho_hiperparametros = caminho_saida("hiperparametros", rede, sufixo)
    caminho_pesos_iniciais = caminho_saida("pesos_iniciais", rede, sufixo)

    # Define o conteudo a ser registrado
    hiperparametros = f"========== Hiperparametros de Arquitetura e Inicialização ==========\nNeuronios de entrada: {rede.n_entrada}\nNeuronios escondidos: {rede.n_escondida}\nNeuronios de saida: {rede.n_saida}\nIntervalo de inicialização dos pesos: [{rede.low_pesos}, {rede.high_pesos}]\nSeed geradora: {rede.seed}\nTaxa de Aprendizado (alpha): {rede.alpha}\nMáximo de Épocas: {rede.max_epocas}\nErro mínimo aceitável: {rede.erro_minimo}\nPaciência: {rede.paciencia}"

    pesos_iniciais = f"========== Pesos iniciais da camada escondida (com Bias) ==========\n{rede.v0_inicial}, {rede.V_inicial}\n\n========== Pesos iniciais da camada de saída (com Bias) ==========\n{rede.w0_inicial}, {rede.W_inicial}\n"

    # Registra o conteudo
    escrever_txt(caminho_hiperparametros, hiperparametros) 
    escrever_txt(caminho_pesos_iniciais, pesos_iniciais) 

def registrar_treino(rede, sufixo=""):
    """Exporta os pesos finais e os historicos de erro de treino e validacao."""
    # Define os arquivos    
    caminho_pesos_finais = caminho_saida("pesos_finais", rede, sufixo)
    caminho_erro_treino = caminho_saida("erros_treino", rede, sufixo)
    caminho_erro_validacao = caminho_saida("erros_validacao", rede, sufixo)

    # Define o conteudo a ser registrado
    pesos_finais = f"========== Pesos finais da camada escondida (com Bias) ==========\n{rede.v0}, {rede.V}\n\n========== Pesos finais da camada de saída (com Bias) ==========\n{rede.w0}, {rede.W}\n"

    # Registra o conteudo
    escrever_txt(caminho_pesos_finais, pesos_finais) 
    np.savetxt(caminho_erro_treino, rede.erros_treino, fmt="%.10f")
    np.savetxt(caminho_erro_validacao, rede.erros_validacao, fmt="%.10f")
    # Salva os pesos em formato binario para permitir testes futuros sem retreinar
    caminho_pesos_npz = os.path.join(os.path.dirname(caminho_pesos_finais), "pesos.npz")
    np.savez(caminho_pesos_npz, v0=rede.v0, V=rede.V, w0=rede.w0, W=rede.W)

def registrar_metricas(rede, matriz, mse, acuracia, tempo, Y_teste, T_teste, sufixo=""):
    """Registra as metricas de desempenho, a matriz de confusao e as saidas do teste."""
    # Define os arquivos    
    caminho_resultados = caminho_saida("resultados_teste", rede, sufixo)
    caminho_saidas = caminho_saida("saidas_teste", rede, sufixo)
    caminho_matriz = caminho_saida("matriz_confusao", rede, sufixo)

    # Define o conteudo a ser registrado
    resultados = f"========== Resultados ==========\nErro Quadrático Médio: {mse}\nAcurácia: {acuracia} | {acuracia:.2%}\nÉpocas executadas: {len(rede.erros_treino)}\nMelhor Época: {rede.melhor_epoca}\nTempo de treinamento: {tempo:.6f} segundos"

    saidas_produzidas = []
    for i in range(Y_teste.shape[0]):
        conteudo = f"X {i}: | T: {np.argmax(T_teste[i])} ({string.ascii_uppercase[np.argmax(T_teste[i])]}) | Y: {np.argmax(Y_teste[i])} ({string.ascii_uppercase[np.argmax(Y_teste[i])]})| Saídas: {np.round(Y_teste[i], 4)}\n"
        saidas_produzidas.append(conteudo)

    # Registra o conteudo
    escrever_txt(caminho_resultados, resultados)  
    escrever_txt(caminho_saidas, "".join(saidas_produzidas))
    np.savetxt(caminho_matriz, matriz, fmt="%2d")

def registrar_calibracao(historico_arquiteturas):
    """Ordena os resultados da calibracao pela acuracia de validacao e salva o resumo em arquivo."""
    # Ordena as arquiteturas da maior para a menor acuracia de validacao
    historico_ranqueado = sorted(historico_arquiteturas, key=lambda x: x["acuracia_validacao"], reverse=True) 

    # Monta o cabecalho formatado do arquivo de resumo
    cabecalho = (
        f"{'id':>4} {'n_escondida':>13} {'alpha':>8} {'w':>8} {'paciencia':>11} "
        f"{'mse_validacao':>15} {'acc_validacao':>15} {'acc_teste':>11} "
        f"{'melhor_epoca':>14} {'tempo':>10}"
    )
    ranking = [cabecalho]

    # Monta as linhas alinhadas da tabela de resultados
    for item in historico_ranqueado:
        linha = (
            f"{item['id']:>4} "
            f"{item['n_escondida']:>13} "
            f"{item['alpha']:>8.4f} "
            f"{item['pesos_iniciais']:>8.4f} "
            f"{item['paciencia']:>11} "
            f"{item['mse_validacao']:>15.4f} "
            f"{item['acuracia_validacao']:>15.4f} "
            f"{item['acuracia_teste']:>11.4f} "
            f"{item['melhor_epoca']:>14} "
            f"{item['tempo_treinamento']:>10.4f}"
        )
        
        ranking.append(linha)
    resumo = "\n".join(ranking)

    path_saida = os.path.join(os.path.dirname(os.path.abspath(__file__)),"saidas", "resumo_calibracao.txt")
    escrever_txt(path_saida, resumo)

def ler_parametro(mensagem, padrao, tipo=float):
    """Auxiliar para leitura de hiperparametros no terminal com valor padrao."""
    entrada = input(f"{mensagem} [{padrao}]: ").strip()
    return tipo(entrada) if entrada else padrao

# ======================================== MULTILAYER PERCEPTRON ========================================
class MLP:
    def __init__(self, n_entrada, n_escondida, n_saida, alpha, max_epocas, erro_minimo, paciencia, seed=67, low_pesos=-0.5, high_pesos=0.5, id=None):
        """Inicializa a arquitetura e os hiperparametros do MLP"""
        self.n_entrada = n_entrada # Numero de valores de entrada recebidos
        self.n_escondida = n_escondida # Numero de neuronios na camada escondida
        self.n_saida = n_saida # Numero de neuronios de saida
        self.alpha = alpha # Taxa de aprendizado
        self.max_epocas = max_epocas # Maximo de epocas a serem executadas
        self.erro_minimo = erro_minimo # Erro minimo aceitavel para interromper o treinamento
        self.paciencia = paciencia # Limite de epocas sem reducao de erro (parada antecipada)

        self.seed = seed
        self.rng = np.random.default_rng(self.seed) # Gerador de valores aleatorios para inicializar os pesos

        # Inicializando as matrizes de peso e os bias
        self.low_pesos = low_pesos
        self.high_pesos = high_pesos
        self.v0 = self.rng.uniform(low=low_pesos, high=high_pesos, size=(self.n_escondida,)) # Array de pesos do bias da camada escondida
        self.V = self.rng.uniform(low=low_pesos, high=high_pesos, size=(self.n_entrada, self.n_escondida)) # Matriz de pesos V dos neuronios da camada escondida

        self.w0 = self.rng.uniform(low=low_pesos, high=high_pesos, size=(self.n_saida,)) # Array de pesos do bias da camada de saida
        self.W = self.rng.uniform(low=low_pesos, high=high_pesos, size=(self.n_escondida, self.n_saida)) # Matriz de pesos W dos neuronios da camada de saida

        # Salva os valores inicias para gerar os logs posteriormente
        self.v0_inicial = self.v0.copy()
        self.V_inicial = self.V.copy()
        self.w0_inicial = self.w0.copy()
        self.W_inicial = self.W.copy()

        self.erros_treino = []
        self.erros_validacao = []

        self.melhor_epoca = 0

        self.id = id

    def feedforward(self, x):
        """Propaga a entrada e retorna as ativacoes da camada"""
        # Camada escondida: calcula o potencial de ativacao (combinacao linear x @ V somada ao bias v0, que desloca o limiar de disparo)
        z_in = self.v0 + (x @ self.V)
        # Aplica a nao linearidade (tanh), permitindo a rede extrair caracteristicas para problemas nao linearmente separaveis
        z = tanh(z_in)

        # Camada de saida: projeta as ativacoes ocultas z nos 26 neuronios de classe via pesos W e bias w0
        y_in = self.w0 + (z @ self.W)
        # Mapeia a resposta final para o intervalo bipolar [-1, 1]
        y = tanh(y_in)

        return z, y

    def backpropagation(self, x, z, y, t):
        """Calcula os gradientes de erro e ajusta os pesos e bias da rede."""
        # Regra da Cadeia na saida: multiplica o erro bruto (t - y) pela derivada da funcao de ativacao no ponto de operacao
        delta_k = (t - y) * derivada_tanh(y) 
        # Regra Delta Generalizada (Gradiente Descendente): calcula o passo de ajuste proporcional a taxa de aprendizado alpha e ao produto externo entre entrada e gradiente
        correcao_w = self.alpha * np.outer(z, delta_k)
        correcao_w0 = self.alpha * delta_k

        # Retropropagacao do erro: distribui o gradiente da saida para os neuronios ocultos proporcionalmente aos pesos sinapticos (W transposta)
        delta_in_j = delta_k @ self.W.T 
        # Regra da Cadeia na camada escondida: pondera o erro retropropagado pela sensibilidade da ativacao oculta (derivada_tanh(z))
        delta_j = delta_in_j * derivada_tanh(z) 
        # Calcula as matrizes de correcao dos pesos sinapticos V e do vetor de bias v0
        correcao_v = self.alpha * np.outer(x, delta_j)
        correcao_v0 = self.alpha * delta_j

        # Atualizacao sinaptica: aplica os incrementos na direcao oposta ao gradiente do erro quadratico medio
        self.w0 += correcao_w0
        self.W += correcao_w
        self.v0 += correcao_v0
        self.V += correcao_v

    def treinamento(self, X_treino, T_treino, X_validacao, T_validacao, parada_antecipada=True):
        """Executa o loop de treinamento da rede com validacao e parada antecipada."""
        epoca = 0 # reinicializa a contagem de epocas
        mse_epoca = np.inf
        menor_erro = np.inf # Armazena o menor erro de validacao obtido ate o momento
        contador_paciencia = 0 # Contador de epocas sem melhoria na fase de validacao

        self.melhor_epoca = 0
        melhor_v0 = self.v0.copy()
        melhor_V = self.V.copy()
        melhor_w0 = self.w0.copy()
        melhor_W = self.W.copy()

        self.erros_treino = []
        self.erros_validacao = []

        # Laco de treinamento. Roda ate atingir o limite de epocas e, se parada antecipada ativa, nao atingir o erro minimo nem esgotar a paciencia
        while epoca < self.max_epocas and (not parada_antecipada or (mse_epoca > self.erro_minimo and contador_paciencia < self.paciencia)):
            epoca += 1 
            erros_treino = 0

            # Randomiza a ordem dos padroes a cada nova epoca para evitar que a rede vicie na sequencia dos dados
            permuta = self.rng.permutation(len(X_treino)) # Gera a ordem aleatoria de indices
            X_treino = X_treino[permuta]
            T_treino = T_treino[permuta]

            for i in range(X_treino.shape[0]):
                z_treino, y_treino = self.feedforward(X_treino[i])
                self.backpropagation(X_treino[i], z_treino, y_treino, T_treino[i])
                erros_treino += mse(T_treino[i], y_treino)

            mse_epoca = erros_treino / X_treino.shape[0]
            self.erros_treino.append(mse_epoca)

            # Fase de validacao da rede: avalia a capacidade de generalizacao em dados ineditos sem atualizar pesos
            z, y = self.feedforward(X_validacao)
            mse_validacao = mse(T_validacao, y)
            self.erros_validacao.append(mse_validacao)

            # Criterio de Parada Antecipada: monitora o menor erro de validacao para detectar o inicio de overfitting
            if mse_validacao < menor_erro:
                menor_erro = mse_validacao
                contador_paciencia = 0
                self.melhor_epoca = epoca

                # Armazena o snapshot dos pesos no ponto de maior generalizacao da rede
                melhor_v0 = self.v0.copy()
                melhor_V = self.V.copy()
                melhor_w0 = self.w0.copy()
                melhor_W = self.W.copy()
            else:
                # Incrementa o contador de estagnacao caso o erro de validacao nao reduza
                contador_paciencia += 1

        if parada_antecipada:
            # Restaura os melhores pesos encontrados na validacao, descartando ajustes excessivos (overfitting) das epocas finais
            self.v0 = melhor_v0
            self.V = melhor_V
            self.w0 = melhor_w0
            self.W = melhor_W
        
def executar(self, X):
        """Aplica as entradas na rede treinada e retorna as saidas produzidas."""
        # Realiza exclusivamente a passagem direta (feedforward) sem retropropagacao, retornando apenas o vetor de ativacao da camada de saida
        y = self.feedforward(X)[1]

        return y

# ======================================== CALIBRACAO DA REDE ========================================
def executar_calibracao(X_treino, T_treino, X_validacao, T_validacao, X_teste, T_teste, hiperparametros):
    """Executa a busca em grade sobre os hiperparametros e calcula as metricas de cada arquitetura."""
    arquitetura = 0 # Contador Id dos experimentos
    inicio_calibracao = time.perf_counter()

    # Hiperparametros a serem testados 
    historico_arquiteturas = []

    # Iteracao sobre todas as combinacoes possiveis da grade de hiperparametros
    for n_escondida, alpha, w, paciencia in product(hiperparametros["n_escondidas"], hiperparametros["alphas"], hiperparametros["pesos_iniciais"], hiperparametros["paciencias"]):
        arquitetura += 1

        print(f"Executando combinação {arquitetura} | z = {n_escondida} | a = {alpha} | w = {w} | p = {paciencia} | Tempo decorrido: {time.perf_counter()-inicio_calibracao:.4f}")

        rede = MLP(X_treino.shape[1], n_escondida, T_treino.shape[1], alpha, 5000, 0.01, paciencia, low_pesos=-w, high_pesos=w, id=arquitetura)
        registrar_inicializacao(rede)

        inicio = time.perf_counter()
        rede.treinamento(X_treino, T_treino, X_validacao, T_validacao)
        tempo_treinamento = time.perf_counter() - inicio
        registrar_treino(rede)

        # Avaliacao da rede nos conjuntos de validacao com os melhores pesos
        Y_validacao = rede.executar(X_validacao)
        mse_validacao = mse(T_validacao, Y_validacao)
        acuracia_validacao = calcular_acuracia(T_validacao, Y_validacao)

        # Avaliacao da rede nos conjuntos de teste com os melhores pesos
        Y_teste = rede.executar(X_teste)
        matriz = matriz_confusao(T_teste, Y_teste)
        mse_teste = mse(T_teste, Y_teste)
        acuracia_teste = calcular_acuracia(T_teste, Y_teste)

        registrar_metricas(rede, matriz, mse_teste, acuracia_teste, tempo_treinamento, Y_teste, T_teste)

        print(f"Acurácia da Combinação {arquitetura}: {acuracia_validacao:.4f}")

        historico_arquiteturas.append({
            "id": arquitetura,
            "n_escondida": n_escondida,
            "alpha": alpha,
            "pesos_iniciais": w,
            "paciencia": paciencia,
            "mse_validacao": mse_validacao,
            "acuracia_validacao": acuracia_validacao,
            "acuracia_teste": acuracia_teste,
            "melhor_epoca": rede.melhor_epoca,
            "tempo_treinamento": tempo_treinamento
            })

    registrar_calibracao(historico_arquiteturas)

def executar_treino(X_treino, T_treino, X_validacao, T_validacao, X_teste, T_teste, hiperparametros, parada_antecipada=True, sufixo=""):
    inicio_execucao = time.perf_counter()
    w = hiperparametros["w"]

    # Etapa de inicializacao da rede e registro dos parametros iniciais
    print("Inicializando rede.")
    rede = MLP(
        X_treino.shape[1],
        hiperparametros["n_escondida"],
        T_treino.shape[1],
        hiperparametros["alpha"],
        hiperparametros["max_epocas"],
        hiperparametros["erro_minimo"],
        hiperparametros["paciencia"],
        low_pesos=-w,
        high_pesos=w
    )

    print("Registrando hiperparâmetros e pesos iniciais.")
    registrar_inicializacao(rede, sufixo)

    # Etapa de treinamento da rede
    print("Treinamento iniciado.")
    inicio_treinamento = time.perf_counter()
    rede.treinamento(X_treino, T_treino, X_validacao, T_validacao, parada_antecipada=parada_antecipada)
    tempo_treinamento = time.perf_counter() - inicio_treinamento
    print(f"Treinamento finalizado. Tempo total: {tempo_treinamento}")

    print("Registrando Pesos e Erro")
    registrar_treino(rede, sufixo)

    # Etapa de teste da rede, registrando os resultados
    print("Executando testes")
    Y_teste = rede.executar(X_teste) # Executa o teste da rede com os dados de teste 

    matriz = matriz_confusao(T_teste, Y_teste) # Gera a matriz de confusao
    mse_teste = mse(T_teste, Y_teste) # Calcula o Erro Quadratico Medio da rede
    acuracia = calcular_acuracia(T_teste, Y_teste) # Calcula a acuracia da rede

    print("Registrando resultados")
    registrar_metricas(rede, matriz, mse_teste, acuracia, tempo_treinamento, Y_teste, T_teste, sufixo)

    print(f"Execução finalizada. Tempo total: {time.perf_counter()-inicio_execucao}")

def executar_modelo(X_teste, T_teste, caminho_npz, sufixo=""):
    """Carrega os pesos de um modelo ja treinado e executa apenas a avaliacao no conjunto de teste."""
    dados_pesos = np.load(caminho_npz)
    n_escondida = dados_pesos["V"].shape[1]

    # Instancia a rede apenas com a estrutura necessaria para inferencia
    rede = MLP(X_teste.shape[1], n_escondida, T_teste.shape[1], alpha=0.0, max_epocas=0, erro_minimo=0.0, paciencia=0)
    rede.v0 = dados_pesos["v0"]
    rede.V = dados_pesos["V"]
    rede.w0 = dados_pesos["w0"]
    rede.W = dados_pesos["W"]

    print("Executando inferência nos dados de teste...")
    inicio = time.perf_counter()
    Y_teste = rede.executar(X_teste)
    tempo_teste = time.perf_counter() - inicio

    matriz = matriz_confusao(T_teste, Y_teste)
    mse_teste = mse(T_teste, Y_teste)
    acuracia = calcular_acuracia(T_teste, Y_teste)

    print(f"Resultados no Teste -> MSE: {mse_teste:.4f} | Acurácia: {acuracia:.2%} | Tempo: {tempo_teste:.4f}s")
    registrar_metricas(rede, matriz, mse_teste, acuracia, tempo_teste, Y_teste, T_teste, sufixo)

# ======================================== CODIGO PRINCIPAL ========================================
def main():
    """Organiza a interface de controle no terminal para treino, teste isolado e calibracao."""
    print("============================================================")
    print("         MLP - RECONHECIMENTO DE CARACTERES (A-Z)           ")
    print("============================================================")
    print("1 - Treinamento e Teste Oficial (Arquitetura Campeã / Customizada)")
    print("2 - Apenas Teste (Carregar pesos treinados -> Oficial ou Autoral)")
    print("3 - Calibração de Hiperparâmetros (Grid Search)")
    opcao = input("Selecione o modo de execução [1]: ").strip() or "1"

    if opcao == "1":
        parada_antecipada = input("Utilizar parada antecipada? (s/n) [s]: ").strip().lower() != "n"

        print("\nInforme os hiperparâmetros (pressione ENTER para manter o padrão calibrado):")
        hiperparametros = {
            "n_escondida": ler_parametro("Neurônios na camada escondida", 90, int),
            "alpha": ler_parametro("Taxa de aprendizado (alpha)", 0.02, float),
            "w": ler_parametro("Limite de inicialização dos pesos (w)", 0.06, float),
            "paciencia": ler_parametro("Paciência (épocas)", 30, int),
            "max_epocas": ler_parametro("Máximo de épocas", 5000 if parada_antecipada else 1000, int),
            "erro_minimo": ler_parametro("Erro mínimo aceitável", 0.01, float),
        }

        sufixo = "" if parada_antecipada else "_sem_parada"
        X_treino, T_treino, X_validacao, T_validacao, X_teste, T_teste = carregar_dados(usar_autoral=False)
        print("\nDataset oficial carregado. Iniciando treinamento...")
        executar_treino(X_treino, T_treino, X_validacao, T_validacao, X_teste, T_teste, hiperparametros, parada_antecipada=parada_antecipada, sufixo=sufixo)

    elif opcao == "2":
        usar_autoral = input("Testar no conjunto autoral (X_autoral.npy)? (s/n) [s]: ").strip().lower() != "n"
        padrao_pesos = os.path.join(os.path.dirname(os.path.abspath(__file__)), "saidas", "z90_a002_p30_w006", "pesos.npz")
        caminho_npz = input(f"Caminho do arquivo pesos.npz [{padrao_pesos}]: ").strip() or padrao_pesos

        if not os.path.exists(caminho_npz):
            print(f"Arquivo não encontrado: {caminho_npz}. Execute o modo 1 primeiro para gerar os pesos.")
            return

        sufixo = "_teste_autoral" if usar_autoral else "_teste_oficial"
        _, _, _, _, X_teste, T_teste = carregar_dados(usar_autoral=usar_autoral)
        print(f"\nConjunto de {'Teste Autoral' if usar_autoral else 'Teste Oficial'} carregado.")
        executar_modelo(X_teste, T_teste, caminho_npz, sufixo=sufixo)

    elif opcao == "3":
        X_treino, T_treino, X_validacao, T_validacao, X_teste, T_teste = carregar_dados(usar_autoral=False)
        print("\nDataset carregado. Iniciando Calibração...")

        hp_calibracao = {
            "n_escondidas": [60, 75, 90, 105, 120],
            "alphas": [0.005, 0.008, 0.01, 0.015, 0.02, 0.03],
            "pesos_iniciais": [0.06, 0.09, 0.12],
            "paciencias": [30]
        }

        executar_calibracao(X_treino, T_treino, X_validacao, T_validacao, X_teste, T_teste, hp_calibracao)
        print("Calibração finalizada.")
    else:
        print("Opção inválida.")

if __name__ == "__main__": 
    main()