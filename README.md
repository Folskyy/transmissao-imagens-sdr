# Transmissão de Imagens via SDR (AFSK sobre NBFM) com ADALM-PLUTO

Projeto final da disciplina **ECP46D — Comunicação de Dados** (UTFPR, Câmpus Toledo).  
Implementação em **Python puro** de um sistema completo de transmissão e recepção de imagens em tempo real utilizando **Rádio Definido por Software (SDR)** com o transceptor **Analog Devices ADALM-PLUTO** em operação *full-duplex*.

---

## 1. Visão Geral e Arquitetura do Pipeline

Em vez de modular bits diretamente na fase da portadora de RF (como BPSK/QPSK, que exigem *Costas Loop* e são sensíveis a desvios de frequência entre osciladores), o sistema adota uma arquitetura em dois estágios na camada física: **AFSK (Audio Frequency-Shift Keying) sobre NBFM (Narrowband FM)**.

```text
[Imagem 64x64] ─► [Quantização 4 bits] ─► [Enquadramento + CRC-32 + FEC RS] ─► [AFSK (48 kHz)] ─► [NBFM (2,4 MHz)]
                                                                                                         │
                                                                                                         ▼ (915 MHz RF)
[Reconstrução] ◄─ [Validação CRC + RS] ◄─ [Sync Word + Bit Timing] ◄─ [Demod. AFSK] ◄─ [Demod. NBFM] ◄──┘
```

### Por que AFSK sobre NBFM?
- **Imunidade a CFO (*Carrier Frequency Offset*):** desvios de frequência entre os osciladores de TX e RX tornam-se apenas um nível DC constante após o discriminador FM, facilmente removido por filtragem/mediana, preservando as frequências exatas dos tons de áudio.
- **Limitação natural de amplitude:** o discriminador FM depende da variação de fase/frequência, tolerando variações de atenuação no canal sem exigir AGC complexo no demodulador de dados.
- **Inspeção visual e auditiva:** o sinal intermediário é áudio padrão (`48 kHz`), permitindo exportação em `.wav` para diagnóstico antes e depois do canal de RF.

---

## 2. Especificações Técnicas e Teóricas por Camada

### 2.1 Camada de Aplicação / Fonte (`image_codec.py`)
- **Imagem sintética padrão e simulação:** `64 × 64` pixels em escala de cinza (`4.096` pixels). No ensaio com Pluto, uma imagem fornecida pelo usuário mantém suas dimensões.
- **Quantização (Codificação de Fonte):** redução de 8 bits (`256` níveis) para **4 bits** (`16` níveis, via `arr >> 4`), empacotando **2 pixels por byte**.
  - Volume total bruto: **`2.048` bytes** (`32` bytes por linha) — redução de **6×** em relação a RGB 24 bits. O ensaio com Pluto permite escolher os níveis, quantizados entre 0 e 255.
  - **Degradação suave:** sem compressão entrópica (como JPEG/Huffman), erros residuais não propagam para o restante do arquivo.
- **Reconstrução e Métricas:** linhas cujos pacotes não passem no CRC são preenchidas com cinza neutro (`128`). O desempenho é avaliado por **MSE**, **MAE** e **PSNR (dB)**.

### 2.2 Camada de Enlace (`framing.py`)
- **Segmentação:** `64` bytes por pacote. A simulação de `64 × 64` usa 32 pacotes de duas linhas. No ensaio com Pluto, os pixels são empacotados na ordem de leitura da imagem e a contagem depende das dimensões e dos níveis.
- **Estrutura de cada quadro transmitido:**

| Campo | Tamanho | Função |
| :--- | :---: | :--- |
| Preâmbulo (`0x55 × 4`) | 4 bytes (32 bits) | Sequência alternada `0101...` para estabilização |
| Palavra de Sincronismo (`0xD391`) | 2 bytes (16 bits) | Alinhamento exato de início de quadro |
| Cabeçalho (`seq_id`, `total_packets`) | 4 bytes | Identificação (`uint16` big-endian) para remontagem |
| *Payload* | 64 bytes | Pixels quantizados |
| `CRC-32` | 4 bytes | Detecção de erros residuais sobre cabeçalho + *payload* |
| Paridade FEC (`Reed-Solomon`) | 16 bytes | Correção de até **8 bytes errados por pacote** (`nsym=16`) |
| Intervalo (*gap*) | 16 bits (2 bytes) | Separação entre quadros consecutivos |

- **Sincronização de quadro (sem handshake bidirecional):** a comunicação é **simplex** (unidirecional). O receptor realiza correlação de Hamming deslizante (`np.correlate` em representação bipolar `-1/+1`) buscando `0xD391` com tolerância de até `1` bit errado (`max_sync_bit_errors = 1`).

### 2.3 Camada Física — Modulação AFSK (`modem.py`)
- **Taxa de amostragem de áudio ($F_{s,\text{áudio}}$):** `48.000 Hz`.
- **Taxa de bits ($R_b$):** `2.400 bps` $\implies$ `sps = 20` amostras por bit.
- **Tons ortogonais (CPFSK em banda de áudio):**
  - Bit `1` (*Mark*): $f_1 = 2.400\text{ Hz}$ (1 ciclo completo por período de bit $T_b$).
  - Bit `0` (*Space*): $f_0 = 4.800\text{ Hz}$ (2 ciclos completos por período de bit $T_b$).
  - A fase é acumulada continuamente ($\phi[n] = \sum 2\pi f[n] / F_{s,\text{áudio}}$), evitando descontinuidades espectrais.
- **Demodulação AFSK e Recuperação de Sincronismo de Bit:**
  1. Filtro passa-banda Butterworth de 4ª ordem para rejeitar ruído fora da faixa dos tons e eventuais desvios DC.
  2. Correlatores casados em quadratura sobre janela de `sps` amostras para $f_1$ e $f_0$, gerando a métrica de decisão $d[n] = |E_1[n]| - |E_0[n]|$.
  3. **Sincronização de símbolo:** avalia todas as `20` fases candidatas ($k \in [0, 19]$) e seleciona o deslocamento com maior abertura média $|d[k + i\cdot\text{sps}]|$ (máxima abertura do diagrama de olho).

### 2.4 Camada Física — Modulação NBFM em Banda Base I/Q (`modem.py`)
- **Taxa de amostragem de RF ($F_{s,\text{RF}}$):** `2.400.000 Hz` (`2,4 MSPS`, razão inteira $50\times$ sobre `48 kHz`).
- **Desvio máximo de frequência ($\Delta f$):** `±10.000 Hz`.
- **Modulação TX:** reamostragem polifásica (`resample_poly`, $50\times$) e modulação em fase complexa:
  $$x_{\text{IQ}}[n] = \exp\left(j \cdot 2\pi \Delta f \sum_{k=0}^{n} \frac{m[k]}{F_{s,\text{RF}}}\right)$$
- **Demodulação RX (2 estágios):**
  1. Decimação `2,4 MHz → 240 kHz` (fator `10`) seguida de filtro passa-baixa Butterworth de 4ª ordem em `±25 kHz` (rejeição de ruído fora do canal NBFM).
  2. Discriminador FM por diferença de fase instantânea: $\hat{f}[n] = \frac{F_{s,\text{IF}}}{2\pi} \arg(x[n]\cdot x^*[n-1])$.
  3. Remoção de CFO via subtração da mediana de $\hat{f}[n]$ e normalização por $\Delta f$.
  4. Decimação `240 kHz → 48 kHz` (fator `5`).

### 2.5 Interface com Hardware SDR (`run_pluto_image.py`, `test_pluto_rf.py`)
- **Dispositivo:** Analog Devices **ADALM-PLUTO Rev.C** (`Z7010-AD9364`), conectado via USB/RNDIS (`ip:192.168.2.1`).
- **Frequência central padrão:** `915 MHz` (banda ISM).
- **Operação *full-duplex*:** threads concorrentes (`tx_worker` e `rx_worker`) utilizando blocos de `240.000` amostras (`100 ms` por buffer). O transmissor envia `0,3 s` de portadora pura antes e depois dos quadros para estabilização dos buffers e PLL.

---

## 3. Estrutura do Repositório

- `image_codec.py`: geração/leitura, quantização 4/8 bits, empacotamento, reconstrução e métricas (MSE/PSNR/MAE).
- `framing.py`: segmentação em pacotes, cabeçalho, `CRC-32`, FEC Reed-Solomon e sincronizador por `SYNC_WORD`.
- `modem.py`: modulador/demodulador AFSK e NBFM em Python puro + exportação `.wav`.
- `test_pluto_rf.py`: teste de link físico (tom de `+100 kHz` em `915 MHz`) com plot de espectro FFT e medida de SNR.
- `run_simulation.py`: validação completa em canal simulado (AWGN + CFO).
- `run_pluto_image.py`: transmissão e recepção real da imagem via ADALM-PLUTO.
- `requirements.txt`: dependências Python (`pylibiio<1.0` fixado para compatibilidade com `libiio0 0.25`).

---

## 4. Instalação e Execução (Ubuntu 24.04)

### Dependências do sistema e ambiente Python
```bash
sudo apt update && sudo apt install -y libiio0 libiio-utils
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

### 1. Teste básico de RF no ADALM-PLUTO
```bash
.venv/bin/python test_pluto_rf.py
```

### 2. Validação em simulação (AWGN + CFO)
```bash
.venv/bin/python run_simulation.py
```

### 3. Transmissão e recepção real de imagem no ADALM-PLUTO
```bash
# Usando imagem de teste gerada automaticamente:
.venv/bin/python run_pluto_image.py

# Usando uma imagem própria e ajustando ganhos:
.venv/bin/python run_pluto_image.py --image caminho/para/imagem.png --freq 915e6 --tx-gain -30 --rx-gain 15
```

---

### 4. Teste com um único Pluto na resolução original

Conecte uma antena à porta TX e outra à porta RX do mesmo ADALM-PLUTO. Use a frequência autorizada para o ensaio. O comando abaixo usa 920 MHz como exemplo.

```bash
.venv/bin/python run_pluto_image.py --freq 920000000 --tx-gain -30 \
  --image "$HOME/Pictures/xbox-icon.jpg" --niveis 16 --saida xbox-recebida.png
```

O Pluto transmite e recebe no mesmo ensaio. O programa usa as dimensões da imagem de entrada para remontar os pixels recebidos e salva o PNG nessas dimensões. Use `--niveis 2` para preto e branco puro ou `--niveis 16` para usar 16 tons. Pixels de pacotes perdidos aparecem em cinza neutro.

A transmissão usa cargas de 64 bytes e até 16 pacotes por rajada. O número de bits por pixel é o menor necessário para representar os tons escolhidos. O terminal informa o tempo estimado no ar antes de configurar o Pluto e, ao fim, mostra a perda de pacotes e o erro em relação à referência quantizada. O processamento entre as rajadas acrescenta tempo ao ensaio. O arquivo `pluto_results.png` compara a referência com a imagem recebida. Os WAVs reúnem o áudio das rajadas.

### 5. Teste da conversão em escala de cinza com a resolução original

Na pasta do projeto, instale o Pillow no ambiente Python e converta a imagem:

```bash
.venv/bin/python -m pip install Pillow
.venv/bin/python preparar_imagem.py foto.jpg foto-cinza.png --niveis 16
.venv/bin/python preparar_imagem.py foto.jpg foto-pb.png --niveis 2
```

No PowerShell, use `.\.venv\Scripts\python.exe` no lugar de `.venv/bin/python`. Se ainda não tiver o ambiente virtual, crie-o com `python -m venv .venv`.

O comando mantém a largura e a altura da entrada, inclusive para dimensões ímpares. A opção `--niveis` aceita de 2 a 256. Use 2 para obter somente preto e branco ou 256 para manter a escala de cinza completa de 8 bits. A saída PNG preserva os níveis escolhidos, distribuídos entre 0 (preto) e 255 (branco). O comando exibe as dimensões do resultado no terminal.

---

### 6. Simulação de erros no limite do Reed–Solomon

Execute com a imagem sintética ou com uma imagem própria. A simulação usa os mesmos empacotamento, Reed–Solomon, CRC-32 e remontagem do ensaio com Pluto. Os erros são aplicados ao fluxo de bits que entra no decodificador de pacotes. A imagem mantém as dimensões originais.

```bash
.venv/bin/python simular_fec.py
.venv/bin/python simular_fec.py --image "$HOME/Pictures/xbox-icon.jpg" --niveis 16 --saida resultados-fec-xbox
```

Com 16 bytes de paridade, o Reed–Solomon garante corrigir até 8 bytes errados por pacote quando as posições dos erros são desconhecidas. A simulação inverte **um único bit em cada byte sorteado** na parte protegida de pacotes alternados. Usa quatro condições, com 0, 7, 8 e 9 erros por pacote afetado. A semente padrão é 42 e os cenários reutilizam as mesmas posições até o limite de cada condição. O preâmbulo, o sincronismo e o intervalo entre pacotes ficam fora do sorteio. [Reed–Solomon](https://pypi.org/project/reedsolo/)

A pasta de saída contém a referência quantizada, o PNG reconstruído de cada condição e `metricas.csv`. O relatório mede a BER antes da correção sobre os bits dos blocos Reed–Solomon, incluindo dados e paridade. As métricas da imagem comparam a reconstrução à referência quantizada.

- **0, 7 e 8 erros** devem produzir reconstrução idêntica à referência, com MSE e MAE iguais a zero e PSNR infinito.
- **9 erros** ultrapassam a garantia de correção. Pacotes reprovados pelo decodificador ou pelo CRC deixam cinza neutro na imagem. Compare as métricas e as regiões perdidas com as outras condições.

---

## 5. Resultados Validados

- **Teste físico de RF (`test_pluto_rf.py` em `915 MHz`, ganho TX `-20 dB`, RX `30 dB`):**
  - Pico detectado em `+99,98 kHz` (esperado `+100,0 kHz`), SNR medida de **`98,61 dB`**, sem saturação do ADC (`631 / 2048`).
- **Simulação (`run_simulation.py` com `SNR = -5,0 dB` e `SNR = +3,0 dB` + `CFO = +3,5 kHz`):**
  - **`32 / 32` pacotes válidos** (`0` falhas, `PSNR = inf dB`).
- **Transmissão real no ar (`run_pluto_image.py` em `915 MHz`, duração `10,90 s`):**
  - **`32 / 32` pacotes válidos** (`0` perdidos, `0` falhas RS/CRC, **`PSNR = inf dB`**, `MSE = 0,00`).
  - Artefatos gerados: `pluto_results.png`, `pluto_tx_audio.wav` e `pluto_rx_audio.wav`.

Veja o [resultado da simulação](docs/resultados/sim_results.png) e um [exemplo de espectro medido no ADALM-PLUTO](docs/resultados/test_pluto_rf_spectrum.png).
