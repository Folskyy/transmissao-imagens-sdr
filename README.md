# Transmissão de Imagens via SDR (AFSK sobre NBFM) com ADALM-PLUTO

Projeto final da disciplina **ECP46D — Comunicação de Dados** (UTFPR, Câmpus Toledo).  
Implementação em **Python puro** de um sistema completo de transmissão e recepção de imagens em tempo real utilizando **Rádio Definido por Software (SDR)** com o transceptor **Analog Devices ADALM-PLUTO** em operação *full-duplex*.

---

## Ensaio com duas antenas: Pluto no Linux e RTL-SDR no Windows

O PC Linux envia uma imagem pelo `transmissor.py`. O PC Windows recebe pelo `receptor.py`, reconstrói o PNG e registra a perda de pacotes. Ligue uma antena compatível à porta **TX** do Pluto e outra à entrada do **RTL-SDR RTL2838UHIDIR**. Comece a curta distância, com as duas antenas na mesma polarização.

### Obter os scripts nos dois computadores

Em uma instalação nova, use estes comandos no terminal do Linux ou no PowerShell:

```sh
git clone --branch teste/enlace-dois-plutos --single-branch https://github.com/Folskyy/transmissao-imagens-sdr.git sdr-alcance
cd sdr-alcance
```

Se a pasta `sdr-alcance` já existe, entre nela, execute `git switch teste/enlace-dois-plutos` e `git pull --ff-only`. Rode os comandos a seguir na raiz dessa cópia.

### Preparar o receptor no Windows

1. Conecte o RTL-SDR por USB. No [Zadig](https://zadig.akeo.ie/), abra **Options → List All Devices**, identifique o dongle pelo nome Realtek/RTL2838UHIDIR e pela **Interface 0** (pode aparecer como *Bulk-In, Interface 0*). Confira o dispositivo antes de selecionar **WinUSB** e instalar o driver. Feche o SDR# ou outro programa que esteja usando o dongle.
2. Baixe o `Release.zip` da distribuição oficial do RTL-SDR Blog para Windows. Extraia a pasta `x64` completa e mantenha as DLLs ao lado do `rtl_sdr.exe`. Guarde o caminho do executável em `$rtl`. O exemplo a seguir usa `C:\Tools\rtl-sdr\x64`. [Distribuição oficial do RTL-SDR Blog](https://github.com/rtlsdrblog/rtl-sdr-blog/releases/tag/V1.4.1)
3. Com Python 3.12 de 64 bits instalado, execute no PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-rx-windows.txt
$rtl = 'C:\Tools\rtl-sdr\x64\rtl_sdr.exe'
& $rtl -h
```

O último comando deve mostrar as opções do utilitário. Para conferir se ele consegue abrir o dongle, execute `& (Join-Path (Split-Path $rtl) 'rtl_test.exe') -s 2400000` e encerre com Ctrl+C antes de iniciar a recepção. O receptor usa o utilitário nativo num processo separado e lê um arquivo temporário de amostras I/Q. Uma janela de 30 segundos usa cerca de 144 MB de espaço temporário.

### Preparar o transmissor no Linux

Conecte a porta USB de dados do Pluto. Em Ubuntu 24.04:

```bash
sudo apt install python3-venv libiio0 libiio-utils
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
iio_info -S
```

O transmissor procura o Pluto automaticamente. Para escolher uma conexão específica, acrescente `--uri` seguido da URI mostrada pelo `iio_info`.

### Enviar uma imagem e medir a perda

Use a mesma frequência em hertz e a mesma paridade Reed-Solomon nos dois PCs. Os exemplos usam 920 MHz e 16 bytes de paridade. Ajuste a frequência às condições autorizadas para o seu ensaio.

**1. No PowerShell do receptor**, substitua 10 pela distância em metros e escolha o nome do PNG para esta tentativa.

```powershell
.\.venv\Scripts\python.exe receptor.py --rtl-exe $rtl --freq 920000000 --rs-nsym 16 --capture-seconds 30 --rx-gain 30 --distance-m 10 --csv alcance.csv --rx-image recebida-10m-01.png
```

**2. Quando o Windows mostrar `RX pronto`**, execute no Linux:

```bash
.venv/bin/python transmissor.py --freq 920000000 --rs-nsym 16 --tx-gain -30 --image "$HOME/Pictures/xbox-icon.jpg"
```

Para usar a imagem de teste gerada pelo projeto, omita `--image`. O envio padrão leva cerca de 11 s. O receptor processa a imagem ao final da janela. `32/32` indica que todos os pacotes passaram no CRC. O CSV acumula uma linha por tentativa com a distância e a porcentagem perdida. Escolha outro nome de PNG para preservar cada imagem. Para comparar distâncias, mantenha antenas, polarização e ganhos constantes.

Um resultado `0/32` indica que nenhum pacote válido foi reconstruído. Confira o horário do TX dentro da janela e a frequência impressa nos dois PCs. Para um enlace em 920 MHz, o RTL-SDR sintoniza fisicamente 919,900 MHz e o software compensa os 100 kHz. Para ajustar uma correção de frequência medida, use `--rtl-ppm` no receptor. As opções de cada script estão em `--help`.

Para investigar `0/32`, acrescente `--rx-diagnostics`. O receptor compara a potência em ±70 kHz com o início da captura, informa o instante de maior potência e mostra onde ocorreu o maior aumento espectral. Comece a transmitir após `RX pronto` para que a primeira leitura sirva de referência. Esse aumento isolado também pode vir de outro emissor.

No Windows, a mensagem `Captura concluída` confirma que o `rtl_sdr.exe` terminou com sucesso e entregou toda a janela de amostras. Se a leitura USB falhar, o receptor mostra o código de saída do executável e o tamanho da captura antes de encerrar. O código `0xC0000005` indica uma violação de acesso no processo nativo. Em caso de falha, o receptor encerra sem escrever o resultado no CSV.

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
- **Resolução padrão:** `64 × 64` pixels em escala de cinza (`4.096` pixels).
- **Quantização (Codificação de Fonte):** redução de 8 bits (`256` níveis) para **4 bits** (`16` níveis, via `arr >> 4`), empacotando **2 pixels por byte**.
  - Volume total bruto: **`2.048` bytes** (`32` bytes por linha) — redução de **6×** em relação a RGB 24 bits.
  - **Degradação suave:** sem compressão entrópica (como JPEG/Huffman), erros residuais não propagam para o restante do arquivo.
- **Reconstrução e Métricas:** linhas cujos pacotes não passem no CRC são preenchidas com cinza neutro (`128`). O desempenho é avaliado por **MSE**, **MAE** e **PSNR (dB)**.

### 2.2 Camada de Enlace (`framing.py`)
- **Segmentação:** `32` pacotes de `64` bytes de *payload* cada (**2 linhas da imagem por pacote**).
- **Estrutura de cada quadro transmitido:**

| Campo | Tamanho | Função |
| :--- | :---: | :--- |
| Preâmbulo (`0x55 × 4`) | 4 bytes (32 bits) | Sequência alternada `0101...` para estabilização |
| Palavra de Sincronismo (`0xD391`) | 2 bytes (16 bits) | Alinhamento exato de início de quadro |
| Cabeçalho (`seq_id`, `total_packets`) | 4 bytes | Identificação (`uint16` big-endian) para remontagem |
| *Payload* | 64 bytes | Pixels quantizados (2 linhas da imagem) |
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
- **Operação *full-duplex*:** transmissão e captura concorrentes em um único Pluto no modo `loopback` utilizando blocos de `240.000` amostras (`100 ms` por buffer). O transmissor envia `0,3 s` de portadora pura antes e depois dos quadros para estabilização dos buffers e PLL.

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

### 4. Ensaio de alcance com dois ADALM-PLUTO

Conecte um Pluto a cada computador, com uma antena compatível com a frequência do ensaio na porta **TX** de um rádio e outra na porta **RX** do segundo. Mantenha as antenas na mesma polarização. Escolha a frequência e as condições de emissão permitidas para o local de teste. Para ensaios no Brasil, consulte os [requisitos da Anatel](https://informacoes.anatel.gov.br/legislacao/resolucoes/2017/936-resolucao-680).

Configure `FREQ_HZ` com o mesmo valor em hertz nos dois terminais. Se houver mais de um Pluto acessível no mesmo computador, selecione explicitamente cada aparelho com `--uri` e a URI correspondente, obtida com `iio_info -s`.

No receptor, substitua `--distance-m` pela distância medida para a tentativa e use um nome de PNG diferente para guardar cada reconstrução.

```bash
.venv/bin/python run_pluto_image.py --mode rx --freq "${FREQ_HZ:?defina FREQ_HZ}" \
  --capture-seconds 20 --distance-m 10 --csv alcance.csv --rx-image alcance-10m-01.png
```

Após aparecer **RX pronto**, rode o seguinte comando no transmissor. Envie uma imagem por janela e mantenha o mesmo valor de `--rs-nsym` nos dois rádios (16 por padrão). A transmissão padrão dura cerca de 11 s. Dê margem para o início do TX ao escolher a janela.

```bash
.venv/bin/python run_pluto_image.py --mode tx --freq "${FREQ_HZ:?defina FREQ_HZ}"
```

O RX conta sequências únicas recebidas com CRC válido e calcula a perda como `100 × (32 − recebidos) / 32`. O CSV recebe uma linha por tentativa. Se a janela não contiver a transmissão inteira, repita a medição.

Comece com uma distância curta e linha de visada, depois aumente a separação por etapas. Faça várias tentativas por ponto e mantenha frequência, ganhos, antenas, alturas e polarização constantes para comparar a perda de pacotes pós-correção. Anote o ganho TX e as condições do trajeto junto aos resultados. Para medir a atenuação em dB, é necessária uma medição de potência calibrada.

---

### 5. Alternativa com Pluto no TX e RTL-SDR no Linux no RX

Conecte o Pluto ao computador transmissor e o RTL-SDR ao computador receptor. Use antenas compatíveis com a frequência do ensaio. O nome USB `RTL2838UHIDIR` identifica a interface do dongle. A faixa de sintonia depende do tuner encontrado pelo driver, que aparece na saída do `rtl_test`. [Driver RTL-SDR da Osmocom](https://github.com/osmocom/rtl-sdr)

No computador receptor com Ubuntu, instale o utilitário `rtl_sdr` e as dependências Python da recepção.

```bash
sudo apt install rtl-sdr python3-venv
python3 -m venv .venv
.venv/bin/pip install numpy scipy pillow reedsolo
```

Para conferir o tuner e a captura USB, rode `rtl_test -s 2400000`. Encerre com Ctrl+C antes de iniciar o receptor. O PC do RTL-SDR usa o utilitário da Osmocom e independe de libiio. [Opções do rtl_sdr](https://github.com/osmocom/rtl-sdr/blob/master/debian/rtl_sdr.1)

Defina `FREQ_HZ` com a mesma frequência permitida em ambos os computadores. Inicie a captura no PC do RTL-SDR. Neste exemplo, a distância medida é 10 m.

```bash
.venv/bin/python run_pluto_image.py --mode rx --rx-device rtl-sdr \
  --freq "${FREQ_HZ:?defina FREQ_HZ}" --capture-seconds 20 --rx-gain 30 \
  --distance-m 10 --csv alcance-rtl.csv --rx-image alcance-rtl-10m-01.png
```

Assim que o receptor mostrar **RX pronto**, inicie uma transmissão no PC com o Pluto.

```bash
.venv/bin/python run_pluto_image.py --mode tx --freq "${FREQ_HZ:?defina FREQ_HZ}"
```

O RTL-SDR captura amostras de I/Q de 8 bits a 2,4 MSPS. A sintonia física fica 100 kHz abaixo da frequência do enlace para afastar a portadora do pico DC. O receptor faz a translação digital e usa o mesmo demodulador AFSK/NBFM e os mesmos 32 pacotes do ensaio com dois Plutos.

Se houver mais de um dongle, selecione o dispositivo com `--rtl-device`. Se o oscilador tiver erro de frequência conhecido, use `--rtl-ppm` com a correção calibrada. O driver seleciona o ganho manual disponível mais próximo de `--rx-gain`. No RTL-SDR, o valor zero ativa o ganho automático. Use ganho fixo nas comparações de alcance e o mesmo `--rs-nsym` nos dois computadores. [Configuração de ganho e de ppm da Osmocom](https://raw.githubusercontent.com/osmocom/rtl-sdr/master/src/convenience/convenience.c)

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
